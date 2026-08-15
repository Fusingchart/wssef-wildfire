# WSSEF 2027 — Washington wildfire spread

Testing whether WILDFIRE-FM (California-trained) transfers to Washington,
then building a WA-specialized model and the WA fire spread dataset it needs.

## Status
- [x] WILDFIRE-FM weights pulled + sha256 verified (seed 42)
- [x] Architecture loads strict=True, runs on MPS
- [x] Real HRRR fetched by byte-range, regridded to 5 km EPSG:5070 over WA
- [x] End-to-end inference runs
- [x] Static channels 12-14: LANDFIRE LF2024 FBFM40 + CC (native EPSG:5070),
      WRC housing density -- all via public ArcGIS exportImage, resampled
      server-side onto the 5 km WA grid
- [x] Channel 15 population: LandScan Global 2024 (all 16 channels now real)
- [x] VIIRS ground truth via CMR + LAADS (Earthdata bearer token;
      FIRMS MAP_KEY not needed -- VNP14IMG granules work directly)
- [ ] Valid evaluation under fixed contract (exact/tolerated/union matching)

## Early diagnostics (19 Jul 2025, statics zeroed -- NOT a valid evaluation)
- Regridded HRRR inputs are smooth (roughness 0.13-0.34); the blocky structure
  in the prediction map is **not** a regridding artifact
- With statics zeroed the model puts its highest fire probability over the
  Pacific and the wet west side, and reads the dry east side uniformly low
- At the actual Burdoin Fire cell: p=0.256, only the 74th percentile of the
  WA grid -- the model ranks the real fire below a quarter of the state
- Static sensitivity (confounded, needs one-at-a-time ablation):
  fuel+canopy set to grass  -> mean |dP| = 0.006
  fuel+canopy set to timber -> mean |dP| = 0.015
  housing/population raised -> mean |dP| = 0.262
  Suggests the model is nearly insensitive to the fuel-model channel and is
  driven mostly by weather and human-exposure layers. If this survives a clean
  ablation with real statics, it is directly on-thesis: a model that barely
  uses fuel type cannot represent annual-grass cure state.

## Reference facts
- Released checkpoints are **California regional weights** (authors' own
  `training_scope.json`: "should not be described as nationwide-trained")
- 16 input channels, **native physical units, no normalization**
- FIRMS is the prediction *target*, not an input — no prior fire state
- Reported val metrics (seed 42): PR-AUC 0.0055, F1 0.0036, FAR 0.998,
  frequency bias 365x, ECE 0.181, Brier skill score -329

## Layout
- `src/build_wa_input.py` — HRRR fetch + regrid to model contract
- `src/run_inference.py`  — load checkpoint, predict, map
- `ref/` — upstream metadata and model code from HuggingFace


## Preliminary signal (19 Jul 2025, 15/16 channels real)

Single timestep, no FIRMS ground truth yet -- suggestive, not a result.

| quantity | value |
|---|---|
| mean p, non-burnable fuel (FBFM 91-99) | 0.256 |
| mean p, burnable fuel (FBFM >=101) | 0.203 |
| mean p, Puget Sound urban corridor | 0.625 |
| mean p, eastern WA (lon > -120) | 0.152 |
| Puget / eastern WA ratio | **4.12x** |
| Burdoin Fire cell (11,248 ac, actively burning) | 0.294 (83rd pctile) |

Spearman correlations with the prediction (land cells, n=13,443):
housing_density +0.231, canopy_cover -0.295, t2m +0.337,
dewpoint depression +0.284, **wind speed +0.033**.

Two things stand out. The model assigns *more* fire probability to
non-burnable fuel than to burnable fuel. And it is essentially blind to wind
speed. It does respond sensibly to temperature and dryness.

**Hypothesis to test:** FIRMS active-fire detections include industrial heat
sources, flares, and agricultural burning, which cluster in developed areas.
If the occupancy target was built from unfiltered FIRMS, the model may have
learned to predict thermal anomalies rather than wildfire. This is testable
and would explain the urban weighting.


## First real evaluation (n=1 -- 19 Jul 2025 18z +12 h)

Single timestep, 7 observed fire cells. **Not a result yet.**

| | exact | tolerated | union |
|---|---|---|---|
| WILDFIRE-FM p>=0.1 | 0.0014 | 0.0017 | 0.0151 |
| WILDFIRE-FM p>=0.5 | 0.0000 | 0.0000 | 0.0000 |
| **Persistence** | **0.1667** | **0.2222** | **0.5333** |

At p>=0.5 the model flagged 1,366 cells and caught **zero** of the 7 that
burned (TP=0, FP=1366, FN=7; frequency bias 195x). Mean p at cells that
burned (0.2169) is indistinguishable from non-fire land (0.2138). PR-AUC
0.00083 vs 0.00052 random -- 1.59x lift. AUROC 0.655, well below the 0.88
reported on the California validation set.

Note the matching-rule sensitivity the source paper warns about is visible
here too: union F1 is ~10x exact F1 for the same predictions.

### Caveats
- n=1. One day, one fire, seven cells.
- Channel 15 (LandScan population) still zero.
- The target window caught a single night-overpass granule.
- **Persistence is flattered here**: the 18z+/-3h window pulled a 20:48Z
  granule, i.e. slightly *after* the nominal issue time. A strict causal
  version must use only granules at or before issue. Even so, the model
  scored TP=0, so the ordering is not in doubt.

### What this changes
The bar is not "beat WILDFIRE-FM" -- persistence already does that by ~100x.
The real target is **beat persistence**, which is the honest baseline.


## Population aggregation: an underspecified part of the contract

LandScan is persons-per-cell -- an *extensive* quantity. Going from 30 arc-second
to 5 km cells, summing conserves population; sampling does not. The released
`input_channels.json` specifies nearest-neighbour for the HRRR reprojection and
says **nothing** about the statics. The three plausible choices differ by ~42x
in total population.

This is not cosmetic. Between `nearest` and `sum`:
max |dP| = 0.94, mean |dP| = 0.20, and Spearman rank correlation of the
prediction fields is only **0.53** -- half the spatial structure changes.

| pop variant | AUROC | PR-AUC | p@fire cells | F1 exact | F1 union |
|---|---|---|---|---|---|
| nearest | 0.589 | 0.00071 | 0.290 | 0.0012 | 0.0134 |
| average | 0.585 | 0.00071 | 0.293 | 0.0012 | 0.0144 |
| **sum** | **0.692** | **0.00117** | **0.569** | **0.0026** | **0.0183** |
| **PERSISTENCE** | - | - | - | **0.1667** | **0.5333** |

`sum` wins on every metric and is the physically correct aggregation for a
count -- two independent arguments agreeing. Adopting it, but the empirical half
rests on n=1 and should be reconfirmed on the full season. Worth emailing the
authors to settle directly.

**The headline survives the fix.** With all 16 channels real and the best
aggregation chosen, persistence still beats the model 64x on exact matching and
29x on union. "You built the input wrong" is now ruled out as an explanation.


## SEASON RESULT (n=301 issue times, 1 Jun - 30 Sep 2025)

2,885 observed fire cells after the persistent-anomaly filter. All 16 channels
real, population by sum, strictly causal persistence, three matching rules.

### Pooled (micro-averaged over every cell of every issue time)

| | precision | recall | F1 |
|---|---|---|---|
| WILDFIRE-FM p>=0.5 | 0.00076 | 0.285 | **0.00153** |
| PERSISTENCE | 0.42104 | 0.493 | **0.45399** |

Persistence beats the model by **297x** on pooled exact F1. Under all rules:
model 0.00129 / 0.00173 / 0.01041 vs persistence 0.45399 / 0.56674 / 0.63508.

### Discrimination: at or below chance

| | |
|---|---|
| AUROC median | **0.4767** |
| AUROC mean | 0.4762 |
| timesteps below chance | **166 / 301 (55.1%)** |
| below 0.30 | 60 / 301 (19.9%) |
| PR-AUC lift below 1.0x | 71 / 301 (23.6%) |
| mean p at fire cells vs land | 0.2957 vs 0.2950 |

Mean predicted probability at cells that burned is **0.0007 higher** than at
land that did not. The model's spatial ranking is statistically
indistinguishable from chance across the season.

Median frequency bias: **706x** (flags ~3,563 cells against ~5 that burn).

### Paired test
Wilcoxon signed-rank, model vs persistence per timestep:
p = 1.3e-35 (exact), 7.9e-36 (tolerated and union). Model wins 68/301 on exact.

### The failure does not cluster
Median AUROC by issue hour: 00z 0.484, 06z 0.486, 12z 0.446, 18z 0.443.
By fire size: 1-2 cells 0.554, 3-5 0.452, 6-15 0.441, 16+ 0.479.
No subgroup rescues it -- the failure is uniform, not regime-specific.

### Caveats
- One checkpoint (seed 42 of 5 released). Should repeat across seeds.
- One region, one season.
- The authors never claimed WA coverage; these are explicitly California
  regional weights. The contribution is quantifying *how* it fails (below
  chance, uniformly) and why, not that it fails.
- **Framing honestly:** persistence uses recent fire location; WILDFIRE-FM
  takes no prior fire state as input at all. So this is partly a comparison of
  what information each has access to. That is the point -- excluding fire
  state appears to be a fatal design choice -- but it must be stated plainly
  rather than presented as a like-for-like model comparison.


## MECHANISM: why it is at chance

Five independent diagnostics, all from the cached predictions.

**A. It emits a near-static map.** 95.4% of prediction variance is a fixed
spatial pattern; only 4.6% is temporal. Median pairwise spatial rank
correlation between timesteps: **0.926**. The model produces essentially the
same map every time -- a climatology, not a forecast. A static map cannot
track fire, because fire moves.

**B. Recall is exactly what blanketing predicts.** Compared with randomly
flagging the same fraction of area:

| threshold | area flagged | model recall | random recall | ratio |
|---|---|---|---|---|
| 0.1 | 45.3% | 0.4111 | 0.4518 | **0.91x** |
| 0.3 | 32.1% | 0.3147 | 0.3182 | **0.99x** |
| 0.5 | 26.6% | 0.2853 | 0.2632 | 1.08x |
| 0.9 | 16.6% | 0.2388 | 0.1627 | 1.47x |

At operational thresholds the model catches no more fire than blanketing that
much of the state at random -- and at 0.1 it does slightly worse.

**C. A leave-one-out fire climatology beats it 96x.**

| | precision | recall | F1 |
|---|---|---|---|
| LOO climatology | 0.08292 | 0.630 | **0.14654** |
| WILDFIRE-FM p>=0.5 | 0.00076 | 0.285 | **0.00153** |

No leakage -- each timestep is scored against a climatology built from the
other 300.

**D. The fixed pattern tracks population, not fire.**

| spearman(time-mean prediction, X) | |
|---|---|
| population | **+0.429** |
| housing density | +0.296 |
| canopy cover | -0.070 |
| fuel model | -0.131 |
| **observed fire frequency** | **+0.009** |

Essentially zero correlation with where fire actually occurred, and moderate
positive correlation with where people live.

**E. Geography inverts.** The model puts **2.40x** more probability on the wet
west side, which recorded **0.32x** the fire (397 vs 1,246 cell-timesteps).

Taken together: the model learned a population-shaped static prior, the
weather channels barely move it (4.6% of variance), and so its output is
uncorrelated with fire location. This is consistent with the wind result
(+0.033) and with FireSenseNet's independent finding that wind acts as noise
at daily resolution.


## CALIFORNIA CONTROL (n=94, Oct 2024 - the model's own test month)

Run to test whether the static-map behaviour is intrinsic or a domain-shift
artifact. Prediction registered before the data existed: static fraction would
stay high, fire correlation would be substantially positive in CA.
**Half right.**

| | Washington | California |
|---|---|---|
| issue times | 301 | 94 |
| variance in fixed spatial pattern | 95.4% | **95.7%** |
| median inter-timestep rank corr | 0.935 | **0.923** |
| spearman(mean pred, population) | +0.429 | **+0.441** |
| spearman(mean pred, housing) | +0.296 | **+0.289** |
| median AUROC | 0.477 | **0.797** |
| % issue times below chance | 55.1% | **1.1%** |
| mean p separation (burned - unburned) | 0.0152 | **0.4427** |
| pooled exact F1, model | 0.00153 | 0.00372 |
| pooled exact F1, persistence | 0.45399 | 0.15998 |
| persistence / model | 298x | **43x** |

**The behaviour is identical; the skill is not.** Static-map fraction,
inter-timestep correlation, and the correlations with population and housing
are the same to within noise across both regions. The model emits the same
population-shaped near-static prior either way.

**Why it works in California.** Not because population correlates strongly
with fire there -- spearman(population, fire frequency) is only +0.148 in CA
vs +0.078 in WA, both weak. The discrimination comes from the *negative* class:

| | WA | CA |
|---|---|---|
| median population, cells that burned | 28.3 | 207.1 |
| median population, all land cells | 5.8 | **0.0** |

California's median land cell holds **zero people** -- Mojave, Central Valley
agriculture, Great Basin -- and those cells essentially never burn. So a
population-shaped prior gains most of its AUROC by correctly ranking the empty
majority as safe, not by finding fire. Washington has no comparable empty
non-burning mass: its dry east is sparsely populated *and* is where fire
happens, so the same prior inverts.

**Two findings that survive in-domain:**

1. Even on its own test month in its own training region, **persistence beats
   the model 43x** on pooled exact F1. Not a domain-shift artifact.
2. In CA the model has AUROC 0.797 but pooled F1 0.0037 -- decent *ranking*,
   catastrophic *calibration and precision*. It flags enough area to catch 65%
   of fire at p>=0.5, with precision near zero.

**What this licenses saying:** the model learned "fire happens where people
are." That heuristic is accidentally strong in California and actively
misleading in Washington. Reported in-domain metrics therefore overstate what
it learned about fire behaviour.


## SEED SWEEP (all 5 released checkpoints, n=301 each)

| seed | median AUROC | % below chance |
|---|---|---|
| 1 | 0.4371 | 61.5% |
| 7 | 0.4214 | 63.5% |
| **42** (used in all earlier results) | **0.4767** | **55.1%** |
| 99 | 0.4882 | 53.2% |
| 123 | 0.4405 | 57.8% |
| all pooled | **0.4537** | **58.2%** |
| 5-seed ensemble | **0.4308** | **62.5%** |

**Correction:** seed 42 was picked arbitrarily (first in the manifest) and turns
out to be the *second strongest* of the five. Earlier results are therefore
mildly optimistic, not pessimistic as previously flagged. Pooled median AUROC
0.4537, below chance on 58.2%.

**Ensembling degrades performance** (0.4308, 62.5% below chance) - members share
a systematic bias rather than differing by independent noise, so averaging
reinforces the shared error.

**Mechanism identical across all seeds:** static fraction 93.9-97.5%,
r(population) +0.42 to +0.48, r(observed fire) +0.009 to +0.034. Not a seed
artifact.
