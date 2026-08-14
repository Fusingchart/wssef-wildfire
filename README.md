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
