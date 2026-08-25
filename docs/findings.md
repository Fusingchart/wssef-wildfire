# What WILDFIRE-FM Learned

**An evaluation of the first wildfire foundation model in Washington and in its own training region**

Rishabh Rao · WSSEF 2027 · Draft of 14 August 2026

---

## Summary

WILDFIRE-FM (arXiv:2605.18911, May 2026) is described by its authors as the
first foundation model pretrained specifically for wildfire prediction. Its
released checkpoints are trained on a single California fire season.

Applied to 301 six-hourly forecast times across the 2025 Washington season, the
model's spatial predictions are **statistically indistinguishable from chance**
(median AUROC 0.477; below chance on 55% of forecast times), and are beaten by
a trivial persistence baseline by a factor of 298 on pooled F1.

The cause is diagnosable. **95.4% of the model's prediction variance is a fixed
spatial pattern** that correlates +0.43 with population and **+0.009 with where
fire actually occurred.** The model emits a near-static, population-shaped map;
weather moves it by less than 5%.

A control run on the model's **own October 2024 California test month** shows
the same behaviour — 95.7% static, +0.44 population correlation — but far better
apparent skill (median AUROC 0.797). The difference is not that population
predicts fire in California. It is that **California's median land cell contains
zero people and never burns**, so a population-shaped prior earns most of its
discrimination by correctly ranking empty terrain as safe. Washington has no
comparable empty non-burning mass, so the same prior inverts.

Persistence still outperforms the model **43×** in-domain, so the result is not
an artifact of running the model outside its region.

**Claim:** the model learned *fire happens where people are*. That heuristic is
accidentally strong in California and actively misleading in Washington.
Reported in-domain metrics therefore overstate what the model learned about fire
behaviour.

---

## 1. Background

The released checkpoints are, by the authors' own statement in
`models/wildfire_fm/training_scope.json`, *"California regional weights"* that
*"should not be described as nationwide-trained."* A CONUS training recipe is
published; no CONUS checkpoint is. Training ran on June–August 2024, validated
on September 2024, tested on October 2024 — 368 training time maps.

The model is a compact U-Net over 16 channels at 5 km on an EPSG:5070 grid,
predicting fire occupancy at a 12-hour lead. Notably, **FIRMS detections are the
prediction target, not an input** — the model receives no prior fire state.

Its own recorded validation metrics (seed 42) are severe: PR-AUC 0.0055,
F1 0.0036, false alarm ratio 0.998, frequency bias 365×, ECE 0.181, Brier skill
score −329, against AUROC 0.882.

---

## 2. Method

### 2.1 Inputs

All 16 channels built to the published contract in `input_channels.json`, in
native physical units with no normalisation:

| channels | source |
|---|---|
| 0–9 | NOAA HRRR `wrfsfcf00` — t2m, d2m, u10, v10, cape, sp, blh, vis, prate, tp |
| 10–11 | validity masks |
| 12–13 | LANDFIRE LF2024 FBFM40 and canopy cover |
| 14 | Wildfire Risk to Communities housing unit density |
| 15 | LandScan Global 2024 population |

HRRR fetched by byte range using the `.idx` sidecar (13.7 MB per forecast time
rather than 130 MB). Statics resampled server-side onto the target grid via
ArcGIS `exportImage`; LANDFIRE is natively EPSG:5070, so no reprojection error
is introduced for the fuel and canopy layers.

**An underspecified part of the contract.** The contract specifies
nearest-neighbour for the HRRR reprojection and is silent on the statics.
Population is an extensive quantity, so the choice matters: summing versus
sampling differ ~42× in total, and produce prediction fields whose Spearman rank
correlation is only **0.53** — the choice changes which cells the model ranks as
dangerous, not merely their magnitudes. Summing is both physically correct for a
count and empirically better (AUROC 0.692 vs 0.589), and is used throughout.
This is an open question with the authors.

### 2.2 Ground truth

VIIRS 375 m active-fire detections (VNP14IMG) via NASA CMR and LAADS,
rasterised to the model grid. Target window ±3 h around the 12-hour lead.

**Persistent thermal anomalies removed.** VNP14IMG carries no persistent-source
flag — FIRMS applies its `type` field downstream — so sources were classified
from temporal signature: ≥4 detection episodes (gaps >3 days), spanning ≥45
days, across ≥3 distinct calendar months, binned at 0.01°. The month criterion
is the discriminator: a long fire can fake the episode count through cloud gaps,
but rarely spans three calendar months.

This flagged 28 cells and 990 of 21,094 detections (4.69%). The flagged
locations identify themselves: the Cherry Point refineries at Ferndale, the
Anacortes refineries, Nucor Steel Seattle, Kent/Auburn industrial, and mills at
Willamina and Boardman — all active in all four months with 8–16 episodes. These
sit in the Puget Sound corridor where the model concentrates probability, so it
had been receiving partial credit for predicting industrial heat.

*Threshold values were chosen by inspection of the season's temporal
distribution, not from an established standard. Flagged as an open question.*

### 2.3 Baseline

**Persistence**, strictly causal: the union of detections in `(issue − 12 h,
issue]`. An earlier ±3 h window was discarded because it drew a granule 2 h 48
min *after* the issue time, which is not an operational baseline.

### 2.4 Scoring

Under the three matching rules the model's own authors propose — exact
(same-cell), tolerated (within 2 cells / 10 km), and union — because that paper
demonstrates identical predictions can score F1 from 0.45% to 59% depending on
the rule alone. All results are reported under all three.

Metrics are **micro-averaged**: TP/FP/FN pooled across every cell of every
forecast time before computing F1, rather than averaging per-timestep F1, which
over-weights timesteps with few fire cells.

---

## 3. Results — Washington

**n = 301** forecast times, 1 June – 30 September 2025, 2,885 observed fire
cells after filtering.

### 3.1 Headline

| pooled, all cells and forecast times | precision | recall | F1 |
|---|---|---|---|
| WILDFIRE-FM (p ≥ 0.5) | 0.00076 | 0.285 | **0.00153** |
| Persistence | 0.42104 | 0.493 | **0.45399** |

Under each matching rule:

| | exact | tolerated | union |
|---|---|---|---|
| WILDFIRE-FM (p ≥ 0.1) | 0.00129 | 0.01041 | 0.03218 |
| Persistence | 0.45399 | 0.60434 | 0.62562 |

*Tolerated/union corrected 17 Aug 2026 — see `AUDIT.md` finding 2. Exact
matching, which carries every headline claim, is unchanged.*

Wilcoxon signed-rank on paired per-timestep F1: **p = 1.3 × 10⁻³⁵** (exact),
7.9 × 10⁻³⁶ (tolerated, union). The model wins on 68 of 301 forecast times.

### 3.2 Discrimination

| | |
|---|---|
| AUROC median | **0.4767** (mean 0.4762, IQR 0.338–0.620) |
| forecast times below chance | **166 / 301 (55.1%)** |
| below 0.30 | 60 / 301 (19.9%) |
| PR-AUC lift below 1.0× | 71 / 301 (23.6%) |
| mean p, burned cells vs unburned land | 0.2957 vs 0.2950 |

Median frequency bias **706×** — a median 3,563 cells flagged at p ≥ 0.5 against
a median 5 that burned.

![Season summary](figures/season_summary.png)
*Left: paired per-forecast-time comparison; the model exceeds persistence 68 of
301 times. Middle: AUROC distribution centred below chance. Right: pooled F1
under each matching rule.*

### 3.3 The failure does not cluster

Median AUROC by issue hour: 00z 0.484, 06z 0.486, 12z 0.446, 18z 0.443.
By fire size (cells): 1–2 → 0.554, 3–5 → 0.452, 6–15 → 0.441, 16+ → 0.479.

No subgroup rescues it. The failure is uniform rather than regime-specific,
which rules out restricting the model to a regime where it works.

---

## 4. Mechanism

### 4.1 It emits a near-static map

95.4% of prediction variance is a fixed spatial pattern; 4.6% is temporal.
Median pairwise spatial rank correlation between forecast times: **0.935**. The
model produces essentially the same map every six hours — a climatology, not a
forecast. A static map cannot track fire, because fire moves.

### 4.2 Recall is what blanketing buys

Against randomly flagging the same fraction of area:

| threshold | area flagged | model recall | random recall | ratio |
|---|---|---|---|---|
| 0.1 | 45.3% | 0.4111 | 0.4518 | **0.91×** |
| 0.3 | 32.1% | 0.3147 | 0.3182 | **0.99×** |
| 0.5 | 26.6% | 0.2853 | 0.2632 | 1.08× |
| 0.7 | 22.2% | 0.2669 | 0.2193 | 1.22× |
| 0.9 | 16.6% | 0.2388 | 0.1627 | 1.47× |

At operational thresholds the model catches no more fire than covering that
much of the state at random. Its 28.5% recall is area, not skill.

### 4.3 A leave-one-out climatology beats it 96×

| | precision | recall | F1 |
|---|---|---|---|
| LOO fire climatology | 0.08292 | 0.630 | **0.14654** |
| WILDFIRE-FM (p ≥ 0.5) | 0.00076 | 0.285 | **0.00153** |

Each forecast time scored against a climatology built from the other 300, so no
leakage.

### 4.4 The static pattern tracks people, not fire

| spearman(time-mean prediction, ·) | |
|---|---|
| population | **+0.429** |
| housing density | +0.296 |
| canopy cover | −0.070 |
| fuel model | −0.131 |
| **observed fire frequency** | **+0.009** |

Correlation with wind speed is +0.033 — independently replicating FireSenseNet's
finding (arXiv:2604.07675) that wind acts as noise at daily resolution, on a
different model, dataset and region.

![Mechanism](figures/mechanism.png)
*Left: the time-mean prediction, which is 95.4% of the model's variance.
Middle: where fire actually occurred. Right: LandScan population. The left panel
resembles the right, not the middle.*

### 4.5 Geography inverts

The model places **2.40×** more probability on the wet west side, which recorded
**0.32×** the fire (397 vs 1,246 cell-forecast-times).

---

## 5. California control

To test whether this is intrinsic or a domain-shift artifact, the identical
pipeline was run over the model's **own October 2024 test month** in California.
n = 94, 1,793 fire cells.

A prediction was registered before these data existed: that the static-map
fraction would stay high, and that the fire-frequency correlation would be
substantially positive in California. **The first held; the second did not.**

| | Washington | California |
|---|---|---|
| variance in fixed pattern | 95.4% | **95.7%** |
| inter-timestep rank correlation | 0.935 | **0.923** |
| spearman(mean pred, population) | +0.429 | **+0.441** |
| spearman(mean pred, housing) | +0.296 | **+0.289** |
| median AUROC | 0.477 | **0.797** |
| forecast times below chance | 55.1% | **1.1%** |
| mean p separation | 0.0152 | **0.4427** |
| pooled exact F1, model | 0.00153 | 0.00372 |
| pooled exact F1, persistence | 0.45399 | 0.15998 |
| persistence / model | 298× | **43×** |

**The behaviour is identical to within noise; the skill is not.**

### Why California looks better

Not because population predicts fire there. Spearman(population, fire frequency)
is +0.148 in California against +0.078 in Washington — both weak.

The discrimination comes from the **negative class**:

| | WA | CA |
|---|---|---|
| median population, cells that burned | 28.3 | 207.1 |
| median population, **all land cells** | 5.8 | **0.0** |
| land cells that ever burned | 4.50% | 1.37% |

California's median land cell holds **zero people** — Mojave, Central Valley
agriculture, Great Basin — and that terrain essentially never burns. A
population-shaped prior therefore earns most of its AUROC by correctly ranking
the empty majority as safe, not by locating fire. Washington has no comparable
empty non-burning mass: its dry east is sparsely populated *and* is where fire
happens, so the identical prior inverts.

![WA vs CA](figures/wa_vs_ca.png)
*Left: the model behaves identically in both regions. Middle: it discriminates
only in California. Right: the reason — California's median land cell holds zero
people and never burns.*

### 5.5 Seed sweep — all five released checkpoints

All five checkpoints run against the same 301 Washington forecast times (one
HRRR pass, five models):

| seed | median AUROC | mean | % below chance | median F1 exact |
|---|---|---|---|---|
| 1 | 0.4371 | 0.4523 | 61.5% | 0.00099 |
| 7 | 0.4214 | 0.4353 | 63.5% | 0.00087 |
| **42** (used above) | **0.4767** | 0.4762 | **55.1%** | 0.00094 |
| 99 | 0.4882 | 0.4827 | 53.2% | 0.00096 |
| 123 | 0.4405 | 0.4517 | 57.8% | 0.00093 |
| **all seeds pooled** | **0.4537** | 0.4596 | **58.2%** | — |
| **5-seed ensemble** | **0.4308** | 0.4454 | **62.5%** | 0.00154 |

Two things worth noting.

**The checkpoint used throughout this document is the second best of the five.**
Every headline figure is therefore mildly favourable to the model. Pooled across
all seeds the median AUROC falls to 0.4537 and the below-chance rate rises to
58.2%.

**Ensembling makes it worse, not better.** Averaging all five checkpoints gives
median AUROC 0.4308 and 62.5% below chance — worse than any individual seed but
one. Ensembles normally cancel independent noise; here they do not, which is
what you expect when the members share a systematic bias rather than differing
by random error. The seeds agree with each other about a wrong prior.

**The mechanism is identical in every checkpoint:**

| seed | variance in fixed pattern | r(population) | r(observed fire) |
|---|---|---|---|
| 1 | 97.1% | +0.419 | +0.011 |
| 7 | 97.5% | +0.463 | +0.020 |
| 42 | 95.4% | +0.429 | +0.009 |
| 99 | 93.9% | +0.476 | +0.034 |
| 123 | 97.5% | +0.438 | +0.023 |
| ensemble | 97.2% | +0.451 | +0.014 |

Static-map fraction 93.9–97.5%, population correlation +0.42 to +0.48, fire
correlation +0.009 to +0.034 in every case. The population-shaped static prior
is a property of what the architecture and training data produce, not of one
unlucky initialisation.

---

### Two results that survive in-domain

1. **Persistence beats the model 43× on its own test month.** The finding is
   not an artifact of running out of region.
2. **AUROC 0.797 with pooled F1 0.0037** — decent ranking, catastrophic
   calibration. It flags enough area to catch 65% of fire at p ≥ 0.5 with
   precision near zero. Good AUROC and useless predictions simultaneously.

---

## 6. Limitations

- **Seed variance is now measured** (see 5.5). All five released checkpoints
  were evaluated; the headline figures below use seed 42, which turned out to be
  the *second strongest* of the five. The all-seed median AUROC is 0.4537 and
  58.2% of forecast times fall below chance — both slightly worse than the
  seed-42 numbers quoted throughout. The seed-42 results are therefore mildly
  optimistic, not pessimistic.
- **One season per region.** Washington 2025; California October 2024.
- **The comparison is not like-for-like, and this matters.** Persistence uses
  recent fire location; WILDFIRE-FM receives no prior fire state at all. This is
  read here as the substantive point — excluding fire state appears to be a
  fatal design choice — but it is a difference in available information, not
  purely in model quality, and should not be presented otherwise.
- **The authors never claimed Washington coverage.** These are explicitly
  California regional weights. The contribution is characterising *how* the
  model fails and why, not the bare fact that it does.
- **Anomaly-filter thresholds are self-devised.** They recover known industrial
  sources cleanly but are not a standard method.
- **Overpass sampling is unresolved.** Day and night VIIRS passes detect
  different populations of fire, and the target takes whichever falls in the
  window. When persistence was corrected to be strictly causal it changed which
  pass fed the baseline and moved the score materially. Whether this is a fatal
  confound or manageable by convention is the largest open question here.

---

## 7. Open questions for reviewers

1. **Overpass sampling** — does building the target from VIIRS passes introduce
   a day/night artifact that undermines the comparison?
2. **Operational meaning** — is 5 km / 12-hour fire occupancy a quantity
   Washington fire managers would act on?
3. **Anomaly filtering** — is there a standard method that should replace the
   episode/span/month heuristic?
4. **Fairness** — is the persistence comparison a straw man given the missing
   fire-state input?
5. **Cure state** — is adding RCMAP weekly annual-grass cover and prior-year
   precipitation ecologically sound for eastern Washington shrub-steppe, on the
   theory that static LANDFIRE classes cannot represent cheatgrass curing?

---

## 8. Reproducibility

All data sources public. Pipeline in `src/`:

| | |
|---|---|
| `region.py` | region extents on the shared 5 km EPSG:5070 contract |
| `build_wa_input.py` | HRRR byte-range fetch and regrid |
| `build_region_statics.py` | static channels 11–15 |
| `viirs_cache.py` | VIIRS detection cache via CMR + LAADS |
| `anomaly_filter.py` | persistent thermal anomaly classification |
| `run_season.py` | season-wide evaluation, resumable, caches predictions |
| `evaluate.py` | three matching rules |
| `analyze_season.py`, `diagnose.py`, `compare_regions.py` | analysis |

Predictions are cached per forecast time, so re-scoring under a different
protocol requires no re-fetching.

Checkpoint verified by SHA-256 against the upstream manifest
(`2ba80ddf…4346`, seed 42).

---

## References

- Xu, Dai, Chang, Wang & Dong (2026). *Does Your Wildfire Prediction Model
  Actually Work, or Just Score Well?* arXiv:2605.18911
- Han et al. (2026). *FireSenseNet.* arXiv:2604.07675
- Gerard, Zhao & Sullivan (2023). *WildfireSpreadTS.* NeurIPS D&B
- Funk (2026). *Boundary-Aware Uncertainty Quantification for Wildfire Spread
  Prediction.* arXiv:2605.03148
- Liu & Mostafavi (2025). *WildfireGenome.* arXiv:2511.11589
- Chen et al. (2022). *California wildfire spread derived using VIIRS
  observations and an object-based tracking system.* Scientific Data

---

# Part 2 — A spread model that conditions on fire state

Part 1 found that WILDFIRE-FM is beaten by trivial persistence, and diagnosed
why: it receives **no prior fire state**, so it emits a near-static
population-shaped prior instead of tracking fire. Part 2 tests the implied fix
by building a model that does condition on fire state.

## 9. Dataset

A Washington fire progression dataset, 2018–2025, built from VIIRS 375 m
detections by object-based tracking following Chen et al. (2022) — the method
underlying NASA's FEDS.

**FEDS covers Washington for 2018–2021; its archive stops there and the
near-real-time feed resumes only in 2026. Querying its OGC API directly, 2022
through 2025 returns zero records CONUS-wide.** That four-year national gap is
what this dataset fills.

| | fires | snapshots | acres | largest |
|---|---|---|---|---|
| 2018 | 336 | 1,136 | 529,486 | 287.6 km² |
| 2019 | 199 | 373 | 139,144 | 191.2 |
| 2020 | 234 | 655 | 742,048 | 628.1 |
| 2021 | 229 | 1,360 | 900,692 | 501.3 |
| **2022** | 207 | 933 | 388,516 | 670.3 |
| **2023** | 235 | 555 | 189,161 | 156.8 |
| **2024** | 178 | 563 | 107,735 | 74.0 |
| **2025** | 221 | 885 | 342,715 | 193.9 |

Bold years are the gap. Season ranking matches reality — 2020 and 2021 largest,
2024 quietest — which the tracker could not have got right by accident.

**Validated against FEDS on the 2018–2021 overlap**, with tracker parameters
calibrated by grid search on 2020–2021 and 2018–2019 held out:

| | recall on ≥1 km² | median IoU | area ratio |
|---|---|---|---|
| before calibration | 87.3% | 0.793 | 1.23× |
| **after** | **91.4%** | **0.906** | **0.99×** |

Those three are averages over the four seasons. Pooling over the 147 individual
matched fires instead — which is what `figures/feds_validation.png` plots — gives
**recall 90.7% (146 of 161 FEDS fires ≥1 km²), median IoU 0.927, median area
ratio 0.99×, and 92% of fires sized within 2× of FEDS.** The two aggregations
differ because 2018 contributes 53 FEDS fires and 2019 only 17, so a season
average gives the small season equal weight. Neither is wrong; the pooled figures
are quoted on the poster because per-fire is the unit a reader assumes.

Held-out years match the tuned ones (2018: 86.8% / 0.808; 2019: 94.1% / 0.937),
so this is generalisation rather than an overfit. The first grid search put the
optimum on the lower wall of the search box — a mis-specified box, not a solved
one — and extending it downward moved the objective 0.7226 → 0.8571 with an
interior optimum.

Totals run ~0.54× official reported acreage. That is expected: active-fire
perimeters miss cloud-obscured and low-intensity burning and the interiors of
large burns. A ratio near 1.0 would be suspicious.

## 10. Spread model

3,028 tiles of 64 × 64 km at 1 km resolution, 17 channels: ten HRRR fields,
**the previous fire mask**, fuel model, canopy, elevation, slope, and aspect as
sin/cos. Input is the fire mask over (t−12 h, t]; target is the mask over
(t, t+12 h].

U-Net, 7.77 M parameters, weighted BCE plus soft Dice for the ~1% positive rate.
**Leave-one-season-out cross-validation** — tiles from the same fire at adjacent
steps share terrain, fuels and most of the mask, so a random tile split would
let a model score by memorising. Normalisation statistics come from the training
fold alone.

### Why new-cell F1 is the metric

Persistence captures **56.5%** of the next-step target for free, so overall F1
is dominated by what copying already achieves. But plain persistence scores
**exactly 0** on newly-ignited cells *by construction* — it cannot predict a
cell that was not already burning, so beating it there is trivially true.

The honest baseline for spread is **dilated persistence**: the previous mask
grown by one cell, i.e. "fire spreads to its neighbours".

### Results, 8 folds

*Corrected 17 Aug 2026 — see `AUDIT.md` finding 1. The originally reported
numbers used an operating threshold selected on the test set; these use a
threshold selected on validation.*

| | mean | median | min | max |
|---|---|---|---|---|
| **model, NEW-cell F1** | **0.2269** | 0.2334 | 0.1227 | 0.2720 |
| dilate×1, NEW-cell F1 | 0.1799 | 0.1820 | 0.1628 | 0.1923 |
| dilate×2, NEW-cell F1 | 0.1092 | 0.1116 | 0.0882 | 0.1243 |
| model, overall F1 | 0.4672 | 0.4874 | 0.2996 | 0.5430 |
| persistence, overall F1 | 0.4977 | 0.5110 | 0.3085 | 0.5790 |

**The model beats dilated persistence on new-cell F1 in 7 of 8 folds**, mean
margin +0.0470 (~26% relative), Wilcoxon signed-rank **p = 0.039**.

Note that with n = 8 the smallest attainable two-sided Wilcoxon p is 0.0078, so
no fold-level test here can survive correction for the seven tests reported
across this project (Bonferroni alpha 0.0071). Part 1's claims do survive;
Part 2's are nominal. See `AUDIT.md` finding 4.

It wins on *precision*, which is the mechanistic point: dilation floods every
neighbouring cell for recall 0.64 at precision 0.11, while the model takes
recall 0.31 at precision 0.18 — 59% higher. It is choosing directions rather
than spreading uniformly.

**Persistence still wins overall F1 and always will.** Most of the target is
already-burning cells and copying them is unbeatable. The claim is *beats
persistence at predicting where fire spreads next*, not *beats persistence*.

### Limitation: it helps least when it would matter most

2020 is the only losing fold (0.1227 vs 0.1667). It is also the hardest year
for every method — persistence scores 0.3085 there against 0.5247 elsewhere,
41% worse — because the Labor Day windstorm drove explosive overnight growth
that makes the previous mask a poor guide.

Two correlations across the eight folds point the same way:

| | ρ | p |
|---|---|---|
| season high-wind tail vs model margin | **−0.738** | 0.037 |
| season ease (persistence overall F1) vs model margin | +0.548 | 0.160 |

*Corrected 25 Aug 2026.* Both were originally computed from the pre-audit
margins (+0.738 for difficulty, −0.690 for wind) and are restated here against
the validation-threshold margins. The correction changes which one is nominally
significant: the wind relationship holds, the generic "harder year" one does
not. "High-wind tail" is the 95th percentile of the per-tile p95 wind within a
season — the windiest 5% of tiles. That definition is not neutral and is stated
for that reason: season medians give −0.43 and the fraction of tiles above
10 m/s gives −0.52. The blow-up tail is what the limitation is about, so the
tail is what is measured, but a reader should know the choice was made.

**The model's advantage is largest in ordinary conditions and vanishes under
extreme wind.** With n = 8 this is suggestive rather than settled, but it is the
operationally important direction: blunt dilation is a better description of
fire that runs in all directions at once, and the model — trained mostly on
calmer seasons — has learned directional spread that does not transfer to
blow-up events. Upweighting extreme-wind cases in training, or adding an
explicit wind-regime feature, is the obvious next test.

### 10.1 Ablation: upweighting extreme-wind cases (negative result)

The obvious response to the wind limitation is to show the model more
extreme-wind cases. This was tested directly: a `WeightedRandomSampler` ramping
sampling weight from 1x at the training fold's median wind to 5x at its 95th
percentile, with thresholds taken from the training fold only.

**The experiment is weaker than it first appears, for a reason worth stating.**
2020 supplies most of the extreme-wind data in the corpus — 10.6% of its tiles
exceed 10 m/s against 0–5.2% elsewhere. So the 2020 fold, the one needing help,
trains on the *fewest* high-wind examples of any fold: **53 tiles**. Upweighting
cannot create examples; it only shows the same 53 more often.

*Corrected 25 Aug 2026. The numbers first reported here were scored at
thresholds selected on the test fold, in both arms. Re-scoring both at
validation-selected thresholds reverses the one encouraging result in the
table. See `AUDIT.md` finding 10.*

| year | baseline | wind-weighted | Δ | *(as first reported)* |
|---|---|---|---|---|
| 2018 | 0.2261 | 0.2046 | −0.022 | *−0.018* |
| 2019 | 0.2290 | 0.2505 | +0.021 | *+0.026* |
| **2020** | **0.1227** | **0.1117** | **−0.011** | *+0.047* |
| 2021 | 0.2278 | 0.2386 | +0.011 | *+0.022* |
| 2022 | 0.2355 | 0.2041 | −0.031 | *−0.022* |
| 2023 | 0.2720 | 0.2399 | −0.032 | *−0.025* |
| 2024 | 0.2413 | 0.2465 | +0.005 | *+0.013* |
| 2025 | 0.2611 | 0.2597 | −0.001 | *−0.003* |

**Wind upweighting does not help, and it does not rescue 2020.** The mean falls
from 0.2269 to 0.2194, better in only 3 of 8 folds, Wilcoxon **p = 0.31**.

The retracted claim is worth stating plainly, because it was the one number in
this section that pointed the other way. 2020 appeared to improve by +0.047, and
that was read as evidence the wind signal is at least partly learnable. It was
not. Under wind weighting the 2020 fold's threshold inflation is **+0.0579** —
the largest of any fold anywhere in this project — and the entire apparent gain
was the operating point being chosen on the data it was then scored against.
Scored honestly, 2020 gets *worse* by 0.011. Wind weighting also destabilises
the operating point badly: the validation-selected and test-selected thresholds
disagree on **7 of 8** folds, against 3 of 8 for the unweighted model.

The claim that weighting "nominally lifts the model to 8/8" is withdrawn with
it. It was declined at the time as too thin to defend; it is now simply false.

**Conclusion, unchanged and better supported than before:** the extreme-wind
limitation is not a sampling problem. Repeated exposure to 53 tiles does not
teach a wind regime. The earlier reading — "performance was redistributed, not
added" — was too generous. Honestly scored, performance was lost.

The unweighted model is retained as the headline — simpler, without an arbitrary
hyperparameter, and now also better on the metric. Remaining levers are an
explicit physical feature (a wind-alignment channel encoding whether the fire
front faces downwind) or more extreme-wind seasons, neither of which resampling
can substitute for.
