# Self-audit

Systematic review of the whole project for errors, leakage, unsupported claims,
and things a reviewer would flag. Conducted 17 August 2026, before any result
was submitted or sent to an external reader.

Findings are ordered by severity. Two were genuine errors and are fixed; the
rest are limitations that need disclosing rather than correcting.

---

## Errors found and fixed

### 1. Operating threshold was tuned on the test set — CORRECTED

`evaluate()` selected the classification threshold by maximising F1 on whatever
data it scored, and `run_fold` called it on the **test** loader. Every reported
model number was therefore threshold-tuned on the set it was reported against,
while the baselines (persistence, dilated persistence) have no threshold and
received no equivalent advantage.

Quantified by re-selecting the threshold on **validation** and applying it to
test:

| | mean NEW-cell F1 |
|---|---|
| threshold chosen on test (as reported) | 0.2335 |
| **threshold chosen on validation (honest)** | **0.2269** |
| inflation | **+0.0065** (2.9% relative) |

The chosen threshold differed between validation and test on **5 of 8 folds**.

**The conclusion survives**: the model still beats dilated persistence in 7/8
folds, Wilcoxon **p = 0.0391** (was 0.023). All headline Part 2 numbers should
be the honest column. `evaluate()` now accepts `fixed_thr`, and `run_fold`
selects on validation.

### 2. Neighbourhood matching mixed denominators — CORRECTED

Under the tolerated and union rules, `score()` set `tp = min/max` of two
directional counts (predictions-near-observations, observations-near-
predictions) and then divided by denominators taken from the other side. This
is not internally consistent: a constructed case with 3 observed and 5 predicted
cells produced `tp + fn = 5` under the union rule, i.e. recall measured against
a basis larger than the number of observations, with both precision and recall
reading 1.000.

Replaced with standard neighbourhood verification — precision counted on the
prediction side, recall on the observation side. **Exact matching was never
affected**, so all headline Part 1 claims are unchanged. The three-rule table
changes:

| pooled Part 1 F1 | exact | tolerated | union |
|---|---|---|---|
| WILDFIRE-FM p>=0.1, corrected | 0.00129 | 0.01041 | 0.03218 |
| *(previously reported)* | *0.00129* | *0.00173* | *0.01041* |
| persistence, corrected | 0.45399 | 0.60434 | 0.62562 |
| *(previously reported)* | *0.45399* | *0.56674* | *0.63508* |

Persistence still dominates by 19x (union) to 352x (exact).

---

### 10. The wind ablation was scored at test-selected thresholds — CORRECTED

*Found 25 Aug 2026, while building the poster figures. Numbering continues from
the list below because 3–9 were already assigned; this is the third error found,
not the tenth.*

Finding 1 fixed threshold selection for the headline model but the wind-weighted
ablation in §10.1 of `findings.md` was never re-scored. Both arms of that table
were still using thresholds picked on the test fold.

Re-scoring both arms honestly (`src/audit_threshold.py _wind5`) reverses its one
positive result:

| | as reported | corrected |
|---|---|---|
| 2020 fold | +0.047 | **−0.011** |
| mean over 8 folds | +0.0051 | **−0.0075** |
| folds improved | 4 / 8 | **3 / 8** |
| Wilcoxon p | 0.64 | 0.31 |

The 2020 fold's threshold inflation under wind weighting is **+0.0579**, the
largest of any fold in this project — the whole apparent gain was the operating
point being chosen on the data it was scored against. Wind weighting also makes
the operating point far less stable: validation- and test-selected thresholds
disagree on 7 of 8 folds, against 3 of 8 unweighted.

Why this matters more than the size of the number: the retracted +0.047 was the
only evidence offered that the wind signal was partly learnable, and it was
reported as the "largest single move and in the right direction". The section's
conclusion — that the limitation is a data problem, not a sampling problem — is
unchanged and is now better supported. But the reasoning that led there was
partly wrong, and the writeup now says so.

**Lesson worth carrying:** finding 1 was fixed where it was found and not swept
for elsewhere. A correction should be applied to every result computed the same
way, not just the one that prompted it.

### 11. Fold-level correlations were never restated after finding 1 — CORRECTED

Same root cause. The two correlations in §10 were computed from pre-audit
margins. Restated against validation-threshold margins:

| | as reported | corrected |
|---|---|---|
| season high-wind tail vs margin | −0.690 (p 0.058) | **−0.738 (p 0.037)** |
| season ease vs margin | +0.738 (p 0.037) | **+0.548 (p 0.160)** |

Which of the two is nominally significant swaps. The wind relationship — the one
the limitation section actually rests on — survives and strengthens; the generic
"harder years are harder" correlation does not, and is no longer claimed. The
`p95 of per-tile p95 wind` definition is now stated in the text along with the
two alternatives that give weaker correlations (−0.43, −0.52), since the choice
of wind statistic is a researcher degree of freedom.

---

### 12. Flip augmentation negated NORMALISED wind, not raw wind — CORRECTED

*Found 7 Sep 2026, while adding the alignment channels. The fourth error, and
the first that affects training rather than scoring.*

The horizontal flip mirrors the tile east-west and negates the east-west wind
component, which is correct in principle — mirroring the world reverses the
wind. But the negation was applied **after** normalisation.

Negating a normalised value only reverses the underlying quantity when that
channel's mean is zero. Washington's fire-season winds are prevailing
westerlies, so `u10` has a training-fold mean of **+0.89 m/s** (sd 2.54):

| | value |
|---|---|
| code computed | `-z = (m - u) / s` |
| physically correct | `(-u - m) / s` |
| difference | `2m / s` = **0.70 sigma** for u10, **0.48 sigma** for v10 |

The flip fires on roughly half of all training samples, so **half the training
set carried a wind field shifted by 0.7 sigma from the mirrored truth.** The
aspect sin/cos channels were unaffected because they are held at mean 0, sd 1.

Fixed by applying augmentation to raw values and normalising afterwards.
Verified by round-tripping a flipped sample back through the normalisation and
confirming `u10` recovers exactly `-u`.

**Why this one stings.** It corrupts wind specifically — the exact signal behind
this project's headline limitation, the failed upweighting ablation, and the
rho = -0.74 correlation with the season's high-wind tail. Every wind-related
conclusion was drawn from models trained on half-corrupted wind augmentation.
The conclusions may well survive; they have not yet been re-tested.

**Not yet quantified.** Every Part 2 number currently reported was produced with
this bug present. A corrected-augmentation baseline has to be run before the
alignment-channel experiment, or the two changes cannot be told apart.

---

## Limitations to disclose (not errors)

### 3. No random seed was set for the reported training runs

`torch.manual_seed` was never called, so model initialisation, shuffling, and
flip augmentation were all unseeded. **The reported Part 2 results are a single
undocumented draw and are not exactly reproducible.** Seeding is now in place
for future runs, but the published numbers predate it.

Consequence: the +0.0536 mean margin over dilated persistence is not separated
from seed-to-seed variance. **Recommended before submission:** repeat all eight
folds at three seeds (~4 h) and report mean ± spread. If the margin is within
seed noise, the claim weakens substantially.

### 4. Fold-level statistics cannot survive multiple-comparison correction

Seven statistical tests are reported across the project. Bonferroni alpha is
0.0071.

| test | p | verdict |
|---|---|---|
| P1 Wilcoxon model vs persistence (exact, n=301) | 1.3e-35 | survives |
| P1 Wilcoxon (tolerated, n=301) | 7.9e-36 | survives |
| P1 Wilcoxon (union, n=301) | 7.9e-36 | survives |
| P2 Wilcoxon model vs dilate1 (n=8) | 0.0391 | nominal only |
| P2 spearman difficulty x margin (n=8) | 0.037 | nominal only |
| P2 spearman p95 wind x margin (n=8) | 0.058 | n.s. |
| P2 Wilcoxon baseline vs wind-weighted (n=8) | 0.6406 | n.s. |

**Part 1's claims survive any correction. Part 2's do not, and structurally
cannot**: with n = 8 the smallest attainable two-sided Wilcoxon p is 0.0078,
which already exceeds the Bonferroni threshold. Eight seasons cannot produce
correction-surviving evidence no matter how large the effect. This should be
stated rather than left for a reviewer to notice.

### 5. The California control confounds region with season

Washington is evaluated over June–September 2025; California over October 2024 —
the model's own test month. The comparison therefore mixes *region* with *time
of year and year*. October fire behaviour differs from midsummer.

The mechanism offered (California's median land cell holds zero people and never
burns) is a **spatial** property, so seasonality is unlikely to explain it — but
the confound is real. **Recommended:** re-run California over June–September to
separate the two (~2–3 h, mostly VIIRS caching).

### 6. Fold sizes are very unequal

Test-set sizes range from 77 tiles (2019) to 708 (2021). The 2019 fold carries
2.5% of the corpus and its result should be read as indicative. Cross-fold means
treat all folds equally despite a 9x size difference; a size-weighted summary
would be a defensible alternative.

### 7. The leave-one-out climatology baseline is retrospective

In Part 1 section 4.3 the climatology is built from the other 300 forecast times
*of the same season*, so it knows where fire occurred that year. It is a fair
leave-one-out comparison but not an operationally available forecast. It
establishes that a static map beats the model, not that a forecaster could have
used it.

### 8. Tiles near the grid edge are not fire-centred

Tile origins are clamped to the grid, so fires within 32 km of the boundary sit
off-centre. Affects a small minority of tiles and biases nothing systematically,
but the fire is not always at the tile centre.

### 9. Tracker parameters were tuned on 2020–2021, which are also evaluated

The FEDS calibration grid-searched on 2020 and 2021; 2018 and 2019 were held out
and match (86.8/94.1% recall vs 93.3/91.3%). But the dataset those parameters
produced is then used for all eight seasons including 2020–2021. Not circular
for the validation claim, which reports the held-out years, but the dataset
itself is not parameter-independent.

---

## Checked and clean

- **Input/target windows do not overlap.** `mask_between` uses `(t > t0) &
  (t <= t1)`; a detection exactly at the boundary goes to the input window only.
  HRRR is fetched at the start of the target window, so the input is causal.
- **Normalisation statistics come from the training fold only** (verified: fire
  mask left unnormalised at mean 0 / std 1, weather standardised sensibly).
- **Splits are strictly by season.** No fire, and no timestep, appears in both
  training and test. Random tile splits — the obvious leak here — are not used.
- **Flip augmentation negates u10/v10 and aspect sin/cos**, so the model is not
  taught that wind blows the opposite way.
- **Persistence is strictly causal**: detections in `(issue - 12 h, issue]`,
  never after the issue time.
- **Persistent-anomaly filter is scoped per year**, so the within-season criteria
  are not applied across season boundaries.
- **Part 1 headline numbers reproduce exactly** from cached predictions: n=301,
  AUROC median 0.4767, 166/301 below chance, 2,885 observed cells, mean p 0.2957
  vs 0.2950.
- **Prior art is credited.** FireSenseNet published the persistence-dominance
  and wind-as-noise findings in April 2026 and is cited as prior art, not
  presented as this project's discovery.

---

## Outstanding before submission

1. **Repeat the eight folds at three seeds** and report mean ± spread (finding 3).
   Highest priority — it is the one open question that could change a headline.
2. **Re-run California over June–September** to break the season confound (5).
3. **Rewrite git history** to remove `landscan-global-2024.tif` (85 MB,
   ORNL-licensed) before adding any remote.
4. ~~Restate Part 2 numbers using validation-chosen thresholds throughout (1).~~
   Done — including the wind ablation and the fold correlations (10, 11).
5. ~~State the n = 8 multiple-comparison limit explicitly in the writeup (4).~~ Done.
6. **Re-run the eight folds with corrected augmentation** (12) and restate every
   Part 2 number. Until that is done the reported results describe a model
   trained on half-corrupted wind.
7. **Sweep for any remaining result computed at a test-selected threshold.**
   Findings 10 and 11 were both missed the first time because finding 1 was
   fixed only where it surfaced. `out/spread_folds.json` still holds the
   superseded test-threshold numbers and is kept only for the audit trail —
   `src/make_figures.py` reads `out/audit_threshold.json` instead, and says so
   at the top of the file.
