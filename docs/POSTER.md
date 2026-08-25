# Poster specification

Built against the ISEF Grand Award rubric, since CSRSEF follows it. Presentation
is **35 of 100 points** — poster 10, interview 25 — so this board has two jobs:

1. Let a judge understand the project in **60 seconds without you standing there**
   (that is the 10-point poster score, and it is scored before the interview).
2. **Steer the interview toward what you can defend best** (that is the 25).

The second job is the one most students never think about. A judge asks about
what is on the board. Put your strongest ground on it and you get asked about
your strongest ground.

Standard tri-fold: 36" tall x 48" wide. Left and right panels ~12", centre ~24".

---

## Title bar — spans full width

State the **finding**, not the topic. A title that names the subject ("Machine
Learning for Wildfire Prediction") tells a judge nothing and wastes the most-read
line on the board.

> **Fire-spread models that can't see the fire: diagnosing a published
> wildfire model and building one that works in Washington**

Subtitle line: your name, school, category.

---

## LEFT PANEL — why this exists

### 1. Question (boxed, largest text after the title)

One sentence. The rubric's Research Question section (10 pts) explicitly wants
"clear and focused purpose", and a two-part project reads as unfocused.

> **Can a fire-spread model that knows where fire currently is predict where it
> goes next in Washington?**

*~15 words. Nothing else in this box.*

### 2. The problem (~80 words + 1 figure)

Compressed motivation. This is Part 1 reduced to its smallest honest form.

- WILDFIRE-FM, released May 2026, first wildfire foundation model
- Trained on one California fire season
- Applied to 301 forecast times in WA 2025: **median AUROC 0.477 — below chance**
- Beaten by copying yesterday's fire mask forward, 298x

**Figure: `mechanism.png`** — the three-panel one (time-mean prediction /
observed fire / population). This is your most legible visual: the left panel
looks like the right panel, not the middle one. A judge gets the whole diagnosis
without reading a word.

Caption, one line: *95% of its output is a fixed map that tracks population
(+0.43) and not fire (+0.009).*

### 3. Why that matters (~40 words)

Three bullets, not prose:

- The model receives **no prior fire state** — it cannot see where fire is now
- Verified intrinsic: same behaviour on its own California test month
- **Implication: a spread model must condition on current fire.** That is what
  this project builds.

---

## CENTRE PANEL — what you built

This is the widest panel and the one judges look at longest. It gets the build,
not the critique.

### 4. Methods (~100 words + 1 diagram)

**Needs making: a pipeline diagram.** VIIRS detections → object-based tracking →
fire progression dataset → 17-channel tiles → U-Net → next-step prediction.
Boxes and arrows, no code.

Text as a compact table, not paragraphs:

| | |
|---|---|
| Data | VIIRS 375 m active fire, NOAA HRRR, LANDFIRE, USGS 3DEP |
| Coverage | 8 seasons, 2018–2025, Washington |
| Tiles | 3,028 at 64 x 64 km, 1 km resolution, 17 channels |
| Validation | Leave-one-season-out (8 folds) |

### 5. The dataset (~60 words + 1 figure)

- NASA's FEDS covers WA **2018–2021**; NRT resumes **2026**
- **2022–2025 returns zero records CONUS-wide** — a four-year national gap
- This dataset fills it: 1,839 fires, 6,460 twelve-hourly snapshots

**Needs making: the FEDS validation figure** — recall 91.4%, median IoU 0.906,
area ratio 0.99x, with held-out years marked. A scatter of tracker area vs FEDS
area with a 1:1 line would do it in one glance.

### 6. RESULT — the largest single element on the board

**Needs making: the baseline comparison figure.** Grouped bars, 8 folds, model
vs dilated persistence on new-cell F1, with the losing fold visibly different.

The number, large:

> **Beats the dilated-persistence baseline on newly-ignited cells in 7 of 8
> seasons** — 0.227 vs 0.180, p = 0.039

And immediately beneath it, in normal weight, the honesty that earns interview
points rather than costing them:

> Plain persistence still wins on *overall* F1 and always will — most of the
> target is already burning. The claim is about **where fire spreads next**.

*Putting that limitation on the board is deliberate. It pre-empts the sharpest
question a judge can ask and converts it into a point you already made.*

---

## RIGHT PANEL — limits and what's next

### 7. Where it fails (~70 words + small figure)

The rubric's interview section scores *understanding interpretation and
limitations*. This panel is not a confession, it is a scored item.

- Fails on 2020 — the Labor Day windstorm season
- Correlation across folds: **advantage shrinks as conditions get harder**
  (ρ = +0.74)
- **Tested the obvious fix**: upweighting extreme-wind cases. Result: 2020
  improves, everything else degrades, net p = 0.64
- **Conclusion: it is a data problem, not a sampling problem** — only 53
  high-wind training tiles exist

*Small figure: the wind-margin scatter, 8 points.*

### 8. Rigour (~50 words) — a section almost no one has

- Splits by **season**, never by tile — adjacent timesteps share the fire mask
- Normalisation from training fold only
- Self-audit found and fixed 2 errors, incl. threshold tuning on test (+2.9%)
- **n = 8 cannot survive multiple-comparison correction; stated, not hidden**

### 9. Next (~40 words)

- Three-seed replication to separate result from initialisation variance
- Wind-alignment channel: does the fire front face downwind?
- Cure-state input (RCMAP annual grass) for eastern WA shrub-steppe

### 10. Acknowledgments and references (small type, bottom)

Cite Chen et al. 2022 (tracking method), the WILDFIRE-FM authors, FireSenseNet
(prior art on persistence dominance — **not your finding**), WildfireSpreadTS.

---

## What to leave OFF

Poster space is scarce and most boards fail by overfilling.

- **No code.** Ever. Bring a laptop if you want to show it.
- **No raw metric tables.** One number per claim.
- **No California control panel.** It is a strong result but it belongs in the
  interview, not the board — say it when asked "did you just run it out of
  region?"
- **No full method narrative.** The pipeline diagram replaces three paragraphs.
- **No abstract.** The question box does that job in one sentence.

---

## Interview steering

What is on the board decides what you get asked. These are the questions this
layout invites, and all four are ground you hold:

| the board prompts | you answer with |
|---|---|
| "Why does population correlate with its predictions?" | the whole Part 1 diagnosis |
| "Why is dilated persistence the baseline?" | plain persistence scores 0 on new cells *by construction* — you built the honest baseline yourself |
| "What happens under extreme wind?" | the limitation *and* the failed fix, which shows you tested it |
| "How do you know you didn't tune on test?" | you did, initially; found it in audit, quantified 2.9%, fixed it, conclusion held |

That last one is worth more than never having made the mistake.

---

## Figures still to make

| figure | status |
|---|---|
| `mechanism.png` | exists |
| wind-margin scatter | exists as data, needs a clean 8-point plot |
| pipeline diagram | **needs making** |
| FEDS validation (area 1:1 scatter) | **needs making** |
| 8-fold baseline comparison bars | **needs making** |

Three of the five central visuals do not exist yet. They are the poster's
critical path.
