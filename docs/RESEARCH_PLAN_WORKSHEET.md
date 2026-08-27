# Research plan worksheet

**This is not a draft.** ISEF prohibits generative AI from initially writing the
research plan, and the prose has to be yours. What follows is the required
structure in ISEF's own words, the facts from this repository that each section
needs, and the questions only you can answer. Assembling your own material and
reproducing ISEF's required outline is allowed; writing your sentences is not.

Work through it in order and the plan should take an evening.

---

## Form 1A field values

These come from this repository and are facts, not prose.

| field | value |
|---|---|
| Title of Project | not yet locked — see `WINNING.md` §4 Gap 1 |
| Does this project need SRC/IRB/IACUC pre-approval? | almost certainly **No** — computational, public data, no human participants, vertebrates, or hazardous agents. Submit CSRSEF's SRC contact form to confirm rather than self-certify. |
| Continuation from a previous year? | **No** — no Form 7 needed |
| Experimentation start date | **08/14/26** (first data collection commit) |
| Experimentation end date | your call; must be before the 2 Feb 2027 approval deadline |
| Where conducted | Home |
| Source of Data | **Other** — and Item 9 requires *"List all URL(s) in Research Plan"* |

### The URL list Item 9 demands

- NASA VIIRS VNP14IMG active fire, via CMR search and LAADS DAAC —
  `https://cmr.earthdata.nasa.gov/search/granules.json`
- NOAA HRRR, AWS Open Data — `https://noaa-hrrr-bdp-pds.s3.amazonaws.com`
- LANDFIRE LF2024 FBFM40 —
  `https://lfps.usgs.gov/arcgis/rest/services/Landfire_LF2024/LF2024_FBFM40_CONUS/ImageServer/exportImage`
- LANDFIRE LF2024 canopy cover —
  `https://lfps.usgs.gov/arcgis/rest/services/Landfire_LF2024/LF2024_CC_CONUS/ImageServer/exportImage`
- USGS 3DEP elevation, slope, aspect —
  `https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage`
- NASA FEDS fire perimeter archive —
  `https://firenrt.delta-backend.com/collections/public.eis_fire_lf_perimeter_archive/items`
- USFS Wildfire Risk to Communities housing unit density —
  `https://imagery.geoplatform.gov/iipp/rest/services/Fire_Aviation/USFS_EDW_RMRS_WRC_HousingUnitDensity/ImageServer/exportImage`
- ORNL LandScan Global 2024 — `https://landscan.ornl.gov` (registration-gated,
  licensed, not redistributed)
- WILDFIRE-FM released checkpoints — from arXiv:2605.18911

---

## a. RATIONALE

> *"Include a brief synopsis of the background that supports your research
> problem and explain why this research is important and if applicable, explain
> any societal impact of your research."*

**Write this as it stood in mid-August 2026, before you knew any results.** The
rules require the plan to be written prior to experimentation; what you learned
afterwards belongs in the addendum below, not here. A plan that anticipates its
own findings reads as reconstructed.

What was legitimately known to you then:

- Washington's fire seasons and where they burn (eastern WA shrub-steppe)
- WILDFIRE-FM was published May 2026 and its released weights are California-only
  by the authors' own `training_scope.json` — you had read this
- Whether those weights transfer to Washington was untested — an open question
- NASA's FEDS archive covers WA 2018–2021 and its NRT feed resumes 2026
- FireSenseNet (arXiv:2604.07675, April 2026) had already reported persistence
  dominance and wind-as-noise — this is prior art you knew going in

Questions only you can answer:
- Why Washington, and why does this matter to someone here?
- What would a working 12-hour spread forecast change operationally? *(This is the
  weakest part of the project — see `WINNING.md` Gap 2. If an expert replies to
  your outreach before you write this, use their answer.)*

## b. RESEARCH QUESTION(S), HYPOTHESIS(ES), ENGINEERING GOAL(S), EXPECTED OUTCOMES

> *"How is this based on the rationale described above?"*

Your project has both a science question and an engineering goal; the form
accommodates both. Yours were, in substance:

- **Question:** do the released WILDFIRE-FM checkpoints retain skill in Washington?
- **Hypothesis:** state what you actually expected in August, including that
  persistence would be a strong baseline (you had FireSenseNet's result)
- **Engineering goal:** build a Washington fire progression dataset and a spread
  model that conditions on prior fire state, and beat a defensible baseline
- **Expected outcomes:** what you thought you would see, not what you saw

Note honestly that the original scope included an annual-grass cure-state input
that was not built. Scope that changes is normal and the addendum is where it goes.

## c. PROCEDURES

> *"Detail all procedures and experimental design including list of materials,
> methods for data collection, and when applicable, the source of data used.
> Describe your project delineating what you will do and what will be done by
> your mentor."*

**List of materials** — no physical materials. A personal computer (Apple M4 Pro,
24 GB), Python with PyTorch, NumPy, SciPy, rasterio, pyproj, shapely, xarray,
cfgrib. All datasets above are publicly available at no cost.

**Methods, in the order you did them.** The code is the record; each file is one
procedure:

| step | file |
|---|---|
| VIIRS retrieval and caching | `src/viirs_cache.py` |
| persistent thermal anomaly filtering | `src/anomaly_filter.py` |
| HRRR retrieval and regridding | `src/build_wa_input.py` |
| static and terrain layers | `src/build_region_statics.py`, `src/build_terrain.py` |
| WILDFIRE-FM inference | `src/run_inference.py`, `src/run_season.py` |
| scoring under three matching rules | `src/evaluate.py` |
| mechanism diagnostics | `src/diagnose.py`, `src/compare_regions.py` |
| object-based fire tracking | `src/fire_tracker.py` |
| FEDS validation and parameter calibration | `src/validate_against_feds.py` |
| tile construction | `src/build_spread_dataset.py` |
| model, training, evaluation | `src/spread_model.py`, `src/train_spread.py` |

**Delineation of work.** Answer directly: there is no mentor and no institutional
facility. But see the AI disclosure section below — this is where that gets
declared, and it is not optional.

## d. RISK AND SAFETY

> *"Identify any potential risks and safety precautions needed."*

Do not leave this blank. Cover: no physical, chemical, or biological risk;
computational work only; no human participants or vertebrates. Then say something
real about **data handling** — the ORNL LandScan license, why the raster is not
redistributed, and that population data is used only as a gridded covariate.
That is a genuine risk consideration and most computational plans ignore it.

## e. DATA ANALYSIS

> *"Describe the procedures you will use to analyze the data/results."*

**This is your strongest section and most entrants write one sentence here.** The
methods, all already in the repository:

- AUROC per forecast time against observed detections; below-chance rate
- F1 under three matching rules — exact, tolerated, union (`src/evaluate.py`)
- persistence and dilated-persistence baselines, ratio comparison
- variance decomposition into time-mean map and residual
- Spearman rank correlations against population, housing, observed fire frequency
- seed sweep across all five released checkpoints, plus their ensemble
- California in-domain control
- greedy IoU matching against FEDS; recall on fires ≥1 km², median IoU, area ratio
- leave-one-season-out cross-validation, 8 folds, split by season never by tile
- normalisation statistics from the training fold only
- operating threshold selected on validation, applied to test
- metrics restricted to newly ignited cells
- Wilcoxon signed-rank across folds; Spearman for fold-level correlations
- explicit statement of the n = 8 multiple-comparison limit

## f. BIBLIOGRAPHY

> *"List major references… from your literature review."*

**ISEF prohibits AI-generated citations and starter bibliographies**, so format
these yourself from the sources you actually read. The ones cited in
`findings.md`, which you should verify against the papers rather than trusting
the file:

- Xu, Dai, Chang, Wang & Dong (2026), arXiv:2605.18911
- Han et al. (2026), *FireSenseNet*, arXiv:2604.07675
- Gerard, Zhao & Sullivan (2023), *WildfireSpreadTS*, NeurIPS Datasets & Benchmarks
- Funk (2026), arXiv:2605.03148
- Liu & Mostafavi (2025), *WildfireGenome*, arXiv:2511.11589
- Chen et al. (2022), *Scientific Data* — the tracking method this dataset follows

---

## The addendum / project summary

Required because the research changed after the plan:

> *"If changes are made during the research… such changes can be added to the
> original research plan as an addendum… this addendum serves as a project
> summary to explain research that was conducted."*

Changes to declare, all documented in the repository with dates:

1. Added the California in-domain control, to test whether the Washington result
   was an out-of-region artifact
2. Added the five-checkpoint seed sweep and the ensemble
3. Added the persistent-anomaly filter, later scoped per year after it
   over-removed detections
4. Calibrated tracker parameters against FEDS by grid search; extended the grid
   after the first optimum landed on the search box wall
5. Ran the wind-upweighting ablation — a negative result, retained and reported
6. **Self-audit found three errors** (`AUDIT.md`): threshold selected on the test
   fold, neighbourhood-matching bookkeeping, and the wind ablation scored at test
   thresholds — the third retracted a result that had favoured the project
7. Annual-grass cure-state input: planned, not implemented; remains future work

---

## AI disclosure — read this before writing anything

ISEF's rules on this are specific, and they apply retroactively to work already
done. From the Generative AI Use Table:

**Never acceptable:**
- using AI to initially write the research plan, abstract, paper, **or poster**
- asking AI to write an abstract or any section of the paper and submitting it
- using AI to produce your conclusions or future steps
- using AI to add points to your paper
- producing a starter bibliography or citations

**Acceptable with explicit citation and a log of prompts:**
- using AI to write initial code — *"stating which portions of the code were AI
  generated and with a log of the prompts"*
- using AI to help identify appropriate statistical tests or software tools —
  *"Interpretation of data must be done by the student researcher"*
- guidance or refinement **after** you have completed your own initial draft
- AI-produced flowcharts, graphics, or images, clearly marked as AI-generated

**Acceptable without citation:** summarising articles as a starting point for
your own reading; sharpening language where changes are limited to grammar and
syntax; fixing bibliography formatting, provided you verify every citation.

### What this means concretely here

Much of `src/` was written with AI assistance, and several documents in `docs/`
were AI-drafted. That is not disqualifying — but it must be handled:

- **Code:** allowed, and requires explicit citation of which portions were AI
  generated plus a prompt log. Plan to state this in the research plan and the
  project notebook.
- **`POSTER.md`:** AI-drafted. The poster is on the prohibited list. Treat this
  file as *notes on what to cover*, then write the board text yourself. Cite it
  as guidance-after-draft only if you use it that way.
- **`findings.md`:** AI-drafted in large part. It cannot become your research
  paper by editing. Write the paper yourself from the results; use this as a
  reference for what happened.
- **The one-pager:** AI-drafted. Fine as an outreach attachment to scientists.
  Not fine as a fair document without rewriting in your own words.
- **This worksheet:** structure and your own facts. The plan you write from it
  must be yours.

### The prompt log

The table asks for a prompt log three separate times, and calls it "part of your
research notebook." Every session that produced code or analysis here is already
recorded in the Claude Code transcripts under
`~/.claude/projects/-Users-rishabh/`. Export them, date them, and put them in the
3-ring notebook.

**Doing this well is an advantage, not damage control.** WSSEF's logbook guidance
asks for authenticity and a visible record of how the work actually happened.
A complete, honest prompt log alongside a git history full of caught mistakes is
a stronger exhibit than a project claiming it needed no help.
