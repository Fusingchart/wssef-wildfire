# Getting from mid-pack to competitive

`DELIVERABLES.md` covers what the fairs *require*. This covers what separates a
third-place project from a first-place one, based on what actually won at ISEF
2026 and CSRSEF 2025.

**The honest starting point.** In Earth & Environmental Sciences at ISEF 2026,
projects framed as "machine learning predicts an environmental variable better
than a baseline" clustered at **third and fourth award**: tornado prediction,
coral bleaching prediction, hurricane forecasting, crop yield forecasting,
precipitation prediction. As currently framed, this project sits in that cluster.

What placed higher in the same category:

- **Second:** *"Physics-Anchored Short-Term Earthquake Hazard Characterization"*
  — physics plus ML, not ML alone.
- **Second:** *"AquaShift: ...as a Leading Indicator of ...Bloom Onset"* — framed
  as a discovery of a mechanism, not as a benchmark improvement.
- **First:** novel physical and chemical experiments.

And at the very top of the fair, the $100,000 award went to pure computational
work with no physical artifact anywhere — so there is no ceiling on this kind of
project. The gap is framing and anchoring, not subject matter.

---

## Tier 1 — Substance. Changes what the project *is*.

### 1. Three-seed replication
**Why:** the headline (0.227 vs 0.180, 7/8, p = 0.039) is a single training run,
made before seeding existed. It is not reproducible and its variance is unknown.
Everything else on this list is built on that number.
**Effort:** ~4 h compute, script already written (`src/seed_replication.py`).
**Risk:** it could weaken the result. Better to know in September than in March.
**Blocks:** items 2, 7, 8, and the abstract.

### 2. Wind- and slope-alignment channels — *the highest-value item here*
**Why:** this is the "physics-anchored" move that separated second from third in
this exact category. Right now the model receives raw wind components and must
independently learn the geometry of *"am I downwind of the fire?"* from 3,028
examples. Computing it directly and handing it over encodes a century-old fact
(fire runs downwind and upslope) instead of hoping the network rediscovers it.

Two new channels, both derived at load time from data already in each tile:
- direction from nearest burning cell to this cell, dotted with the wind vector
- the same direction, dotted with the uphill gradient

**Why it is not the fix that already failed.** Wind upweighting failed because
only 53 high-wind tiles exist and resampling cannot create data. A physics feature
needs no extra data — every tile teaches the same geometric relationship.
**Effort:** ~1 day to implement, ~4 h to re-run folds. **No dataset rebuild** —
wind, fire mask, slope and aspect are already channels 2, 3, 10, 14–16.
**Risk:** it may do nothing, which is itself reportable. Decide in advance to
publish either outcome.

### 3. An operational metric
**Why:** this is the weakest part of the project and the one a judge will find.
"F1 on newly ignited cells" is not a quantity anyone in fire management uses. The
Creativity & Impact block is 20 points and currently has little to grip.
**What:** something a fire manager recognises — area correctly flagged as
threatened, lead time on a directional run, or a decision-relevant cost ratio.
**Effort:** small, once the definition is right. Getting the definition right is
the hard part, which is why the outreach emails matter.
**Depends on:** expert input (item 10) — do not invent this alone.

---

## Tier 2 — Legibility. Changes how the project *reads*.

### 4. Name the system
Every Grand Champion had one: ForeCAT, SmartStrings, SPINO, HAMMER, Harmoni,
AquaShift, TorSight. This project has "a U-Net." A named thing reads as an
artifact someone built; an unnamed model reads as an experiment someone ran.
**Effort:** an hour of thinking. Name the *system* (dataset + model), not the
network.

### 5. Reframe from benchmark to discovery
Two genuine findings are currently reported as benchmark numbers:
- a published foundation model predicts fire **where people live** — r = +0.43
  with population, +0.009 with observed fire
- this model wins on **precision, not recall** — it chooses directions rather
  than blooming uniformly, which is a mechanistic claim about *how* fire spreads

AquaShift won second by framing its result as a leading indicator rather than a
better score. Same move applies here.
**Effort:** rewriting, no new work.

### 6. Put the dataset forward
Nobody in the ISEF award list built a dataset filling a documented four-year hole
in a NASA product. Forecasting models are common; the data underneath them is
not. Right now this reads as step two of the methods.
**Effort:** restructuring the narrative. It should be a headline contribution.

### 7. Retitle
The current working title names the topic. Winning titles name the artifact and
its purpose. Do this after items 1, 2 and 4 land, since the title should describe
the finished thing.

---

## Tier 3 — Presence. Changes what a judge *experiences*.

### 8. The animation
Three panels stepping forward 12 hours at a time on a real fire from a held-out
season: what actually burned, what this model predicted, what dilated persistence
predicted. Dilation blooms outward like a stain; this model reaches in a
direction.

That is the precision result made visible in four seconds instead of parsed from
0.18 versus 0.11. It is also the thing running on a laptop at the table — the
closest this project gets to a physical artifact.
**Effort:** ~1 day. **Do after item 2**, so it shows the final model.

### 9. Public dataset release with a DOI
Makes the dataset a citable object other people can use, rather than a claim on a
poster. Zenodo issues DOIs for free.
**Blocked by:** the ORNL-licensed LandScan raster still in git history. That has
to be removed with `git filter-repo` before any public remote exists.
**Effort:** half a day, mostly the history rewrite.

### 10. Expert contact
One sentence from a working fire scientist — that the approach is sound, or that
the operational framing is right — converts "student project" into "work someone
in the field engaged with." It also unblocks item 3.
**Status:** three drafts sit unsent in Gmail. They need rewriting around the
build, since they still describe this as an evaluation project.
**Effort:** an evening. **Longest lead time on this list** — replies take weeks,
so this should go out first.

---

## Tier 4 — Points most entrants leave on the table.

### 11. Special award targeting
Dozens are given at both fairs, judged by separate panels, and most students
apply for none. Direct hits available here: **NASA** (Earth system science),
**NOAA** ("Taking the Pulse of the Planet"), **Environmental Science Research**,
**Statistical Thinking** — which is where the audit work finally becomes a prize
rather than an invisible virtue — plus Sigma Xi and the sustainability awards.
One board, several prizes.
**Effort:** identify at registration, then near-zero.

### 12. The research paper
Not required, "strongly recommended for judging," and it goes in the 3-ring
notebook. Most entrants skip it. Must be written by the student — `findings.md`
cannot be edited into it.

---

## What this project does *not* need

- **A physical device.** The $100,000 award went to simulation software.
- **A new subject.** Registration closes 1 December and the research window is
  fixed; a project started now would have no dataset and no audit trail.
- **More data sources.** Six is already more than most projects integrate.
- **A bigger model.** Nothing here is limited by capacity.

---

## Sequence

| when | what |
|---|---|
| **now** | 10 — rewrite and send the outreach emails (longest lead time) |
| **now** | 1 — three-seed replication |
| **Sept** | 2 — alignment channels, then re-run folds |
| **Oct** | 3 — operational metric, once an expert has replied · 9 — history rewrite and DOI |
| **Oct–Nov** | 4, 5, 6, 7 — naming and reframing, once results are final |
| **Nov** | 8 — the animation, on the final model |
| **Dec–Feb** | 12 — research paper · 11 — special awards · board build |

Items 1 and 2 are the only ones that can change the result. Everything else
changes how the same result is received — which, based on the award data, is
where most of the distance actually is.
