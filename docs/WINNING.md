# What it takes to win

Research into what actually places at CSRSEF and WSSEF, an honest assessment of
where this project stands against that, and a plan to 6 March 2027.

Sources are the fairs' own published award lists and rules — chiefly the
[CSRSEF 2025 awards list](https://dpa730eaqha29.cloudfront.net/mltnews/wp-content/uploads/2025/03/csrsef-awards-list_2025.pdf),
the WSSEF Grand Champion pages for 2023/2025/2026, and the WSSEF special-award
roster. Project titles are quoted because they are the useful signal; the
students who wrote them are minors and are not listed here.

---

## 1. The path, and the real odds

**CSRSEF comes first and is not optional.** King and Snohomish County students
must compete at the regional before entering the state fair. CSRSEF 2027 is
**6 March 2027**; the 2026 fair drew **440 students**. WSSEF follows in late
March (2026 was 27–28 March at Bremerton).

**Both fairs send finalists to ISEF independently.** This is the part most
people miss. CSRSEF is itself ISEF-affiliated: in 2025 it sent **five** projects
— one "Grand Champion, ISEF Finalist, With Distinction" (Best of Fair) plus four
"Grand Champion, ISEF Finalist". So the regional is not a qualifier to survive,
it is a competition to win outright, and there are two independent shots at ISEF.

Rough denominators, 2025–26 scale:

| outcome | approximate odds |
|---|---|
| category placement (top 4 of ~10 category groups) | ~1 in 11 |
| Grand Champion / ISEF finalist at CSRSEF | ~5 in 440, near 1% |
| any special award | far better — dozens are given, and most students do not target them |

That last row is the strategic point of this document.

---

## 2. What actually wins there

### 2.1 The closest analogue already won

CSRSEF 2025, first place in Applied Physics/Math/Mechanical Engineering, **and**
Grand Champion, **and** ISEF Finalist, **and** multiple special awards:

> **ForeCAT: Advancing Clear Air Turbulence Prediction for Aviation Safety with
> Atmospheric Physics Informed Neural Networks and Spatiotemporal Weather Data**

Strip the domain and that is structurally this project: a neural network
forecasting an atmospheric hazard from gridded weather and spatiotemporal data,
evaluated against a real operational need. It swept. **The shape of this project
is a proven winner at this specific fair** — which is worth knowing before
changing anything about it.

Note what ForeCAT has that this project currently does not: a **name**, a stated
**beneficiary** (aviation safety), and the phrase **physics-informed**.

### 2.2 Environmental science is a winning category here, not a consolation one

CSRSEF 2025 **Best of Fair** — the single top project — was
`EAEV-0002`, *"Enhancing Cloud Seeding Efficiency: Augmentation of Cloud
Condensation Nuclei Hygroscopicity and Identification of Optimal Cloud Targets."*
Atmospheric science, in the Environmental Science & Engineering group.

Other Environmental-group winners show the taste clearly:

- *Urban Heat Islands and Air Pollution Dispersion: A Geospatial Analysis*
- *Identifying Impact of Fishing Activity on Coral Bleaching using Remote Sensing Data*
- *AI-Driven Smart Irrigation: A Machine Learning Solution with Economic Modeling
  and Optimization for Drought Resilient Farming in the Yakama Nation*
- *Transforming Global Weed Management: Sustainable Solutions Powered by NASA Data*

Remote sensing, geospatial ML, regional and tribal relevance, NASA data. This
project sits squarely inside that cluster.

At WSSEF the environmental projects place too, though usually bronze: 2025 bronze
was foam-fractionation water purification, 2026 bronze was 6PPD-quinone
stormwater remediation — **the** Puget Sound salmon issue. Regional environmental
problems are rewarded.

### 2.3 Winners ship a named system

Look at the top-tier titles across both fairs: **ForeCAT**, **SmartStrings**,
**SPINO**, **HAMMER**, **RADAR**, **Oralytics**, **TimeScript**, **ImmunoCAR
Architect**, **Phoenix H2**. The naming is near-universal at the top and rare
further down.

The recurring title formula:

> **NAME: [Verb-ing] [domain outcome] for [beneficiary] with/using [method]**

Compare the current working title:

> *Fire-spread models that can't see the fire: diagnosing a published wildfire
> model and building one that works in Washington*

It leads with a **critique**, names no artifact, and names no beneficiary. It is
a good paper title and a weak fair title.

### 2.4 Computational projects can take the very top

WSSEF 2026 Gold was **SPINO**, a physics-informed Fourier Neural Operator
surrogate for transistor simulation — pure computation, no wet lab, no hardware.
2025 Gold was an AI system for violin pedagogy. The worry that "it's just a
model" caps the ceiling is not supported by the record.

---

## 3. Where this project actually stands

Scored honestly against the ISEF Grand Award rubric (100 points).

| criterion | pts | standing |
|---|---|---|
| Research Question | 10 | **Strong.** Focused, falsifiable, motivated by a real failure. |
| Design & Methodology | 15 | **Strong.** LOYO splits, train-fold-only normalisation, validation-chosen thresholds, an honest baseline built deliberately. Better than most of the field. |
| Execution | 20 | **Strong but thin at the top.** Real data pipeline, FEDS validation at 90.7% recall. The headline result is +0.047 F1, nominal *p* = 0.039, n = 8, **single seed**. |
| Creativity & Impact | 20 | **The weak one.** The dataset filling a four-year national gap is genuinely novel. But nothing states who benefits or what changes. "Beats a baseline on a metric" is not impact. |
| Presentation | 35 | **Not yet built.** Poster spec exists, figures exist, no board, no rehearsed interview. 25 of these 35 points are the interview. |

**The honest summary: methodology is already better than the field, and impact
is below it.** The rigour is real but currently invisible, and the effect size is
small enough that a statistically literate judge will press on it.

---

## 4. The five gaps that matter, ranked by leverage

### Gap 1 — No named artifact, and a critique-forward frame *(highest leverage, lowest cost)*

Every top winner ships a named thing. Rename and reframe so the build leads:

> **EMBER: Predicting 12-Hour Wildfire Spread in Washington from Satellite Fire
> Progression and Physics-Informed Terrain–Wind Features**

Alternatives if EMBER doesn't fit: **FIRESTEP**, **CASCADE**. The dataset gets
its own citable identity — *the Washington Fire Progression Dataset, 2018–2025*.

This costs a day and moves Creativity & Impact and Presentation together.

### Gap 2 — No stated beneficiary

Winners name who is helped: aviation safety, drought resilience for the Yakama
Nation, salmon in Puget Sound. This project must answer **"what would WA DNR do
differently?"**

This is exactly question 2 in the one-pager. **A single sentence from a real fire
manager converts a metric into impact** — which is why the outreach emails are
now on the critical path rather than a nice-to-have.

### Gap 3 — The result is thin, and one experiment could fix both that and the story

Two things are needed here, and the second is the interesting one.

**3a. Three-seed replication.** Converts a single unseeded draw into mean ±
spread. Already the top item in `AUDIT.md`. Non-negotiable — a judge asking "did
you run it more than once?" currently has no good answer.

**3b. A physics-informed wind-alignment channel.** Currently listed as future
work; it should be the next experiment. For each cell, encode whether it lies
**downwind of the current fire front** (dot product of the 10 m wind vector with
the direction from nearby burning cells) and whether it lies **upslope** of it.
Both are derivable from channels already in the tiles — no new data.

Why this specific experiment is worth more than its accuracy gain:

- It is the principled attempt after the naive fix failed. The project already
  has "found limitation → tried resampling → it made things worse → diagnosed
  why". Adding "→ engineered a physical feature → it worked" completes an arc
  that judges reward heavily under Creativity and under interview questioning.
- It earns the phrase **physics-informed**, which is what ForeCAT and SPINO both
  led with.
- If it fixes the 2020 fold, the single biggest weakness on the board disappears.
- **If it fails, that is still reportable** and the project loses nothing — the
  current result stands.

### Gap 4 — Nothing is released

A public, citable dataset is a far stronger claim than a described one. Deposit
the fire progression dataset on **Zenodo for a DOI** and put the code on GitHub.

**Blocker:** `git filter-repo` must first remove the 85 MB ORNL-licensed LandScan
raster from history (`AUDIT.md` outstanding item 3). Nothing can be published
until that is done.

### Gap 5 — Special awards are unclaimed, and this project is unusually well-placed

Dozens are given; most students target none. The same board and paper can win
several. Confirmed sponsors at these fairs and the case for each:

| award | why this project qualifies |
|---|---|
| **NASA** (Earth system science) | Built on NASA VIIRS and validated against NASA FEDS. A 2025 CSRSEF special award went to a project whose title was literally *"…Powered by NASA Data"*. Strongest single target. |
| **NOAA** ("Taking the Pulse of the Planet") | Ten NOAA HRRR channels are model inputs. |
| **Environmental Science Research** | Direct fit. |
| **Statistical Thinking** (WSSEF) | The differentiator. LOYO design, Wilcoxon, the multiple-comparison limit stated rather than hidden, a self-audit that retracted a favourable result. Most entrants cannot compete here. |
| **Sigma Xi** | Research rigour. |
| **Ricoh** / **Norman E. Borlaug** | Sustainability framing. |
| **GENIUS Olympiad** | Environmental; an additional competition, not just a prize. |
| **Association for Women Geoscientists** | Not eligible — listed only so it isn't chased by mistake. |

Several require their own short application or a checkbox at registration. **Read
the special-award list at registration time and apply for every one that fits.**

---

## 5. Category choice

**Recommendation: Environmental Science & Engineering — ISEF code EAEV,
subcategory Atmospheric Science (AIR).**

| option | case for | case against |
|---|---|---|
| **EAEV / Atmospheric Science** ✅ | Took Best of Fair in 2025. Aligns with the NASA and NOAA special awards. Judges are earth/environmental scientists who will grasp why a WA fire-progression dataset matters. | The ML sophistication may be under-appreciated by an ecology-trained judge. |
| PHYS / Applied Physics & Math | Where ForeCAT won. Judges more likely to appreciate the modelling. | Competes against aerospace and physics projects with hardware. |
| Embedded Systems & Software | Deepest ML judging. | The 2025 winners there were dev-tools and app projects; the fire science — the project's real strength — would go unvalued. |

EAEV also has the better honesty argument: this is an **environmental
measurement and forecasting** project that happens to use a neural network, not a
software project that happens to be about fire.

---

## 6. Plan to 6 March 2027

Twenty-seven weeks. Ordered so that anything which could invalidate later work
happens first.

**September — paperwork and the replication**
- **Registration opens in September.** Register on STEM Wizard as soon as it does.
- File Form 1, Form 1A (research plan), Form 1B, Form 2A, plus the student/parent
  consent form. A computational project on public data should need no prior
  SRC/IRB approval — *confirm this rather than assume it.*
- Download the Student Handbook and extract every deadline into a calendar.
- Run the **three-seed replication** (~4 h). If the headline moves, everything
  downstream changes, so this goes first.
- **Send the three outreach emails**, rewritten around the build. Gap 2 depends
  on a reply, and replies take weeks.

**October — the experiment that could change the story**
- Build the **wind-alignment and slope-alignment channels**; re-run all 8 folds.
- Whatever the outcome, write it up the way the wind ablation was written up.
- Follow up on outreach; ask specifically about operational meaning.

**November — release and impact**
- `git filter-repo` the LandScan blob; publish code to GitHub.
- Deposit the dataset on Zenodo; get the DOI.
- Re-run **California over June–September** to close the season confound
  (`AUDIT.md` item 2).
- Turn any expert reply into a defensible impact statement.

**December — write**
- Full research paper (ISEF allows one; most entrants skip it).
- Abstract, within the fair's character limit.
- Final title lock.

**January — build the board**
- Poster to the `POSTER.md` spec. Regenerate figures from `make_figures.py` so
  they carry the post-replication numbers.
- Print early. A reprint in February should be affordable in time.

**February — rehearse**
- Mock judging with someone who will interrupt. **The interview is 25 of 100
  points** and is the least-practised part of most projects.
- Drill the four questions in `POSTER.md`, especially *"how do you know you
  didn't tune on test?"*
- Submit every special-award application that fits.

**6 March — CSRSEF.** Then WSSEF in late March with the same board, revised on
whatever the regional judges probed.

---

## 7. Risks that would sink this regardless of quality

1. **Missed paperwork.** Disqualification is indifferent to how good the work is.
   Forms and deadlines are the single largest catastrophic risk and the easiest
   to eliminate. Do them in September.
2. **The three-seed replication weakens the headline.** Possible — the margin is
   +0.047 with n = 8. Better to find out in September than to build a board
   around a number that does not hold. If it does weaken, the project pivots to
   leading with the dataset, which stands on its own.
3. **No expert reply.** Then write the impact section from published WA DNR
   operational documents instead. Do not fabricate an endorsement.
4. **Over-claiming under pressure.** The temptation in an interview is to say the
   model "predicts wildfire spread." It beats a dilated-persistence baseline on
   newly ignited cells by 0.047 F1, nominally, on eight seasons. Saying the
   precise thing is a scored strength here, not a hedge.
