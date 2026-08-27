# What the fairs actually require, and what a winning version looks like

Every artifact CSRSEF and WSSEF ask for, the rule behind it, and what separates a
compliant one from a winning one — assessed against what this project already has.

Sources: CSRSEF's STEM Wizard portal and SRC pages, the
[WSSEF Logbook & Journal Guide](https://wssef.org/wp-content/uploads/2021/03/WSSEF-Logbook-Journal-Guide.pdf)
(explicitly co-authored with CSRSEF, so it governs both), ISEF
[Form 1A](https://sspcdn.blob.core.windows.net/files/Documents/SEP/ISEF/2026/Forms/1A-Student-Checklist-Research-Plan-Instructions.pdf),
[Display & Safety Rules](https://www.societyforscience.org/isef/international-rules/display-safety-rules/),
[Rules for All Projects](https://www.societyforscience.org/isef/international-rules/rules-for-all-projects/),
and [How to Write an ISEF Abstract](https://www.societyforscience.org/isef/how-to-write-an-isef-abstract/).

---

## 0. The calendar, with the dates that bind

| date | what |
|---|---|
| **1 Sep 2026** | CSRSEF registration opens; the SRC contact form goes live |
| **1 Dec 2026** | **CSRSEF registration deadline** |
| **2 Feb 2027** | **Final project approval deadline** — all STEM Wizard milestones green |
| **6 Mar 2027** | CSRSEF, in person *(one source says 7 Mar — confirm at registration)* |
| **3 Apr 2027** | WSSEF, grades 9–12, Bremerton High School |

Registration costs **$50**. The December deadline is the surprise — it is five
weeks from now, not five months, and it is three months earlier than the 2026
cycle's mid-January deadline.

**The 12-month rule.** Research may span no more than 12 continuous months, and
for this cycle must fall between January 2026 and May 2027. This project began
in August 2026, so it is comfortably inside the window — but it also means work
must *stop* being counted as new research well before ISEF if it ever gets there.
One project per student.

---

## 1. Paperwork — the only artifact that can disqualify you

**Required for every project**, regardless of subject:

- **Form 1** — Adult Sponsor Checklist / safety assessment
- **Form 1A** — Student Checklist, with the Research Plan attached
- **Form 1B** — Approval Form (student and parent signatures)
- **Form 2A** — Student Support Disclosure
- Student & Parent Consent and Compliance Form, via STEM Wizard
- CSRSEF's **SRC review request** — submit even though this project almost
  certainly needs no pre-approval. Confirm rather than assume; the fair says it is
  the student's responsibility to determine this.

Form 1A has two fields worth flagging for this project specifically:

- **Item 9, Source of Data** — tick *Other* and **"List all URL(s) in Research
  Plan."** Every source must be listed: LAADS/VIIRS, NOAA HRRR, LANDFIRE,
  USGS 3DEP, NASA FEDS, LandScan. This is not optional, and an incomplete list
  on a project built entirely from public data is the kind of thing an SRC notices.
- **Item 7** — actual experimentation start and end dates.

Not required here: Form 7 (continuation), IRB, IACUC — no human subjects, no
vertebrates, no hazardous agents.

---

## 2. Research Plan

**The rule that matters:** *"The Research Plan is to be written prior to
experimentation."* This project's research is largely already done, which the
rules anticipate and permit a clean path through:

> If changes are made during the research, they "can be added to the original
> research plan as an addendum… this addendum serves as a project summary to
> explain research that was conducted."

And explicitly: *"Some studies, such as an engineering design or mathematics
projects, will be less detailed in the initial project plan and will change
through the course of research."*

**So: write the plan as it honestly stood in August — evaluate WILDFIRE-FM in
Washington, build a fire progression dataset, train a spread model — and attach a
project summary describing what actually happened, including the wind ablation
that failed and the audit that retracted a result.** Do not backdate anything.
The addendum path exists precisely for this and is stronger than a suspiciously
prescient plan.

Required headings, verbatim:

- **RATIONALE** — background, why it matters, societal impact
- **RESEARCH QUESTION(S), HYPOTHESIS(ES), ENGINEERING GOAL(S), EXPECTED OUTCOMES**
- **Procedures** — materials, experimental design, data collection, source of data,
  and *what the student did versus what a mentor did*
- **Risk and Safety** — say "computational; no physical, biological or chemical
  risk" rather than leaving it blank
- **Data Analysis** — the procedures used to analyse results
- **BIBLIOGRAPHY**

**What a winning one looks like here:** most of it already exists.
`findings.md` is the rationale and analysis, `AUDIT.md` is the honest change
record, and the Data Analysis section is this project's strongest — leave-one-
season-out design, dilated persistence as the honest baseline, thresholds chosen
on validation, Wilcoxon signed-rank, and the multiple-comparison limit stated
rather than buried. Most research plans have one sentence under Data Analysis.

---

## 3. Abstract

- **250 words maximum** (≈1,800 characters), fitting a 5.5" × 6" box
- Four parts: **purpose, procedure, results, conclusions**
- Written **after** experimentation
- **No** acknowledgments, mentors, institutions, awards
- **No** tables, charts, graphs, or images
- Past tense, short complete sentences
- The stamped official abstract is displayed vertically at the booth, and the
  word "abstract" may not be used as a heading anywhere else on the display

**What a winning one looks like here:** the whole project will not fit, so pick.
The abstract should lead with the build and give the diagnosis one sentence. A
workable allocation: 1 sentence on why existing models fail, 2 on the dataset and
its FEDS validation, 3 on the model and the leave-one-season-out result with the
actual numbers, 1 on the limitation, 1 conclusion. Numbers survive the 250-word
cut better than adjectives; `90.7%`, `0.227 vs 0.180`, `7 of 8` all earn their space.

---

## 4. Logbook and project notebook — the biggest gap, and the biggest opportunity

This is the finding that should change what you do this week.

**WSSEF requires two physical documents**, and the guidance is co-published with
CSRSEF, so it governs both fairs:

1. **A bound logbook or scientific journal** — one per student. A composition
   notebook, grid-ruled. *"Logbooks are required for any high school student
   interviewed by the judges selecting the ISEF Finalists."*
2. **A 3-ring project notebook** — one per project: ISEF paperwork, research
   articles, computer printouts and analyses, **software programs**, relevant
   emails, and the final research report, all hole-punched.

Both are displayed at the project for judges to read.

**What judges say they want**, in their own words: daily activities, brainstorming,
notes on conversations with mentors, raw data, calculations, early conclusions,
redesigns, retest data, *"early and evolving versions of your software coding,
mathematics done once and then over again to make corrections."*

**What they say they do not want:** *"perfect, unblemished logbooks… that imply a
problem-free project with no changes, challenges, failures or redesigns"* and —
stated twice — *"do not recreate your documentation after completion of your
project so it will 'look good'."*

### Why this project is unusually well placed

Read that list again and then read this repository's history. Twenty-eight dated
commits. A pgrep deadlock that silently stalled a run for forty minutes. A FEDS
endpoint that truncated 70% of records without erroring. An anomaly filter that
pooled across years and over-removed 99 detections. A parameter sweep whose
optimum sat on the wall of a mis-specified box. `AUDIT.md`, which is nothing but
a record of mistakes found and fixed — including one that **retracted a result in
this project's favour**. A wind ablation that failed and was written up anyway.

This is exactly the artifact these judges say they almost never get. It is
currently invisible, because it lives in `git log`.

### How to build it honestly

- **Take WSSEF's electronic option for the work already done.** The guide allows
  it: *"Written logbooks are preferred but not required at WSSEF."* The git
  history is a genuinely contemporaneous dated record — that is the point of it.
  Print `git log` with dates and full messages, plus the dated correction notes
  already in `findings.md` and `AUDIT.md`.
- **Start a handwritten bound logbook now**, for September onward. Six months of
  the project remain. Date every entry as you make it.
- **Do not backfill handwritten pages for August.** That is the specific thing the
  guide warns against twice, and a judge who catches it has grounds to doubt
  everything else. The split — electronic for the completed phase, handwritten
  going forward — is honest and easy to explain in one sentence.
- **The 3-ring notebook is mostly assembly**: ISEF forms, the one-pager, the
  research paper, key printouts, the figures, and the outreach correspondence if
  any of it produces a reply.

---

## 4b. AI use — a requirement the rest of this document missed

ISEF publishes a
[Generative AI Use Table](https://sspcdn.blob.core.windows.net/files/Documents/SEP/ISEF/2026/Rules/Generative-AI-Use-Table.pdf)
and WSSEF publishes its [own guidance](https://wssef.org/artificial-intelligence-ai/).
Inappropriate AI use is grounds for the project to fail, so this belongs in the
required-artifacts list, not a footnote.

**Never acceptable:** using AI to initially write the research plan, abstract,
paper, or poster; to write any section submitted as your own; to produce
conclusions or future steps; to generate citations or a starter bibliography.

**Acceptable with explicit citation and a prompt log:** AI-written initial code,
stating which portions were AI generated; help identifying statistical tests or
tools, with interpretation done by the student; refinement *after* your own
initial draft exists; AI-generated graphics, clearly marked.

**Acceptable without citation:** summarising sources as a starting point for your
own reading; grammar and syntax polishing that does not change content;
bibliography formatting, with every citation verified.

This project used substantial AI assistance on code and on several `docs/` files.
That is permissible and citable, but it means the research plan, abstract,
research paper and poster text must be written by the student, and a prompt log
must go in the project notebook. See `RESEARCH_PLAN_WORKSHEET.md`.

---

## 5. Research paper

Not required by ISEF — *"a project data book and research paper are not required,
but are strongly recommended for judging purposes"* — and explicitly listed as a
component of the 3-ring notebook by WSSEF. Most entrants skip it.

Required structure for a science report: title page, statement of purpose,
hypothesis, materials and procedures, results and conclusions, discussion,
credits and bibliography.

**What a winning one looks like here:** `findings.md` is already ~600 lines of
exactly this content and needs restructuring, not writing. Budget a week in
December, not a month.

---

## 6. Display board

- **Tri-fold, 48" × 48"** total: 12" side panels, 24" centre, plus a 9" × 35" header
- Hard limits: 30" deep, 48" wide, 72" high from tabletop
- The stamped official abstract must be displayed, vertically
- **Not allowed:** commercial logos, institutional crests, trademarks; contact
  information of any kind — addresses, emails, **QR codes**; awards or medals;
  anything added after display approval
- Photographs need citations, and signed releases for identifiable people

Two traps for this project specifically:

- **No NASA, NOAA, USGS or LANDFIRE logos.** The instinct to badge the board with
  its data sources is a rule violation. Name the sources in text instead.
- **No QR code** linking to the repo or the dataset DOI. Put the DOI in the
  research paper and say it out loud in the interview.

The board spec in `POSTER.md` already matches the 12/24/12 geometry. It should be
checked once more against the no-contact-information rule before printing.

---

## 7. Interview

Judging at CSRSEF uses ISEF criteria, and the interview is **25 of the 100
points** — the largest single block. At WSSEF, a second round of interviews
selects Grand Champions and ISEF finalists, and that round is where the logbook
requirement bites.

`POSTER.md` already maps four likely questions to prepared ground. Add three
that the artifacts above will now invite:

- *"Can I see your logbook?"* — the answer should be eager, not apologetic
- *"Walk me through something that went wrong."* — you have an unusual number of
  good answers; pick the threshold leak, because the fix changed a published number
- *"What did your mentor do?"* — Form 1A asks this explicitly. Have the honest
  division of labour ready.

---

## 8. Status against every requirement

| artifact | required by | state |
|---|---|---|
| Forms 1, 1A, 1B, 2A + consent | both | **not started** — opens 1 Sep |
| SRC review request | CSRSEF | **not started** |
| Research plan + project summary addendum | both | drafts exist as `findings.md` / `AUDIT.md`; not in ISEF format |
| Abstract, ≤250 words | both | **not written** |
| **Bound logbook** | WSSEF, ISEF-finalist judging | **not started — start now** |
| **3-ring project notebook** | WSSEF | **not started**; contents mostly exist |
| Research paper | recommended, both | `findings.md` needs restructuring |
| Display board | both | spec done, not built |
| Interview | both | not rehearsed |
| Special-award applications | both | not identified at registration yet |
| AI prompt log + code attribution | ISEF & WSSEF rules | **not started** — transcripts exist, unexported |

Four of these can be finished in September. The logbook is the only one that
cannot be caught up later, because its value is in being contemporaneous.
