# Email 2 — PNW fire scientists (send after CA result is in)

## Who to approach

**Northwest Fire Science Consortium** — exists specifically to connect fire
research with practitioners, so unsolicited contact is within their remit
rather than an imposition. Best first door.

**UW School of Environmental & Forest Sciences** — fire ecology and fuels
group. Check the current roster rather than trusting any name I give you;
faculty and interests move. Look for people publishing on eastern Washington
fuels, the Okanogan, or PNW fire regimes.

**WSU** — rangeland and shrub-steppe ecology, relevant to the cheatgrass
cure-state half of the project.

Prefer someone in-state. For a March deadline, a person who can meet and
review a poster is worth more than a more famous remote correspondent.

---

## The email (short — the one-pager does the work)

**Subject:** High school research on wildfire model evaluation in WA — request for guidance

Dear Dr. ,

I'm a high school student in Washington working on a Washington State Science
and Engineering Fair project evaluating whether machine-learning wildfire
prediction models work in this state. I've attached a one-page summary of what
I have so far.

The short version: I applied a recently released wildfire foundation model to
301 six-hourly forecast times across the 2025 Washington season, using VIIRS
detections as ground truth, and found that its predictions are essentially
uncorrelated with where fire actually occurred — its output is a nearly static
map that tracks population rather than fuels or weather.

I'm reasonably confident in the machine-learning side, but much less so in the
fire-science side, and I'd rather find out now than in March. Three things in
particular worry me, all listed on the attached page — the most serious being
whether building a target from VIIRS overpasses introduces a day/night
sampling artifact that undermines the comparison.

Would you be willing to look at the summary and tell me whether the approach
is sound? If it turns out to be, I would very much value occasional guidance
as the project develops between now and March.

Thank you for your time,
Rishabh Rao

---

# ONE-PAGER (attach as PDF)

## Do machine-learning wildfire models work in Washington?

**Question.** WILDFIRE-FM, released May 2026, is described as the first
foundation model pretrained specifically for wildfire prediction. Its released
checkpoints are trained on a single California fire season (June–August 2024).
Washington's fire regime — cheatgrass-driven shrub-steppe east of the Cascades,
east-slope downslope winds — is not represented in that training data. Does the
model work here?

**Method.** 301 six-hourly forecast times, 1 June – 30 September 2025. Inputs
built to the model's published contract: 10 HRRR weather fields plus LANDFIRE
fuels and canopy, Wildfire Risk to Communities housing density, and LandScan
population, on a 5 km EPSG:5070 grid. Ground truth from VIIRS 375 m active-fire
detections (VNP14IMG), 2,885 fire cells. Persistent industrial thermal
anomalies removed (28 cells, 4.7% of detections — refineries at Cherry Point
and Anacortes, Nucor Steel Seattle, mills at Willamina and Boardman).
Evaluated under the three matching rules the model's own authors propose
(exact / tolerated / union), against a strictly causal persistence baseline.

**Results.**

| Pooled over all cells, all forecast times | precision | recall | F1 |
|---|---|---|---|
| WILDFIRE-FM (p ≥ 0.5) | 0.0008 | 0.285 | 0.0015 |
| Persistence (last observed fire) | 0.421 | 0.493 | 0.454 |

- Median AUROC **0.477** — below chance. Below 0.5 on **55% of forecast times**.
- Mean predicted probability at cells that burned: 0.2957. At land that didn't:
  0.2950. A difference of 0.0007.
- **95.4%** of prediction variance is a fixed spatial pattern; only 4.6% varies
  with weather. Median inter-timestep spatial rank correlation 0.926.
- That fixed pattern correlates **+0.43 with population** and **+0.009 with
  observed fire frequency**.
- Model recall at operational thresholds is 0.91–1.08× what randomly flagging
  the same fraction of the state would achieve.
- A leave-one-out fire climatology outperforms the model 96× on F1.

**Interpretation.** The model learned a population-shaped static prior rather
than fire behaviour, and this is intrinsic rather than a domain-shift artifact.
Run over the model's own October 2024 California test month (n=94), the
behaviour is identical — 95.7% static, +0.44 population correlation — but
apparent skill is far better (median AUROC 0.797). The difference is not that
population predicts fire in California: California's median land cell holds
zero people and essentially never burns, so a population prior earns its AUROC
by ranking empty terrain safe. Washington has no comparable empty non-burning
mass, so the same prior inverts. Persistence still beats the model 43x
in-domain.

All five released checkpoints show the same pattern (static fraction 93.9–97.5%,
population correlation +0.42 to +0.48, observed-fire correlation +0.009 to
+0.034). Averaging them makes performance worse, not better — the seeds share a
systematic bias rather than differing by independent noise.

## Where I would most value your judgement

1. **Overpass sampling.** My target is built from VIIRS detections within ±3 h
   of the 12-hour lead time. Day and night passes detect different populations
   of fire. When I corrected the persistence baseline to be strictly causal, it
   changed which pass fed the baseline and its score moved substantially. Is
   this a fatal confound, or manageable with a stated convention?

2. **Is the framing operationally meaningful?** Is 5 km / 12-hour fire
   occupancy a quantity Washington fire managers would ever act on? If not, I
   would rather know before building a specialised model around it.

3. **Persistent-anomaly filtering.** I classify a location as an industrial
   source if it shows ≥4 detection episodes spanning ≥45 days across ≥3 calendar
   months. It cleanly recovers the known refineries and mills, but I invented
   the thresholds. Is there a standard approach I should use instead?

4. **Fairness of the comparison.** Persistence uses recent fire location;
   WILDFIRE-FM takes no prior fire state as input at all. I think this is the
   substantive point — excluding fire state looks like a fatal design choice —
   but I want to be sure I'm not setting up a straw man.

5. **The eastern Washington angle.** My next step is adding annual-grass cure
   state (RCMAP weekly, RAP herbaceous cover) and prior-year precipitation as
   inputs, on the theory that static LANDFIRE fuel classes cannot represent
   cheatgrass curing. Is that ecologically sound for our shrub-steppe?

*Data and code: all public sources; nothing proprietary. Full write-up in
`docs/findings.md`; send that rather than this page to anyone who wants detail.*

**Note on sequencing:** send `03_ellison_nwfsc.md` first. A referral from the
Consortium coordinator turns this from a cold email into a warm one, and the
opening line becomes "Autumn Ellison suggested I contact you."*
