# WSSEF 2027 — Washington wildfire spread

Testing whether WILDFIRE-FM (California-trained) transfers to Washington,
then building a WA-specialized model and the WA fire spread dataset it needs.

## Status
- [x] WILDFIRE-FM weights pulled + sha256 verified (seed 42)
- [x] Architecture loads strict=True, runs on MPS
- [x] Real HRRR fetched by byte-range, regridded to 5 km EPSG:5070 over WA
- [x] End-to-end inference runs
- [ ] Static channels 12-15 (LANDFIRE FBFM40/CC, WRC housing, LandScan pop)
- [ ] FIRMS ground truth
- [ ] Valid evaluation under fixed contract (exact/tolerated/union matching)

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
