# Nationwide FireWx-FM Retraining Path

The released FireWx-FM checkpoints are California regional checkpoints. They are
not nationwide-trained weights. This folder now includes the CONUS cache and
training templates needed to retrain the same model class on nationwide data.

## Current released weights

| Item | Status |
|---|---|
| Released checkpoints | California regional FireWx-FM weights |
| Native grid in `input_channels.json` | California, 5 km, EPSG:5070 |
| Nationwide/CONUS checkpoint | Not released yet |
| Nationwide training recipe | Provided here |

## Why nationwide training is feasible

The core inputs used by the regional model have public nationwide or broader
coverage:

| Data role | Source | Nationwide availability |
|---|---|---|
| Dynamic weather | NOAA HRRR public archive | CONUS HRRR files are available from the public NOAA archive |
| Active-fire supervision | NASA FIRMS | FIRMS provides active-fire detections through global/area APIs |
| Fuel | LANDFIRE FBFM40 | CONUS product |
| Canopy | LANDFIRE Canopy Cover | CONUS product |
| Housing exposure | Wildfire Risk to Communities housing density | United States populated-area product |
| Population exposure | LandScan | Global annual product, subject to provider terms |

Raw provider data are not redistributed in this repository. Users should obtain
them under provider terms, then run the cache builder locally.

## Added configs

| Config | Purpose |
|---|---|
| `configs/stage1_cache_conus_hrrr_us_5km_l12_template.json` | Build a CONUS 5 km, 12-hour-lead HRRR/FIRMS/static cache. |
| `configs/train_firewx_fm_conus_seed7_template.json` | Train the compact U-Net on the CONUS cache. |

## Commands

Build the CONUS cache after preparing local HRRR, FIRMS, LANDFIRE, WRC, and
LandScan paths:

```bash
python training/build_phase1_cache_regional_hrrr.py \
  --config training/configs/stage1_cache_conus_hrrr_us_5km_l12_template.json
```

Train the model:

```bash
python training/train_cold_tiled_mainline.py \
  --config training/configs/train_firewx_fm_conus_seed7_template.json \
  --run-name firewx_fm_conus_seed7
```

## Serving-oriented settings in the CONUS template

The CONUS training template differs from the released California checkpoint
configuration in two serving-oriented ways:

- `positive_tile_placement` is set to `random_containing`, so a fire-positive
  cell can appear at different positions within a 32-by-32 training tile rather
  than always being centered.
- `input_normalization.enabled` is true for continuous channels
  `0-9, 13, 14, 15`. Weather, canopy, housing, and population channels are
  normalized from train-split full-map statistics. The dynamic mask, static
  validity mask, and categorical fuel code are left unnormalized.

These settings are intended for retraining a cleaner CONUS-serving model. They
do not change the already released California checkpoints, which use native
source units as documented in `models/wildfire_fm/input_channels.json`.

## Practical note

The CONUS grid is much larger than the California regional grid. Run cache
building and training on compute/storage infrastructure, not a login node. For
multi-year nationwide training, shard cache construction by year or season
before merging manifests.
