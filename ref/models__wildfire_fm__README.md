# WildFIRE-FM Checkpoints

This directory contains metadata for the released WildFIRE-FM seeded checkpoints.
The checkpoint files are stored on the Hugging Face Hub under:

```text
models/wildfire_fm/checkpoints/seed_1/best_firms_prauc.pt
models/wildfire_fm/checkpoints/seed_7/best_firms_prauc.pt
models/wildfire_fm/checkpoints/seed_42/best_firms_prauc.pt
models/wildfire_fm/checkpoints/seed_99/best_firms_prauc.pt
models/wildfire_fm/checkpoints/seed_123/best_firms_prauc.pt
```

Use `modeling_unet.py` to instantiate the compact U-Net architecture before loading a checkpoint state dict.
For tiled serving, use `tiled_inference.py` or an equivalent overlap/halo
stitching procedure. Avoid independent non-overlapping 32-by-32 tiles because
they can introduce tile-center and edge artifacts.
For the integration question checklist covering channel order, normalization,
CAPE selection, validity masks, static resampling, spatial aggregation, and
CONUS retraining status, see `../../docs/hugh_handoff_status.md`.

## Training scope

The released checkpoints are California regional weights trained for the 5 km
EPSG:5070 California grid. They should not be described as nationwide-trained
weights. A machine-readable scope file is stored in `training_scope.json`, and a
CONUS retraining recipe is provided in `../../training/NATIONWIDE_RETRAINING.md`.
The CONUS template includes random-containing positive tile placement and
optional train-split z-score normalization for continuous channels; no CONUS
checkpoint is released yet.

## Input channels

The checkpoints expect a fixed 16-channel tensor in `[channel, y, x]` order.
A machine-readable copy is stored in `input_channels.json`.
Channel order matters. The released checkpoints use native source units with no
mean/std normalization or min/max scaling. Invalid or missing values are
zero-filled, with validity-mask channels carried in the input tensor.

| Channels | Names | Source |
|---:|---|---|
| 0-9 | `t2m`, `d2m`, `u10`, `v10`, `cape`, `sp`, `blh`, `vis`, `prate`, `tp` | NOAA HRRR |
| 10 | `firewx_valid` | Cache-level dynamic input presence mask; 1.0 everywhere in this release |
| 11 | `static_valid` | Fraction of static layers valid after reprojection |
| 12-15 | `fuel_fbfm40`, `canopy_cover`, `housing_density`, `population` | LANDFIRE, WRC housing density, LandScan |

FIRMS detections are used to derive the occupancy target, not as an input
channel. WFIGS and MTBS are supporting event-level resources and are not part of
the pretrained occupancy input.

The two validity channels have different meanings. `firewx_valid` is a
cache-level dynamic input presence mask; in the released California regional
cache it is 1.0 everywhere and is not a per-variable HRRR missing-data mask.
`static_valid` is the fraction of the four static layers that are valid after
reprojection at each grid cell, so its possible values are 0.0, 0.25, 0.5, 0.75,
and 1.0.

For HRRR, `t2m` and `d2m` are 2 m fields in Kelvin; `u10` and `v10` are 10 m
wind components in m/s. The `cape` channel is selected from the HRRR surface
instantaneous group with `typeOfLevel=surface` and `stepType=instant`; it is not
the most-unstable or layer CAPE field.

## Custom spatial serving

The checkpoint remains a native-grid model. For web and client migration, use
`../../spatial_serving/grid_to_polygons.py` to aggregate probability maps to
any polygon-defined serving granularity. County, census tract, block group, and
fire district outputs are examples of the same custom-boundary workflow. This
supports user-defined granularities without changing the checkpoint or the
16-channel input contract.
