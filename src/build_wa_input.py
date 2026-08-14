"""Build a WILDFIRE-FM 16-channel input tensor over Washington from real HRRR data.

The released checkpoint expects native physical units on a 5 km EPSG:5070 grid,
channel order per models/wildfire_fm/input_channels.json. HRRR is fetched by byte
range using the .idx sidecar so we pull ~2 MB instead of a 130 MB file.
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

HRRR_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"

# channel index -> (idx-file search string, cfgrib shortName we expect)
HRRR_VARS = [
    (0, "TMP:2 m above ground", "t2m"),
    (1, "DPT:2 m above ground", "d2m"),
    (2, "UGRD:10 m above ground", "u10"),
    (3, "VGRD:10 m above ground", "v10"),
    (4, "CAPE:surface", "cape"),
    (5, "PRES:surface", "sp"),
    (6, "HPBL:surface", "blh"),
    (7, "VIS:surface", "vis"),
    (8, "PRATE:surface", "prate"),
    (9, "APCP:surface", "tp"),
]

# Washington bounding box (WGS84)
WA_LON = (-124.9, -116.8)
WA_LAT = (45.4, 49.1)
GRID_RES_M = 5000.0
CRS_TARGET = "EPSG:5070"


def fetch_hrrr_messages(date: str, hour: str, workdir: str) -> dict[str, str]:
    """Byte-range fetch each needed GRIB message into its own file."""
    stem = f"hrrr.{date}/conus/hrrr.t{hour}z.wrfsfcf00.grib2"
    idx_path = os.path.join(workdir, f"hrrr_{date}_{hour}.idx")
    if not os.path.exists(idx_path):
        subprocess.run(
            ["curl", "-sf", f"{HRRR_BASE}/{stem}.idx", "-o", idx_path], check=True
        )

    lines = open(idx_path).read().strip().split("\n")
    offsets = [int(ln.split(":")[1]) for ln in lines]

    out: dict[str, str] = {}
    for _, needle, short in HRRR_VARS:
        hit = next((i for i, ln in enumerate(lines) if f":{needle}:" in ln), None)
        if hit is None:
            raise RuntimeError(f"variable not found in idx: {needle}")
        start = offsets[hit]
        end = offsets[hit + 1] - 1 if hit + 1 < len(offsets) else ""
        dst = os.path.join(workdir, f"hrrr_{date}_{hour}_{short}.grib2")
        if not os.path.exists(dst):
            subprocess.run(
                ["curl", "-sf", "-r", f"{start}-{end}", f"{HRRR_BASE}/{stem}", "-o", dst],
                check=True,
            )
        out[short] = dst
    return out


def build_target_grid():
    """5 km EPSG:5070 grid covering Washington, snapped to the 5 km origin."""
    from pyproj import Transformer

    fwd = Transformer.from_crs("EPSG:4326", CRS_TARGET, always_xy=True)
    corners_lon = [WA_LON[0], WA_LON[1], WA_LON[0], WA_LON[1]]
    corners_lat = [WA_LAT[0], WA_LAT[0], WA_LAT[1], WA_LAT[1]]
    xs, ys = fwd.transform(corners_lon, corners_lat)

    x0 = np.floor(min(xs) / GRID_RES_M) * GRID_RES_M
    x1 = np.ceil(max(xs) / GRID_RES_M) * GRID_RES_M
    y0 = np.floor(min(ys) / GRID_RES_M) * GRID_RES_M
    y1 = np.ceil(max(ys) / GRID_RES_M) * GRID_RES_M

    xc = np.arange(x0 + GRID_RES_M / 2, x1, GRID_RES_M)
    yc = np.arange(y1 - GRID_RES_M / 2, y0, -GRID_RES_M)  # north-up
    xx, yy = np.meshgrid(xc, yc)

    inv = Transformer.from_crs(CRS_TARGET, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(xx.ravel(), yy.ravel())
    return xc, yc, lon.reshape(xx.shape), lat.reshape(xx.shape)


def main(date: str, hour: str) -> None:
    import xarray as xr
    from scipy.spatial import cKDTree

    workdir = "data"
    os.makedirs(workdir, exist_ok=True)

    print(f"HRRR {date} {hour}z — byte-range fetching {len(HRRR_VARS)} messages")
    paths = fetch_hrrr_messages(date, hour, workdir)
    total_mb = sum(os.path.getsize(p) for p in paths.values()) / 1e6
    print(f"  fetched {total_mb:.1f} MB total\n")

    xc, yc, tgt_lon, tgt_lat = build_target_grid()
    print(f"WA target grid: {len(yc)} x {len(xc)} @ {GRID_RES_M:.0f} m {CRS_TARGET}")
    print(f"  lon {tgt_lon.min():.2f}..{tgt_lon.max():.2f}  lat {tgt_lat.min():.2f}..{tgt_lat.max():.2f}\n")

    tree = None
    channels = np.zeros((16, len(yc), len(xc)), dtype=np.float32)

    for ci, needle, short in HRRR_VARS:
        ds = xr.open_dataset(paths[short], engine="cfgrib", backend_kwargs={"indexpath": ""})
        var = [v for v in ds.data_vars][0]
        arr = ds[var].values
        src_lat = ds.latitude.values
        src_lon = ds.longitude.values
        src_lon = np.where(src_lon > 180, src_lon - 360, src_lon)

        if tree is None:
            tree = cKDTree(np.column_stack([src_lon.ravel(), src_lat.ravel()]))
            _, idx = tree.query(np.column_stack([tgt_lon.ravel(), tgt_lat.ravel()]), k=1)
            nn_idx = idx

        vals = arr.ravel()[nn_idx].reshape(tgt_lon.shape)
        vals = np.where(np.isfinite(vals) & (vals > -9000), vals, 0.0)
        channels[ci] = vals.astype(np.float32)
        print(f"  ch{ci:>2} {short:<6} {var:<12} src{arr.shape} -> "
              f"[{vals.min():10.2f}, {vals.max():10.2f}]")
        ds.close()

    channels[10] = 1.0  # firewx_valid: constant in the released regional cache
    channels[11] = 0.0  # static_valid: no static layers loaded yet
    # channels 12-15 (fuel_fbfm40, canopy_cover, housing_density, population) stay 0

    out = f"out/wa_input_{date}_{hour}z.npz"
    np.savez_compressed(out, channels=channels, x=xc, y=yc, lon=tgt_lon, lat=tgt_lat,
                        statics_present=False)
    print(f"\nwrote {out}  shape={channels.shape}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "20250719",
         sys.argv[2] if len(sys.argv) > 2 else "18")
