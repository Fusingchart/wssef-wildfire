"""Same-pass targets: the fire mask over (t+12h, t+24h] for every spread tile.

Every stored example pairs opposite VIIRS passes (see diurnal_split.py): the
input window holds one pass and the (t, t+12h] target holds the other. Skipping
one window gives a target from the SAME pass type as the input -- day->day for
00 UTC issues, night->night for 12 UTC -- so day/night detection differences
cannot be learned from the issue hour.

Inputs are unchanged (weather at t, mask over (t-12h, t]); only the target moves,
so this needs VIIRS detections only, no new HRRR. Written as a sidecar,
data/spread_y24/<same name>.npz, key `y`. Strict scoring reuses the burned mask
through t: a cell counts as new if it was never detected up to issue time.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np

sys.path.insert(0, "src")
import fire_tracker as FT
from build_spread_dataset import RES_M, STEP_H, TILE
from region import build_grid
from spread_data import list_tiles

Y24_DIR = "data/spread_y24"


def main():
    from pyproj import Transformer

    os.makedirs(Y24_DIR, exist_ok=True)
    xc, yc, _, _ = build_grid("WA", RES_M)
    fwd = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    lat, lon, t = FT.load_region_detections("WA")
    px, py = fwd.transform(lon, lat)
    ix = np.round((px - xc[0]) / RES_M).astype(int)
    iy = np.round((yc[0] - py) / RES_M).astype(int)
    inb = (ix >= 0) & (ix < len(xc)) & (iy >= 0) & (iy < len(yc))
    ix, iy, t = ix[inb], iy[inb], t[inb]
    order = np.argsort(t)
    ix, iy, t = ix[order], iy[order], t[order]

    sizes, check = [], 0
    for f in list_tiles():
        d = np.load(f)
        tend = datetime.fromisoformat(str(d["t"]))
        if tend.tzinfo is None:
            tend = tend.replace(tzinfo=timezone.utc)
        x0, y0 = (int(v) for v in d["origin"])

        def window(h0, h1):
            a = np.searchsorted(t, (tend + timedelta(hours=h0)).timestamp(), "right")
            b = np.searchsorted(t, (tend + timedelta(hours=h1)).timestamp(), "right")
            g = np.zeros((TILE, TILE), np.uint8)
            jx, jy = ix[a:b] - x0, iy[a:b] - y0
            k = (jx >= 0) & (jx < TILE) & (jy >= 0) & (jy < TILE)
            g[jy[k], jx[k]] = 1
            return g

        # the existing 12 h target must be reproduced exactly by the same code
        if not np.array_equal(window(0, STEP_H), d["y"].astype(np.uint8)):
            raise SystemExit(f"{f}: cannot reproduce stored target")
        check += 1
        y24 = window(STEP_H, 2 * STEP_H)
        sizes.append(y24.sum())
        np.savez_compressed(f"{Y24_DIR}/{os.path.basename(f)}", y=y24)
    s = np.array(sizes)
    print(f"{len(s):,} same-pass targets -> {Y24_DIR}  ({check:,} stored targets reproduced)")
    print(f"empty: {(s == 0).sum()}  (<2 cells: {(s < 2).sum()})  mean cells {s.mean():.1f}")


if __name__ == "__main__":
    main()
