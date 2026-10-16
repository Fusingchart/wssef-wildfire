"""Add a season-to-date burned-area mask to every spread tile.

Why this exists: the stored input mask covers only (t-12h, t]. "New" cells were
defined as target cells absent from that mask, so a cell that burned yesterday,
went undetected for one overpass (smoke, cloud, smouldering below the VIIRS
threshold), and was detected again counted as NEW SPREAD. That is re-detection,
not spread, and it inflates new-cell scores for the model and dil1 alike.

The fix is a cumulative mask: every cell with any detection from the start of
the calendar year through t. A cell is genuinely new only if it is in the
target and NOT in this mask.

Written as a sidecar (data/spread_hist/<same name>.npz, key `burned`) rather
than by rewriting the tiles, because the tiles took days of HRRR downloads to
build and this needs only the VIIRS detections. Uses the same detection loader
and the same grid snapping as build_spread_dataset.py, so the stored previous
mask must be a subset of `burned` -- checked on every tile.
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, "src")
import fire_tracker as FT
from build_spread_dataset import RES_M, TILE
from region import build_grid
from spread_data import PREV_FIRE_CH, list_tiles, tile_year

HIST_DIR = "data/spread_hist"


def main():
    from pyproj import Transformer

    os.makedirs(HIST_DIR, exist_ok=True)
    xc, yc, _, _ = build_grid("WA", RES_M)
    fwd = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)

    lat, lon, t = FT.load_region_detections("WA")
    px, py = fwd.transform(lon, lat)
    ix = np.round((px - xc[0]) / RES_M).astype(int)
    iy = np.round((yc[0] - py) / RES_M).astype(int)
    inb = (ix >= 0) & (ix < len(xc)) & (iy >= 0) & (iy < len(yc))
    ix, iy, t = ix[inb], iy[inb], t[inb]
    yrs = np.array([datetime.fromtimestamp(x, timezone.utc).year for x in t])

    by_year = defaultdict(list)
    for f in list_tiles():
        by_year[tile_year(f)].append(f)

    stats = []
    for year in sorted(by_year):
        sel = np.where(yrs == year)[0]
        sel = sel[np.argsort(t[sel])]
        # tiles sorted by issue time, so the cumulative grid only ever grows
        tiles = []
        for f in by_year[year]:
            d = np.load(f)
            tend = datetime.fromisoformat(str(d["t"]))
            if tend.tzinfo is None:
                tend = tend.replace(tzinfo=timezone.utc)
            tiles.append((tend.timestamp(), f))
        tiles.sort()

        grid = np.zeros((len(yc), len(xc)), np.uint8)
        k = 0
        for tend, f in tiles:
            while k < len(sel) and t[sel[k]] <= tend:
                grid[iy[sel[k]], ix[sel[k]]] = 1
                k += 1
            d = np.load(f)
            x0, y0 = (int(v) for v in d["origin"])
            burned = grid[y0:y0 + TILE, x0:x0 + TILE].copy()
            prev = d["x"][PREV_FIRE_CH] > 0.5
            if (prev & ~burned.astype(bool)).any():
                raise SystemExit(f"{f}: previous mask not inside burned mask -- "
                                 "grid snapping disagrees with build_spread_dataset")
            tgt = d["y"].astype(bool)
            stats.append((year, (tgt & ~prev).sum(), (tgt & ~burned.astype(bool)).sum(),
                          prev.sum(), burned.sum()))
            np.savez_compressed(f"{HIST_DIR}/{os.path.basename(f)}", burned=burned)
        print(f"  {year}: {len(tiles)} tiles", flush=True)

    s = np.array(stats)
    print(f"\n{len(s):,} tiles written to {HIST_DIR}")
    print(f"{'year':<6}{'new (12h def)':>15}{'new (strict)':>14}{'re-detections':>15}"
          f"{'prev cells':>12}{'burned cells':>14}")
    for y in sorted(set(s[:, 0])):
        r = s[s[:, 0] == y]
        old, new = r[:, 1].sum(), r[:, 2].sum()
        print(f"{y:<6}{old:>15,}{new:>14,}{(old - new) / old:>14.1%}"
              f"{r[:, 3].sum():>12,}{r[:, 4].sum():>14,}")
    old, new = s[:, 1].sum(), s[:, 2].sum()
    print(f"{'all':<6}{old:>15,}{new:>14,}{(old - new) / old:>14.1%}")


if __name__ == "__main__":
    main()
