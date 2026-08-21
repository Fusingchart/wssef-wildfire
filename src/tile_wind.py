"""Precompute a per-tile wind statistic for wind-aware sampling.

Cached once so the training loop never reloads tiles just to weight them.
Statistic is the 95th-percentile 10 m wind speed inside the tile: max alone is
noisy (a single grid cell), and the mean washes out the gusty conditions that
actually drive blow-up runs.
"""
from __future__ import annotations
import json, sys
import numpy as np
sys.path.insert(0, "src")
from spread_data import list_tiles, tile_year

OUT = "out/tile_wind.json"

def main():
    tiles = list_tiles()
    stats = {}
    for i, f in enumerate(tiles):
        d = np.load(f)["x"]
        spd = np.hypot(d[2], d[3])          # u10, v10 -> speed
        stats[f] = float(np.percentile(spd, 95))
        if i % 500 == 0:
            print(f"  {i}/{len(tiles)}", flush=True)
    json.dump(stats, open(OUT, "w"))
    v = np.array(list(stats.values()))
    print(f"\n{len(stats)} tiles  p95-wind: median {np.median(v):.1f}  "
          f"p90 {np.percentile(v,90):.1f}  max {v.max():.1f} m/s")
    print("\nby season (median of per-tile p95 wind):")
    for y in sorted({tile_year(t) for t in tiles}):
        yv = np.array([s for f, s in stats.items() if tile_year(f) == y])
        print(f"  {y}: median {np.median(yv):5.1f}  p90 {np.percentile(yv,90):5.1f}  "
              f"frac>10m/s {100*np.mean(yv>10):5.1f}%")

if __name__ == "__main__":
    main()
