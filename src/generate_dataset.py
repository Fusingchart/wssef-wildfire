"""Generate the Washington fire progression dataset, one file per season.

Runs the FEDS-calibrated tracker per year. Per-year is deliberate: pooling
seasons would let the tracker's association logic reach across a winter, and
keeps each season's anomaly filtering self-contained.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, "src")
import fire_tracker as FT


def main(*years):
    years = [int(y) for y in years] or list(range(2018, 2026))
    lat, lon, t = FT.load_region_detections("WA")
    yrs = np.array([datetime.fromtimestamp(x, timezone.utc).year for x in t])

    summary = []
    for y in years:
        m = yrs == y
        if not m.any():
            print(f"{y}: no detections"); continue
        fires = FT.track(lat[m], lon[m], t[m], verbose=False)
        rows = [h for f in fires.values() for h in f.history]
        out = f"out/wa_fire_tracks_{y}.jsonl"
        with open(out, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        peak = sorted((max(h["area_km2"] for h in f.history)
                       for f in fires.values()), reverse=True)
        tot = sum(peak)
        summary.append(dict(year=y, fires=len(fires), snapshots=len(rows),
                            total_km2=tot, largest_km2=peak[0] if peak else 0))
        print(f"  {y}: {len(fires):4d} fires  {len(rows):5d} snapshots  "
              f"{tot:8,.0f} km2 = {tot*247.105:10,.0f} ac  largest {peak[0]:6.1f} km2",
              flush=True)
    json.dump(summary, open("out/dataset_summary.json", "w"), indent=2)
    print(f"\nwrote {len(summary)} season files to out/")


if __name__ == "__main__":
    main(*sys.argv[1:])
