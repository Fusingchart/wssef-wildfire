"""Cache all VIIRS active-fire detections over Washington for a date range.

Downloads each VNP14IMG granule intersecting WA, extracts the fire-pixel
lat/lon/confidence plus a per-detection timestamp, then deletes the granule.
One compact npz per day; re-running skips days already cached.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone

import numpy as np

CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
TOKEN = open(".secrets/earthdata.token").read().strip()
WA_BBOX = (-125, 45, -116, 49)   # default; overridden by set_region()
CACHE = "data/viirs_cache"


def set_region(name: str):
    """Point the cache at a different region (see region.REGIONS)."""
    global WA_BBOX, CACHE
    from region import bbox
    WA_BBOX = bbox(name)
    CACHE = f"data/viirs_cache_{name}"
    os.makedirs(CACHE, exist_ok=True)


def granules_for_day(d: date) -> list[dict]:
    t0 = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
    t1 = t0 + timedelta(days=1)
    url = (f"{CMR}?short_name=VNP14IMG"
           f"&temporal={t0:%Y-%m-%dT%H:%M:%SZ},{t1:%Y-%m-%dT%H:%M:%SZ}"
           f"&bounding_box={','.join(map(str, WA_BBOX))}&page_size=200")
    for attempt in range(3):
        try:
            out = subprocess.run(["curl", "-sL", "--max-time", "90", url],
                                 capture_output=True, text=True, check=True).stdout
            entries = json.loads(out)["feed"]["entry"]
            break
        except Exception:
            if attempt == 2:
                return []
    res = []
    for e in entries:
        nc = [l["href"] for l in e.get("links", []) if l.get("href", "").endswith(".nc")]
        if nc:
            res.append({"name": e["title"], "url": nc[0], "time": e["time_start"]})
    return res


def harvest_day(d: date) -> dict | None:
    import netCDF4 as nc

    out_path = os.path.join(CACHE, f"{d:%Y-%m-%d}.npz")
    if os.path.exists(out_path):
        return None

    grans = granules_for_day(d)
    lats, lons, confs, times = [], [], [], []
    for g in grans:
        tmp = os.path.join(CACHE, "_tmp.nc")
        r = subprocess.run(["curl", "-sL", "--max-time", "240", "-H",
                            f"Authorization: Bearer {TOKEN}", g["url"], "-o", tmp])
        if r.returncode != 0 or not os.path.exists(tmp):
            continue
        try:
            ds = nc.Dataset(tmp)
            if "FP_latitude" in ds.variables:
                la = np.asarray(ds.variables["FP_latitude"][:])
                lo = np.asarray(ds.variables["FP_longitude"][:])
                cf = (np.asarray(ds.variables["FP_confidence"][:])
                      if "FP_confidence" in ds.variables else np.full(la.shape, 9))
                m = ((la > WA_BBOX[1]) & (la < WA_BBOX[3])
                     & (lo > WA_BBOX[0]) & (lo < WA_BBOX[2]))
                if m.sum():
                    gt = datetime.strptime(g["time"][:19], "%Y-%m-%dT%H:%M:%S").replace(
                        tzinfo=timezone.utc).timestamp()
                    lats.append(la[m]); lons.append(lo[m]); confs.append(cf[m])
                    times.append(np.full(int(m.sum()), gt))
            ds.close()
        except Exception:
            pass
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    pack = dict(
        lat=np.concatenate(lats) if lats else np.zeros(0),
        lon=np.concatenate(lons) if lons else np.zeros(0),
        conf=np.concatenate(confs) if confs else np.zeros(0),
        t=np.concatenate(times) if times else np.zeros(0),
    )
    np.savez_compressed(out_path, **pack)
    return dict(day=str(d), granules=len(grans), detections=len(pack["lat"]))


def main(start: str = "2025-06-01", end: str = "2025-09-30", region: str | None = None) -> None:
    if region:
        set_region(region)
    os.makedirs(CACHE, exist_ok=True)
    print(f"region bbox: {WA_BBOX}  cache: {CACHE}")
    d0 = date.fromisoformat(start)
    d1 = date.fromisoformat(end)
    n = (d1 - d0).days + 1
    total = 0
    for i in range(n):
        d = d0 + timedelta(days=i)
        r = harvest_day(d)
        if r is None:
            continue
        total += r["detections"]
        print(f"[{i+1:3d}/{n}] {r['day']}  granules={r['granules']:3d}  "
              f"detections={r['detections']:6d}  running total={total:,}", flush=True)
    print(f"\ndone. cached {n} days.")


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
