"""Validate the fire tracker against NASA's FEDS product on the 2018-2021 overlap.

FEDS (Chen et al.) covers Washington for 2018-2021; its archive stops there and
the near-real-time feed only resumes in 2026, leaving 2022-2025 unfilled
CONUS-wide. That gap is what this project's dataset fills -- but only if the
tracker agrees with FEDS where both exist.

This script fetches FEDS perimeters, runs the tracker over the same detections,
matches fires between the two, and reports agreement. With --sweep it grid
searches the tracker's three free parameters against FEDS agreement, turning
guessed thresholds into calibrated ones.
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

FEDS_URL = ("https://firenrt.delta-backend.com/collections/"
            "public.eis_fire_lf_perimeter_archive/items")
WA_BBOX = "-125,45,-116,49"
PAGE = 100   # server returns 0 rows for offset>=limit when limit=500


def fetch_feds(year: int, cache_path: str | None = None, verbose: bool = True) -> list[dict]:
    """Page through FEDS perimeters for one WA fire season.

    Do NOT pass f=json to this API. With it, the endpoint returns a bare list
    with no record count and silently truncates -- Jun-Oct 2020 came back as
    700 records against a true 2,367. Without it you get a proper GeoJSON
    FeatureCollection carrying numberMatched, which is used here to verify the
    fetch is complete.
    """
    import os
    cache_path = cache_path or f"data/feds_wa_{year}_junsep.json"
    if os.path.exists(cache_path):
        return json.load(open(cache_path))

    base = (f"{FEDS_URL}?bbox={WA_BBOX}"
            f"&datetime={year}-06-01T00:00:00Z/{year}-09-30T23:59:59Z")   # match the VIIRS cache window exactly

    def get(offset, limit):
        url = f"{base}&limit={limit}&offset={offset}"
        out = subprocess.run(["curl", "-sL", "--max-time", "120", url],
                             capture_output=True, text=True, check=True).stdout
        try:
            d = json.loads(out)
        except json.JSONDecodeError:
            return None, []
        if not isinstance(d, dict):
            raise RuntimeError("bare list response - f=json must not be set")
        return d.get("numberMatched"), d.get("features", [])

    expected, _ = get(0, 1)

    # The endpoint stops returning rows once a page's payload gets too large,
    # which happens on months with very large perimeters (Sept 2020 stalls at
    # 300 of 1,276 with limit=100 but completes at limit=25). Walk the page
    # size down until the fetch matches numberMatched.
    rows = []
    for page_size in (100, 50, 25, 10):
        rows, offset = [], 0
        while True:
            _, page = get(offset, page_size)
            if not page:
                break
            rows.extend(page)
            offset += page_size
            if expected and len(rows) >= expected:
                break
            if offset > 200000:
                break
        if not expected or len(rows) >= expected:
            break
        if verbose:
            print(f"  FEDS {year}: limit={page_size} reached {len(rows):,}/{expected:,},"
                  f" retrying smaller", flush=True)

    if verbose:
        ok = "OK" if expected and len(rows) == expected else "INCOMPLETE"
        print(f"  FEDS {year}: fetched {len(rows):,} / {expected:,} expected  [{ok}]")
    json.dump(rows, open(cache_path, "w"))
    return rows


def feds_fires(rows: list[dict]) -> dict:
    """Collapse FEDS snapshots into per-fire records at peak extent."""
    from shapely import wkt as shapely_wkt
    from pyproj import Transformer
    fwd = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    from shapely.ops import transform as shp_transform

    def flat(r):
        """Accept either the flat list form or the GeoJSON feature form."""
        if "properties" in r and isinstance(r["properties"], dict):
            return {**r["properties"], "geometry": r.get("geometry")}
        return r

    by = defaultdict(list)
    for r in rows:
        r = flat(r)
        by[r.get("fireid")].append(r)

    out = {}
    for fid, snaps in by.items():
        peak = max(snaps, key=lambda s: s.get("farea") or 0.0)
        g = peak.get("geometry")
        if not g:
            continue
        try:
            if isinstance(g, dict):                       # GeoJSON geometry
                from shapely.geometry import shape
                geom = shape(g)
            else:                                          # EWKT string
                if g.startswith("SRID="):
                    g = g.split(";", 1)[1]
                geom = shapely_wkt.loads(g)
        except Exception:
            continue
        geom = shp_transform(lambda x, y: fwd.transform(x, y), geom)
        ts = sorted(s["t"] for s in snaps)
        out[fid] = dict(
            fid=fid, geom=geom, area_km2=peak.get("farea") or 0.0,
            perim_km=peak.get("fperim") or 0.0,
            n_pixels=peak.get("n_pixels") or 0,
            start=ts[0], end=ts[-1], n_snaps=len(snaps),
        )
    return out


def run_tracker(year: int, params: dict | None = None) -> dict:
    """Run the tracker over one season's cached detections."""
    sys.path.insert(0, "src")
    import fire_tracker as FT
    if params:
        for k, v in params.items():
            setattr(FT, k, v)

    lat, lon, t = FT.load_region_detections("WA")
    yrs = np.array([datetime.fromtimestamp(x, timezone.utc).year for x in t])
    m = yrs == year
    if not m.any():
        return {}
    fires = FT.track(lat[m], lon[m], t[m], verbose=False)

    from shapely import wkt as shapely_wkt
    out = {}
    for fid, f in fires.items():
        if not f.history:
            continue
        peak = max(f.history, key=lambda h: h["area_km2"])
        try:
            geom = shapely_wkt.loads(peak["wkt"])
        except Exception:
            continue
        out[fid] = dict(fid=fid, geom=geom, area_km2=peak["area_km2"],
                        perim_km=peak["perim_km"], n_pixels=peak["n_pixels"],
                        start=f.history[0]["t"], end=f.history[-1]["t"],
                        n_snaps=len(f.history))
    return out


def match(mine: dict, feds: dict, min_iou: float = 0.05):
    """Greedy IoU matching between the two fire sets."""
    pairs = []
    for mk, m in mine.items():
        for fk, f in feds.items():
            if not m["geom"].intersects(f["geom"]):
                continue
            inter = m["geom"].intersection(f["geom"]).area
            union = m["geom"].union(f["geom"]).area
            if union <= 0:
                continue
            iou = inter / union
            if iou >= min_iou:
                pairs.append((iou, mk, fk))
    pairs.sort(reverse=True)
    used_m, used_f, matched = set(), set(), []
    for iou, mk, fk in pairs:
        if mk in used_m or fk in used_f:
            continue
        used_m.add(mk); used_f.add(fk)
        matched.append((mk, fk, iou))
    return matched, used_m, used_f


def report(year: int, mine: dict, feds: dict) -> dict:
    matched, used_m, used_f = match(mine, feds)
    big_feds = {k: v for k, v in feds.items() if v["area_km2"] >= 1.0}
    recall_big = sum(1 for k in big_feds if k in used_f) / max(len(big_feds), 1)

    ious = np.array([m[2] for m in matched]) if matched else np.array([0.0])
    ar = np.array([mine[mk]["area_km2"] / max(feds[fk]["area_km2"], 1e-9)
                   for mk, fk, _ in matched]) if matched else np.array([np.nan])

    print(f"\n=== {year} ===")
    print(f"  FEDS fires            {len(feds):5d}   (>=1 km2: {len(big_feds)})")
    print(f"  tracker fires         {len(mine):5d}")
    print(f"  matched               {len(matched):5d}")
    print(f"  recall on >=1 km2     {100*recall_big:5.1f}%")
    print(f"  tracker unmatched     {len(mine)-len(used_m):5d}  "
          f"({100*(len(mine)-len(used_m))/max(len(mine),1):.0f}%)")
    if matched:
        print(f"  median IoU            {np.median(ious):5.3f}   "
              f"IQR [{np.percentile(ious,25):.3f}, {np.percentile(ious,75):.3f}]")
        print(f"  area ratio (mine/FEDS) median {np.nanmedian(ar):5.2f}x   "
              f"IQR [{np.nanpercentile(ar,25):.2f}, {np.nanpercentile(ar,75):.2f}]")
        tot_m = sum(mine[mk]['area_km2'] for mk, _, _ in matched)
        tot_f = sum(feds[fk]['area_km2'] for _, fk, _ in matched)
        print(f"  total matched area    {tot_m:8.0f} vs {tot_f:8.0f} km2  ({tot_m/max(tot_f,1e-9):.2f}x)")
    return dict(year=year, n_feds=len(feds), n_mine=len(mine), n_matched=len(matched),
                recall_big=recall_big, median_iou=float(np.median(ious)),
                area_ratio=float(np.nanmedian(ar)))


def sweep(years: list[int]):
    """Grid search the tracker's free parameters against FEDS agreement."""
    # First sweep put the optimum at the lower boundary for both TRACK_DIST_M
    # and ALPHA_M, which means the box was mis-specified rather than solved.
    # Extended downward; CLUSTER_EPS_M held at 1000 since 750-1500 scored
    # within 0.003 of each other. Floor of 500 m on alpha: VIIRS pixels are
    # 375 m, so a smaller radius starts rejecting legitimate triangles.
    grid = [
        dict(CLUSTER_EPS_M=1000, TRACK_DIST_M=d, ALPHA_M=a)
        for d in (1000, 1500, 2000, 3000)
        for a in (500, 750, 1000, 1500, 2000)
    ]
    print(f"sweeping {len(grid)} parameter sets over {years}\n")
    results = []
    feds_cache = {y: feds_fires(fetch_feds(y)) for y in years}
    for i, p in enumerate(grid, 1):
        scores = []
        for y in years:
            mine = run_tracker(y, p)
            if not mine:
                continue
            matched, used_m, used_f = match(mine, feds_cache[y])
            big = {k: v for k, v in feds_cache[y].items() if v["area_km2"] >= 1.0}
            rec = sum(1 for k in big if k in used_f) / max(len(big), 1)
            iou = np.median([m[2] for m in matched]) if matched else 0.0
            # penalise systematic area bias in either direction
            if matched:
                ar = np.median([mine[mk]["area_km2"] / max(feds[fk]["area_km2"], 1e-9)
                                for mk, fk, _ in matched]) if (feds := feds_cache[y]) else 1.0
            else:
                ar = 1.0
            area_pen = 1.0 / max(ar, 1.0 / max(ar, 1e-9))
            scores.append(rec * iou * area_pen)
        s = float(np.mean(scores)) if scores else 0.0
        results.append((s, p))
        print(f"  [{i:2d}/{len(grid)}] eps={p['CLUSTER_EPS_M']:5d} "
              f"track={p['TRACK_DIST_M']:5d} alpha={p['ALPHA_M']:5d}  score={s:.4f}", flush=True)
    results.sort(key=lambda r: -r[0])
    print("\nbest parameter sets:")
    for s, p in results[:5]:
        print(f"  score {s:.4f}  {p}")
    json.dump([{"score": s, **p} for s, p in results],
              open("out/feds_param_sweep2.json", "w"), indent=2)
    return results


def main(*args):
    if args and args[0] == "--sweep":
        years = [int(y) for y in args[1:]] or [2020, 2021]
        sweep(years)
        return
    years = [int(y) for y in args] or [2018, 2019, 2020, 2021]
    summary = []
    for y in years:
        feds = feds_fires(fetch_feds(y))
        if not feds:
            print(f"\n=== {y} ===\n  no FEDS records"); continue
        mine = run_tracker(y)
        if not mine:
            print(f"\n=== {y} ===\n  no cached detections yet"); continue
        summary.append(report(y, mine, feds))
    if summary:
        print("\n--- overall ---")
        print(f"  mean recall on >=1 km2 fires : {100*np.mean([s['recall_big'] for s in summary]):.1f}%")
        print(f"  mean median IoU              : {np.mean([s['median_iou'] for s in summary]):.3f}")
        print(f"  mean area ratio              : {np.nanmean([s['area_ratio'] for s in summary]):.2f}x")
        json.dump(summary, open("out/feds_validation.json", "w"), indent=2)


if __name__ == "__main__":
    main(*sys.argv[1:])
