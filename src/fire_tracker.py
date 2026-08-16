"""Object-based fire tracking from VIIRS active-fire detections.

Follows the approach of Chen et al. (2022, Scientific Data), which underlies
NASA's FEDS product: cluster detections spatially at each time step, associate
clusters with existing fire objects across time, and describe each object by the
alpha shape of its accumulated pixels.

Parameters are calibrated against FEDS on 2020-2021 by grid search; 2018 and
2019 are therefore held out and serve as the honest check. See
`validate_against_feds.py`.

Everything runs in EPSG:5070 metres so distance thresholds are metric.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np

# --- parameters, calibrated against FEDS on 2020-2021 (see feds_param_sweep2.json) ---
# Grid search over track x alpha, scored on recall x IoU x area-bias penalty.
# Optimum is interior to the search box in both dimensions, and the surface
# falls off in every direction from it. The first sweep put the optimum on the
# lower wall of a narrower grid, which meant the box was mis-specified rather
# than solved; extending it downward moved the score 0.7226 -> 0.8571.
STEP_H = 12           # tracking time step
CLUSTER_EPS_M = 1000  # spatial clustering within a step; 750-1500 all scored within 0.003
TRACK_DIST_M = 1500   # association distance to an existing fire (was 5000)
MAX_GAP_H = 120       # a fire is closed after this long with no detections
ALPHA_M = 1000        # alpha-shape radius (was 3000); larger over-inflates area
MIN_PIXELS = 3        # ignore objects smaller than this at first detection


@dataclass
class Fire:
    fid: int
    x: list = field(default_factory=list)
    y: list = field(default_factory=list)
    t: list = field(default_factory=list)
    first_t: float = 0.0
    last_t: float = 0.0
    history: list = field(default_factory=list)

    def add(self, xs, ys, ts):
        self.x.extend(xs); self.y.extend(ys); self.t.extend(ts)
        self.last_t = max(self.last_t, float(np.max(ts)))


def alpha_shape(points: np.ndarray, alpha_m: float):
    """Concave hull via Delaunay filtering. Falls back to convex hull / buffer."""
    from shapely.geometry import MultiPoint
    from shapely.ops import unary_union

    if len(points) < 4:
        return MultiPoint(points).convex_hull.buffer(187.5)

    from scipy.spatial import Delaunay
    try:
        tri = Delaunay(points)
    except Exception:
        return MultiPoint(points).convex_hull.buffer(187.5)

    from shapely.geometry import Polygon
    keep = []
    for simplex in tri.simplices:
        pa, pb, pc = points[simplex]
        a = np.linalg.norm(pa - pb); b = np.linalg.norm(pb - pc); c = np.linalg.norm(pc - pa)
        s = (a + b + c) / 2.0
        area_sq = s * (s - a) * (s - b) * (s - c)
        if area_sq <= 0:
            continue
        circum_r = a * b * c / (4.0 * np.sqrt(area_sq))
        if circum_r < alpha_m:
            keep.append(Polygon([pa, pb, pc]))
    if not keep:
        return MultiPoint(points).convex_hull.buffer(187.5)
    return unary_union(keep).buffer(187.5)


def load_region_detections(region: str = "WA"):
    """Load cached detections, drop low confidence and persistent anomalies."""
    sys.path.insert(0, "src")
    from anomaly_filter import find_persistent, mask_for

    cache = "data/viirs_cache" if region == "WA" else f"data/viirs_cache_{region}"
    lat, lon, conf, t = [], [], [], []
    for f in sorted(glob.glob(f"{cache}/*.npz")):
        d = np.load(f)
        if len(d["lat"]):
            lat.append(d["lat"]); lon.append(d["lon"])
            conf.append(d["conf"]); t.append(d["t"])
    lat, lon = np.concatenate(lat), np.concatenate(lon)
    conf, t = np.concatenate(conf), np.concatenate(t)

    keep = conf != 0 if conf.max() <= 2 else conf >= 7
    lat, lon, t = lat[keep], lon[keep], t[keep]
    bad = mask_for(lat, lon, t, find_persistent(lat, lon, t, verbose=False))
    return lat[~bad], lon[~bad], t[~bad]


def track(lat, lon, t, verbose=True):
    from pyproj import Transformer
    from sklearn.cluster import DBSCAN

    fwd = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    X, Y = fwd.transform(lon, lat)

    order = np.argsort(t)
    X, Y, T = X[order], Y[order], t[order]

    t0 = np.floor(T.min() / (STEP_H * 3600)) * STEP_H * 3600
    t1 = T.max() + 1
    fires: dict[int, Fire] = {}
    active: set[int] = set()
    next_id = 1
    step = STEP_H * 3600

    n_steps = int((t1 - t0) // step) + 1
    for i in range(n_steps):
        ts, te = t0 + i * step, t0 + (i + 1) * step
        m = (T >= ts) & (T < te)
        if not m.any():
            continue
        px, py, pt = X[m], Y[m], T[m]

        labels = DBSCAN(eps=CLUSTER_EPS_M, min_samples=1).fit(
            np.column_stack([px, py])).labels_

        # close fires that have gone quiet
        for fid in list(active):
            if ts - fires[fid].last_t > MAX_GAP_H * 3600:
                active.discard(fid)

        for lab in np.unique(labels):
            sel = labels == lab
            cx, cy, ct = px[sel], py[sel], pt[sel]

            # which active fires is this cluster close to?
            hits = []
            for fid in active:
                f = fires[fid]
                fx = np.asarray(f.x); fy = np.asarray(f.y)
                # cheap bbox reject before the full distance check
                if (cx.min() - fx.max() > TRACK_DIST_M or fx.min() - cx.max() > TRACK_DIST_M
                        or cy.min() - fy.max() > TRACK_DIST_M or fy.min() - cy.max() > TRACK_DIST_M):
                    continue
                d = np.hypot(fx[None, :] - cx[:, None], fy[None, :] - cy[:, None]).min()
                if d <= TRACK_DIST_M:
                    hits.append(fid)

            if not hits:
                if sel.sum() < MIN_PIXELS:
                    continue
                fid = next_id; next_id += 1
                fires[fid] = Fire(fid=fid, first_t=float(ct.min()))
                fires[fid].add(cx, cy, ct)
                active.add(fid)
            else:
                # merge any fires this cluster bridges
                hits.sort()
                keep_fid = hits[0]
                for other in hits[1:]:
                    o = fires.pop(other)
                    fires[keep_fid].add(o.x, o.y, o.t)
                    fires[keep_fid].first_t = min(fires[keep_fid].first_t, o.first_t)
                    active.discard(other)
                fires[keep_fid].add(cx, cy, ct)

        # snapshot every fire that grew this step
        for fid in active:
            f = fires[fid]
            if f.last_t < ts:
                continue
            pts = np.column_stack([f.x, f.y])
            geom = alpha_shape(pts, ALPHA_M)
            n_new = int(((np.asarray(f.t) >= ts) & (np.asarray(f.t) < te)).sum())
            f.history.append(dict(
                fireid=fid,
                t=datetime.fromtimestamp(te, timezone.utc).isoformat(),
                n_pixels=len(f.x), n_newpixels=n_new,
                area_km2=geom.area / 1e6,
                perim_km=geom.length / 1e3,
                duration_h=(f.last_t - f.first_t) / 3600.0,
                cx=float(np.mean(f.x)), cy=float(np.mean(f.y)),
                wkt=geom.wkt,
            ))

        if verbose and i % 40 == 0:
            print(f"  step {i:4d}/{n_steps}  {datetime.fromtimestamp(ts, timezone.utc):%Y-%m-%d %H}z"
                  f"  active={len(active):3d}  total={len(fires):4d}", flush=True)

    return fires


def main(region="WA", out="out/wa_fire_tracks.jsonl"):
    lat, lon, t = load_region_detections(region)
    print(f"{region}: {len(lat):,} detections after filtering")
    print(f"  {datetime.fromtimestamp(t.min(), timezone.utc):%Y-%m-%d} .. "
          f"{datetime.fromtimestamp(t.max(), timezone.utc):%Y-%m-%d}\n")

    fires = track(lat, lon, t)

    rows = [h for f in fires.values() for h in f.history]
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    sizes = sorted((max(h["area_km2"] for h in f.history) for f in fires.values()), reverse=True)
    print(f"\nfires tracked : {len(fires)}")
    print(f"snapshots     : {len(rows)}")
    print(f"largest (km2) : {[round(s,1) for s in sizes[:8]]}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
