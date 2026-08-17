"""Turn fire tracks into next-step spread training tiles.

Formulation, and the key departure from WILDFIRE-FM: the previous fire mask is
an INPUT channel. WILDFIRE-FM predicts occupancy from weather and static
context with no prior fire state, which is why a trivial persistence baseline
beats it 298x. A model that cannot see where fire currently is cannot predict
where it goes next.

  input  : weather at t, static context, and the fire mask over (t-12h, t]
  target : the fire mask over (t, t+12h]

17 channels: 0-9 HRRR, 10 previous fire mask, 11 fuel model, 12 canopy,
13 elevation, 14 slope, 15-16 aspect sin/cos. Values are stored RAW and
unnormalised on purpose -- normalisation statistics must be computed from the
training split alone at train time, or they leak test-set information.

Tiles are cropped around active fires rather than training on the full state
grid, which is >99.9% empty. Fire masks come from rasterised VIIRS detections,
not from the tracker's alpha-shape perimeters -- the perimeters interpolate,
and the model should learn from what was actually observed. The tracks decide
*which* fires and *when*, which is what they are for.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np

sys.path.insert(0, "src")
import fire_tracker as FT
from build_wa_input import HRRR_VARS, fetch_hrrr_messages
from region import build_grid

RES_M = 1000.0
TILE = 64                 # 64 km across at 1 km; largest tracked fire is ~26 km
STEP_H = 12
OUT_DIR = "data/spread_tiles"
MIN_TARGET_PIXELS = 2     # skip steps where nothing meaningful burns next

_NN = None


def hrrr_to_grid(issue: datetime, tlon, tlat, workdir="data/hrrr_tmp"):
    """Fetch HRRR at issue time and nearest-neighbour it onto the 1 km grid."""
    import xarray as xr
    from scipy.spatial import cKDTree
    global _NN

    try:
        paths = fetch_hrrr_messages(f"{issue:%Y%m%d}", f"{issue:%H}", workdir)
    except Exception:
        return None

    out = np.zeros((len(HRRR_VARS), *tlon.shape), dtype=np.float32)
    try:
        for ci, _, short in HRRR_VARS:
            ds = xr.open_dataset(paths[short], engine="cfgrib",
                                 backend_kwargs={"indexpath": ""})
            arr = ds[list(ds.data_vars)[0]].values
            if _NN is None:
                slat, slon = ds.latitude.values, ds.longitude.values
                slon = np.where(slon > 180, slon - 360, slon)
                tree = cKDTree(np.column_stack([slon.ravel(), slat.ravel()]))
                _, _NN = tree.query(np.column_stack([tlon.ravel(), tlat.ravel()]), k=1)
            v = arr.ravel()[_NN].reshape(tlon.shape)
            out[ci] = np.where(np.isfinite(v) & (v > -9000), v, 0.0)
            ds.close()
    except Exception:
        return None
    finally:
        for p in paths.values():
            if os.path.exists(p):
                os.remove(p)
    return out


def main(*years):
    from pyproj import Transformer

    years = [int(y) for y in years] or list(range(2018, 2026))
    os.makedirs(OUT_DIR, exist_ok=True)

    xc, yc, tlon, tlat = build_grid("WA", RES_M)
    statics = np.load("out/WA_statics_1km.npz")["channels"]
    terr = np.load("out/WA_terrain_1km.npz")
    fwd = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)

    lat, lon, t = FT.load_region_detections("WA")
    px, py = fwd.transform(lon, lat)
    ix = np.round((px - xc[0]) / RES_M).astype(int)
    iy = np.round((yc[0] - py) / RES_M).astype(int)
    inb = (ix >= 0) & (ix < len(xc)) & (iy >= 0) & (iy < len(yc))
    ix, iy, t = ix[inb], iy[inb], t[inb]
    yrs = np.array([datetime.fromtimestamp(x, timezone.utc).year for x in t])

    def mask_between(t0, t1, sel):
        m = sel & (t > t0) & (t <= t1)
        g = np.zeros((len(yc), len(xc)), np.float32)
        if m.any():
            g[iy[m], ix[m]] = 1.0
        return g

    n_tiles = 0
    for year in years:
        ysel = yrs == year
        if not ysel.any():
            continue
        # fire centroids per timestep, from the tracks
        try:
            rows = [json.loads(l) for l in open(f"out/wa_fire_tracks_{year}.jsonl")]
        except FileNotFoundError:
            print(f"{year}: no track file"); continue
        by_t = defaultdict(list)
        for r in rows:
            by_t[r["t"]].append((r["cx"], r["cy"], r["fireid"]))

        kept = 0
        for tstamp in sorted(by_t):
            tend = datetime.fromisoformat(tstamp)
            if tend.tzinfo is None:
                tend = tend.replace(tzinfo=timezone.utc)
            t_in0 = (tend - timedelta(hours=STEP_H)).timestamp()
            t_in1 = tend.timestamp()
            t_out1 = (tend + timedelta(hours=STEP_H)).timestamp()

            prev = mask_between(t_in0, t_in1, ysel)
            nxt = mask_between(t_in1, t_out1, ysel)
            if nxt.sum() < MIN_TARGET_PIXELS:
                continue

            wx = hrrr_to_grid(tend, tlon, tlat)
            if wx is None:
                continue

            for cx, cy, fid in by_t[tstamp]:
                cix = int(round((cx - xc[0]) / RES_M))
                ciy = int(round((yc[0] - cy) / RES_M))
                x0, y0 = cix - TILE // 2, ciy - TILE // 2
                x0 = max(0, min(x0, len(xc) - TILE))
                y0 = max(0, min(y0, len(yc) - TILE))
                sl = (slice(y0, y0 + TILE), slice(x0, x0 + TILE))

                tgt = nxt[sl]
                if tgt.sum() < MIN_TARGET_PIXELS:
                    continue
                stack = np.concatenate([
                    wx[:, sl[0], sl[1]],                 # 0-9  weather
                    prev[sl][None],                      # 10   PREVIOUS FIRE MASK
                    statics[12][sl][None],               # 11   fuel model
                    statics[13][sl][None],               # 12   canopy cover
                    terr["elevation"][sl][None],         # 13   elevation
                    terr["slope_deg"][sl][None],         # 14   slope
                    terr["aspect_sin"][sl][None],        # 15   aspect sin
                    terr["aspect_cos"][sl][None],        # 16   aspect cos
                ]).astype(np.float32)

                np.savez_compressed(
                    f"{OUT_DIR}/{year}_{tstamp[:13].replace(':','')}_{fid}.npz",
                    x=stack, y=tgt.astype(np.uint8),
                    origin=np.array([x0, y0]), fireid=fid, t=tstamp)
                kept += 1
        n_tiles += kept
        print(f"  {year}: {kept:5d} tiles", flush=True)

    print(f"\ntotal {n_tiles:,} tiles -> {OUT_DIR}")


if __name__ == "__main__":
    main(*sys.argv[1:])
