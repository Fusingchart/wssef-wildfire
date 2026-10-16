"""Rothermel surface spread for every cell of every spread tile.

The self-audit (self_audit.py) found the model's limit is REACH, not direction:
89% of its predicted new cells are adjacent to the fire, while half the cells
that actually ignite are not, and in 2020 two thirds are not. Rothermel (1972)
gives a spread RATE from fuel, moisture, wind and slope -- how far, not just
which way -- and is what FARSITE, FlamMap and BehavePlus are built on.

Runs in a separate environment (.venv-fire) because pyretechnics pins
numpy 1.26 and the project uses numpy 2:
    uv venv --python 3.11 .venv-fire
    uv pip install --python .venv-fire/bin/python pyretechnics==2026.8.10
    .venv-fire/bin/python src/build_rothermel.py
pyretechnics (SIG, EPL-2.0) supplies the Scott & Burgan (2005) FBFM40 fuel
table and the Rothermel / Albini / Andrews equations. It is used as a library;
none of its code is copied here.

Inputs per cell, and the assumptions each needs (stated, not hidden):
  fuel        FBFM40 code, channel 11.
  dead fuel   1 h moisture = equilibrium moisture content (Simard 1968, the
  moisture    NFDRS form) from HRRR 2 m temperature and dew point at issue time;
              10 h = 1 h + 1%, 100 h = 1 h + 2%. No lag -- EMC is the
              steady-state value, so this overstates drying at 12 UTC (dawn).
  live fuel   herbaceous 60%, woody 90%: fixed mid-season values. The HRRR
  moisture    fields carry no live moisture.
  wind        20 ft wind = HRRR 10 m wind / 1.15 (standard log-profile
              conversion), reduced to midflame by the Andrews (2012) wind
              adjustment factor, sheltered by canopy cover (channel 12) under
              an ASSUMED 15 m canopy height -- LANDFIRE canopy height is not in
              the tiles.
  slope       tan(slope degrees), upslope direction from aspect sin/cos.

Output sidecar data/spread_ros/<tile>.npz:
  ros   max (head) spread rate, m/min
  dx    head direction, east component
  dy    head direction, north component
  ecc   ellipse eccentricity (Behave length-to-width model)
"""
from __future__ import annotations

import glob
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

TILE_DIR = "data/spread_tiles"
ROS_DIR = "data/spread_ros"
CANOPY_HEIGHT_FT = 15.0 / 0.3048
LIVE_HERB, LIVE_WOODY = 0.60, 0.90
MS_TO_M_MIN = 60.0


def emc_percent(t_k, td_k):
    """Simard (1968) equilibrium moisture content, % -- the NFDRS equations."""
    t_c, td_c = t_k - 273.15, td_k - 273.15
    rh = 100.0 * np.exp(17.625 * td_c / (243.04 + td_c)) / np.exp(17.625 * t_c / (243.04 + t_c))
    rh = np.clip(rh, 0.0, 100.0)
    t_f = t_c * 9.0 / 5.0 + 32.0
    return np.where(rh < 10, 0.03229 + 0.281073 * rh - 0.000578 * rh * t_f,
           np.where(rh < 50, 2.22749 + 0.160107 * rh - 0.01478 * t_f,
                    21.0606 + 0.005565 * rh ** 2 - 0.00035 * rh * t_f - 0.483199 * rh))


def tile_ros(path):
    import pyretechnics.fuel_models as fm
    import pyretechnics.surface_fire as sf

    out_path = os.path.join(ROS_DIR, os.path.basename(path))
    if os.path.exists(out_path):
        return None
    x = np.load(path)["x"].astype(np.float64)
    fuel = np.rint(x[11]).astype(int)
    cc = np.clip(x[12] / 100.0, 0.0, 1.0)
    m1 = np.clip(emc_percent(x[0], x[1]), 1.0, 40.0) / 100.0
    u, v = x[2], x[3]
    w20 = np.hypot(u, v) / 1.15 * MS_TO_M_MIN                         # m/min
    upwind = (np.degrees(np.arctan2(u, v)) + 180.0) % 360.0            # from-direction
    slope = np.tan(np.radians(x[14]))
    aspect = np.degrees(np.arctan2(x[15], x[16])) % 360.0

    H, W = fuel.shape
    ros = np.zeros((H, W), np.float32)
    dx = np.zeros((H, W), np.float32)
    dy = np.zeros((H, W), np.float32)
    ecc = np.zeros((H, W), np.float32)
    base = {}
    for i in range(H):
        for j in range(W):
            n = int(fuel[i, j])
            if not fm.fuel_model_exists(n):
                continue
            model = fm.get_fuel_model(n)
            if not model["burnable"]:
                continue
            key = (n, round(float(m1[i, j]), 3))
            if key not in base:
                mf = m1[i, j]
                moist = fm.moisturize(model, [mf, mf + 0.01, mf + 0.02, 0.0, LIVE_HERB, LIVE_WOODY])
                base[key] = (sf.calc_surface_fire_behavior_no_wind_no_slope(moist), model["delta"])
            fmin, depth = base[key]
            mid = sf.calc_midflame_wind_speed(float(w20[i, j]), depth, CANOPY_HEIGHT_FT,
                                              float(cc[i, j]))
            r = sf.calc_surface_fire_behavior_max(fmin, mid, float(upwind[i, j]),
                                                  float(slope[i, j]), float(aspect[i, j]))
            ros[i, j] = r["max_spread_rate"]
            d = r["max_spread_direction"]
            dx[i, j], dy[i, j] = d[0], d[1]
            ecc[i, j] = r["eccentricity"]
    np.savez_compressed(out_path, ros=ros, dx=dx, dy=dy, ecc=ecc)
    return float(ros[x[10] > 0.5].mean()) if (x[10] > 0.5).any() else 0.0


def main():
    os.makedirs(ROS_DIR, exist_ok=True)
    tiles = sorted(glob.glob(f"{TILE_DIR}/*.npz"))
    with Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        done = 0
        for r in pool.imap_unordered(tile_ros, tiles, chunksize=8):
            done += 1
            if done % 250 == 0:
                print(f"  {done}/{len(tiles)}", flush=True)
    print(f"{len(tiles)} tiles -> {ROS_DIR}")


if __name__ == "__main__":
    main()
