"""Identify persistent thermal anomalies in the VIIRS season cache.

VNP14IMG carries no persistent-source flag -- FIRMS applies its `type` field
(volcano / static land source / offshore) downstream. So classify from the
temporal signature instead.

An industrial source (refinery flare, steel mill, kiln) reappears at the same
location in short bursts spread across the whole season. A wildfire burns in a
contiguous run of days, over an extended area, and then stops. Three criteria
separate them:

  episodes  -- runs of active days separated by >3 day gaps
  span      -- first to last detection
  months    -- distinct calendar months with activity

A long-lived fire can fake `episodes` when cloud or overpass gaps break up
detection, so `months` is the discriminator that matters: even a six-week fire
rarely spans three calendar months, while a refinery spans all four.
"""
from __future__ import annotations

import glob
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

BIN_DEG = 0.01           # ~1.1 km, tolerant of VIIRS geolocation jitter
MIN_EPISODES = 4
MIN_SPAN_DAYS = 45
MIN_MONTHS = 3
GAP_DAYS = 3


def load_season() -> tuple[np.ndarray, ...]:
    lat, lon, t, conf = [], [], [], []
    for f in sorted(glob.glob("data/viirs_cache/*.npz")):
        d = np.load(f)
        if len(d["lat"]):
            lat.append(d["lat"]); lon.append(d["lon"])
            t.append(d["t"]); conf.append(d["conf"])
    return (np.concatenate(lat), np.concatenate(lon),
            np.concatenate(t), np.concatenate(conf))


def find_persistent(lat, lon, t, verbose: bool = True) -> set:
    """Flag persistent sources, keyed by (cell_y, cell_x, year).

    Scoped per year deliberately. The criteria are within-season ones -- a span
    of 45 days, 3 distinct calendar months -- and pooling years breaks all
    three: calendar month ignores year, so a cell burning in July 2018, August
    2019 and September 2020 registers three "months" and is wrongly flagged;
    span and episode counts inflate the same way across year boundaries.
    A genuine industrial source shows the signature within each year anyway.
    """
    day = (t // 86400).astype(int)
    dts = [datetime.fromtimestamp(x, timezone.utc) for x in t]
    month = np.array([d.month for d in dts])
    year = np.array([d.year for d in dts])
    ky = np.round(lat / BIN_DEG).astype(int)
    kx = np.round(lon / BIN_DEG).astype(int)

    days_by, months_by = defaultdict(set), defaultdict(set)
    for a, b, yr, d, m in zip(ky, kx, year, day, month):
        days_by[(a, b, int(yr))].add(d)
        months_by[(a, b, int(yr))].add(m)

    persistent = {}
    for k, ds in days_by.items():
        s = sorted(ds)
        span = s[-1] - s[0]
        ep = 1 + sum(1 for a, b in zip(s, s[1:]) if b - a > GAP_DAYS)
        nm = len(months_by[k])
        if ep >= MIN_EPISODES and span >= MIN_SPAN_DAYS and nm >= MIN_MONTHS:
            persistent[k] = dict(days=len(s), span=span, episodes=ep, months=nm)

    if verbose:
        print(f"flagged {len(persistent)} persistent cells "
              f"(episodes>={MIN_EPISODES}, span>={MIN_SPAN_DAYS}d, months>={MIN_MONTHS})")
        print()
        print("  latitude longitude  days span  ep  mo   likely source")
        known = {
            (48.89, -122.73): "Cherry Point refineries, Ferndale WA",
            (48.47, -122.56): "Anacortes refineries WA",
            (47.57, -122.34): "Nucor Steel, Seattle industrial WA",
            (45.23, -123.17): "wood products mill, Willamina OR",
            (45.65, -120.22): "Boardman industrial, Columbia R. OR",
            (47.47, -122.05): "Kent/Auburn industrial WA",
        }
        for k, v in sorted(persistent.items(), key=lambda kv: -kv[1]["episodes"])[:14]:
            la, lo = k[0] * BIN_DEG, k[1] * BIN_DEG
            label = ""
            for (kla, klo), nm in known.items():
                if abs(la - kla) < 0.03 and abs(lo - klo) < 0.03:
                    label = nm; break
            print(f"  {la:8.2f} {lo:9.2f}  {v['days']:4d} {v['span']:4d} {v['episodes']:3d} "
                  f"{v['months']:3d}   {label}")
    return set(persistent.keys())


def mask_for(lat, lon, t, persistent: set) -> np.ndarray:
    """True where a detection sits in a cell flagged persistent *in its year*."""
    ky = np.round(lat / BIN_DEG).astype(int)
    kx = np.round(lon / BIN_DEG).astype(int)
    yr = np.array([datetime.fromtimestamp(x, timezone.utc).year for x in t])
    return np.array([(a, b, int(y)) in persistent for a, b, y in zip(ky, kx, yr)])


def main() -> None:
    lat, lon, t, conf = load_season()
    print(f"season detections: {len(lat):,}\n")
    persistent = find_persistent(lat, lon, t)
    bad = mask_for(lat, lon, t, persistent)
    print()
    print(f"detections removed : {bad.sum():,} / {len(lat):,} ({100*bad.mean():.2f}%)")
    print(f"detections retained: {(~bad).sum():,}")

    np.savez_compressed(
        "data/persistent_cells.npz",
        cells=np.array(sorted(persistent)), bin_deg=BIN_DEG)
    print("\nwrote data/persistent_cells.npz")


if __name__ == "__main__":
    main()
