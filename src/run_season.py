"""Season-wide evaluation of WILDFIRE-FM over Washington.

For each 6-hourly issue time:
  input       = HRRR at issue + cached static channels (population by sum)
  target      = VIIRS occupancy in [issue+lead-w, issue+lead+w]
  persistence = VIIRS occupancy in (issue-lookback, issue]   <- strictly causal

Scored under exact / tolerated / union matching. Results append to a CSV so a
partial run is still usable, and completed issue times are skipped on restart.
"""
from __future__ import annotations

import csv
import glob
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import torch

sys.path.insert(0, "src")
from build_wa_input import HRRR_VARS, fetch_hrrr_messages  # noqa: E402
from region import build_grid  # noqa: E402
from evaluate import score  # noqa: E402
from run_inference import load_model  # noqa: E402

LEAD_H = 12
TARGET_W_H = 3.0
PERSIST_LOOKBACK_H = 12.0   # strictly at or before issue time
REGION = "WA"

def region_paths(region):
    """Cache/results paths. WA keeps its original locations."""
    cache = "data/viirs_cache" if region == "WA" else f"data/viirs_cache_{region}"
    res = "out/season_results.csv" if region == "WA" else f"out/season_results_{region}.csv"
    preds = "data/preds" if region == "WA" else f"data/preds_{region}"
    statics = ("out/wa_input_full_sum_20250719_18z.npz" if region == "WA"
               else f"out/{region}_statics.npz")
    return cache, res, preds, statics

RESULTS = "out/season_results.csv"
FIELDS = ["issue", "n_obs", "n_persist", "mean_p", "p_fire", "p_land", "auroc",
          "ap", "base_rate", "m_f1_exact", "m_f1_tol", "m_f1_union",
          "p_f1_exact", "p_f1_tol", "p_f1_union", "m_best_thr", "n_flagged_05"]


def load_detections() -> tuple[np.ndarray, ...]:
    from anomaly_filter import find_persistent, mask_for

    lat, lon, conf, t = [], [], [], []
    for f in sorted(glob.glob(f"{region_paths(REGION)[0]}/*.npz")):
        d = np.load(f)
        if len(d["lat"]):
            lat.append(d["lat"]); lon.append(d["lon"])
            conf.append(d["conf"]); t.append(d["t"])
    if not lat:
        raise SystemExit("no cached detections")
    lat, lon = np.concatenate(lat), np.concatenate(lon)
    conf, t = np.concatenate(conf), np.concatenate(t)

    keep = conf != 0 if conf.max() <= 2 else conf >= 7
    lat, lon, t = lat[keep], lon[keep], t[keep]

    # drop persistent industrial thermal anomalies (refineries, mills, flares)
    persistent = find_persistent(lat, lon, t, verbose=False)
    bad = mask_for(lat, lon, t, persistent)
    print(f"persistent-anomaly filter: {len(persistent)} cells, "
          f"{bad.sum():,} detections removed ({100*bad.mean():.2f}%)")
    return lat[~bad], lon[~bad], t[~bad]


def rasterise(lat, lon, xc, yc, fwd) -> np.ndarray:
    occ = np.zeros((len(yc), len(xc)), dtype=np.float32)
    if not len(lat):
        return occ
    px, py = fwd.transform(lon, lat)
    ix = np.round((px - xc[0]) / 5000.0).astype(int)
    iy = np.round((yc[0] - py) / 5000.0).astype(int)
    ok = (ix >= 0) & (ix < len(xc)) & (iy >= 0) & (iy < len(yc))
    np.add.at(occ, (iy[ok], ix[ok]), 1.0)
    return (occ > 0).astype(np.float32)


def build_input(issue: datetime, statics: np.ndarray, xc, yc) -> np.ndarray | None:
    import xarray as xr
    from scipy.spatial import cKDTree

    date_s, hour_s = f"{issue:%Y%m%d}", f"{issue:%H}"
    try:
        paths = fetch_hrrr_messages(date_s, hour_s, "data/hrrr_tmp")
    except Exception:
        return None

    ch = statics.copy()
    global _NN
    try:
        for ci, _, short in HRRR_VARS:
            ds = xr.open_dataset(paths[short], engine="cfgrib",
                                 backend_kwargs={"indexpath": ""})
            var = list(ds.data_vars)[0]
            arr = ds[var].values
            if _NN is None:
                slat, slon = ds.latitude.values, ds.longitude.values
                slon = np.where(slon > 180, slon - 360, slon)
                tree = cKDTree(np.column_stack([slon.ravel(), slat.ravel()]))
                _, _NN = tree.query(np.column_stack([_TLON.ravel(), _TLAT.ravel()]), k=1)
            vals = arr.ravel()[_NN].reshape(_TLON.shape)
            ch[ci] = np.where(np.isfinite(vals) & (vals > -9000), vals, 0.0).astype(np.float32)
            ds.close()
    except Exception:
        return None
    finally:
        for p in paths.values():
            if os.path.exists(p):
                os.remove(p)
    return ch


_NN = None
_TLON = _TLAT = None


def main(start="2025-06-01", end="2025-09-30", region="WA") -> None:
    from pyproj import Transformer
    from sklearn.metrics import average_precision_score, roc_auc_score

    global _TLON, _TLAT, REGION, RESULTS
    REGION = region
    cache_dir, RESULTS, preds_dir, statics_path = region_paths(region)
    os.makedirs("data/hrrr_tmp", exist_ok=True)
    os.makedirs(preds_dir, exist_ok=True)
    xc, yc, _TLON, _TLAT = build_grid(region)
    print(f"region {region}: grid {len(yc)} x {len(xc)}")
    fwd = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)

    base = np.load(statics_path)
    statics = base["channels"].copy()
    land = statics[12] > 0

    lat, lon, tt = load_detections()
    print(f"cached detections: {len(lat):,}")

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, _ = load_model("data/wildfire_fm_seed42.pt", dev)

    done = set()
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            done = {r["issue"] for r in csv.DictReader(f)}
    new = not os.path.exists(RESULTS)
    fh = open(RESULTS, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if new:
        w.writeheader()

    t = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
    tend = datetime.fromisoformat(end).replace(tzinfo=timezone.utc) + timedelta(days=1)
    n_done = n_skip = 0

    while t < tend:
        key = f"{t:%Y-%m-%dT%H}"
        if key in done:
            t += timedelta(hours=6); continue

        t_tgt = t + timedelta(hours=LEAD_H)
        m_t = (tt >= (t_tgt - timedelta(hours=TARGET_W_H)).timestamp()) & \
              (tt <= (t_tgt + timedelta(hours=TARGET_W_H)).timestamp())
        obs = rasterise(lat[m_t], lon[m_t], xc, yc, fwd)

        # strictly causal: only observations at or before the issue time
        m_p = (tt > (t - timedelta(hours=PERSIST_LOOKBACK_H)).timestamp()) & \
              (tt <= t.timestamp())
        pers = rasterise(lat[m_p], lon[m_p], xc, yc, fwd)

        if obs.sum() == 0:
            n_skip += 1; t += timedelta(hours=6); continue

        ch = build_input(t, statics, xc, yc)
        if ch is None:
            n_skip += 1; t += timedelta(hours=6); continue

        with torch.no_grad():
            p = torch.sigmoid(model(torch.from_numpy(ch).unsqueeze(0).to(dev)))[0, 0].cpu().numpy()

        # cache prediction + target so re-scoring under a different protocol is
        # free and does not require re-fetching HRRR
        np.savez_compressed(f"{preds_dir}/{key}.npz", prob=p.astype(np.float32),
                            obs=obs.astype(np.uint8), pers=pers.astype(np.uint8))

        y, s = obs[land].ravel(), p[land].ravel()
        try:
            auroc = roc_auc_score(y, s); ap = average_precision_score(y, s)
        except ValueError:
            auroc = ap = float("nan")

        best = max(((score((p >= thr) & land, obs, "exact")["f1"], thr)
                    for thr in (0.1, 0.3, 0.5, 0.7, 0.9)))
        m = {r: max(score((p >= thr) & land, obs, "tolerated" if r == "tol" else r)["f1"]
                    for thr in (0.1, 0.3, 0.5, 0.7, 0.9)) for r in ("exact", "tol", "union")}
        pr = {r: score(pers.astype(bool) & land, obs, "tolerated" if r == "tol" else r)["f1"]
              for r in ("exact", "tol", "union")}

        w.writerow({
            "issue": key, "n_obs": int(obs.sum()), "n_persist": int(pers.sum()),
            "mean_p": round(float(p.mean()), 5),
            "p_fire": round(float(p[obs > 0].mean()), 5),
            "p_land": round(float(p[land & (obs == 0)].mean()), 5),
            "auroc": round(float(auroc), 5), "ap": round(float(ap), 7),
            "base_rate": round(float(y.mean()), 7),
            "m_f1_exact": round(m["exact"], 5), "m_f1_tol": round(m["tol"], 5),
            "m_f1_union": round(m["union"], 5),
            "p_f1_exact": round(pr["exact"], 5), "p_f1_tol": round(pr["tol"], 5),
            "p_f1_union": round(pr["union"], 5),
            "m_best_thr": best[1], "n_flagged_05": int(((p >= 0.5) & land).sum()),
        })
        fh.flush()
        n_done += 1
        if n_done % 10 == 0:
            print(f"  {key}  obs={int(obs.sum()):4d}  model_f1={m['exact']:.4f}  "
                  f"pers_f1={pr['exact']:.4f}  auroc={auroc:.3f}  [{n_done} done]", flush=True)
        t += timedelta(hours=6)

    fh.close()
    print(f"\ncomplete. scored={n_done}  skipped={n_skip}")


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
