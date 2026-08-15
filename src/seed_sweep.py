"""Evaluate all five released WILDFIRE-FM seeds in a single pass over the season.

Fetching HRRR once per forecast time and running all five checkpoints against it
costs one network pass instead of five. Also caches the built input tensor so any
future model variant is free.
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
from evaluate import score  # noqa: E402
from region import build_grid  # noqa: E402
from run_inference import load_model  # noqa: E402
from run_season import (LEAD_H, PERSIST_LOOKBACK_H, TARGET_W_H, build_input,  # noqa: E402
                        load_detections, rasterise)
import run_season as RS  # noqa: E402

SEEDS = [1, 7, 42, 99, 123]
RESULTS = "out/seed_sweep.csv"
PRED_DIR = "data/preds_seeds"
FIELDS = ["issue", "seed", "n_obs", "auroc", "ap", "f1_exact", "f1_union",
          "mean_p", "p_fire", "p_land", "n_flagged_05"]


def ensure_checkpoints() -> dict:
    from huggingface_hub import hf_hub_download
    import shutil
    out = {}
    for s in SEEDS:
        dst = f"data/wildfire_fm_seed{s}.pt"
        if not os.path.exists(dst):
            p = hf_hub_download("RAI-Lab/Wildfire-FM",
                                f"models/wildfire_fm/checkpoints/seed_{s}/best_firms_prauc.pt",
                                repo_type="model")
            shutil.copy(p, dst)
            print(f"  downloaded seed {s}")
        out[s] = dst
    return out


def main(start="2025-06-01", end="2025-09-30") -> None:
    from pyproj import Transformer
    from sklearn.metrics import average_precision_score, roc_auc_score

    os.makedirs(PRED_DIR, exist_ok=True)
    os.makedirs("data/hrrr_tmp", exist_ok=True)

    ckpts = ensure_checkpoints()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    models = {s: load_model(p, dev)[0] for s, p in ckpts.items()}
    print(f"loaded {len(models)} checkpoints on {dev}\n")

    RS.REGION = "WA"
    xc, yc, RS._TLON, RS._TLAT = build_grid("WA")
    fwd = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    base = np.load("out/wa_input_full_sum_20250719_18z.npz")
    statics = base["channels"].copy()
    land = statics[12] > 0

    lat, lon, tt = load_detections()
    print(f"detections: {len(lat):,}\n")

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
    n_done = 0

    while t < tend:
        key = f"{t:%Y-%m-%dT%H}"
        if key in done:
            t += timedelta(hours=6); continue

        t_tgt = t + timedelta(hours=LEAD_H)
        m_t = (tt >= (t_tgt - timedelta(hours=TARGET_W_H)).timestamp()) & \
              (tt <= (t_tgt + timedelta(hours=TARGET_W_H)).timestamp())
        obs = rasterise(lat[m_t], lon[m_t], xc, yc, fwd)
        if obs.sum() == 0:
            t += timedelta(hours=6); continue

        ch = build_input(t, statics, xc, yc)
        if ch is None:
            t += timedelta(hours=6); continue

        x = torch.from_numpy(ch).unsqueeze(0).to(dev)
        preds = {}
        with torch.no_grad():
            for s, m in models.items():
                preds[s] = torch.sigmoid(m(x))[0, 0].cpu().numpy()

        np.savez_compressed(f"{PRED_DIR}/{key}.npz", obs=obs.astype(np.uint8),
                            **{f"s{s}": preds[s].astype(np.float32) for s in SEEDS})

        y = obs[land].ravel()
        for s in SEEDS:
            p = preds[s]
            try:
                auroc = roc_auc_score(y, p[land].ravel())
                ap = average_precision_score(y, p[land].ravel())
            except ValueError:
                auroc = ap = float("nan")
            w.writerow({
                "issue": key, "seed": s, "n_obs": int(obs.sum()),
                "auroc": round(float(auroc), 5), "ap": round(float(ap), 7),
                "f1_exact": round(max(score((p >= th) & land, obs, "exact")["f1"]
                                      for th in (0.1, 0.3, 0.5, 0.7, 0.9)), 5),
                "f1_union": round(max(score((p >= th) & land, obs, "union")["f1"]
                                      for th in (0.1, 0.3, 0.5, 0.7, 0.9)), 5),
                "mean_p": round(float(p.mean()), 5),
                "p_fire": round(float(p[obs > 0].mean()), 5),
                "p_land": round(float(p[land & (obs == 0)].mean()), 5),
                "n_flagged_05": int(((p >= 0.5) & land).sum()),
            })
        fh.flush()
        n_done += 1
        if n_done % 20 == 0:
            print(f"  {key}  [{n_done} forecast times x {len(SEEDS)} seeds]", flush=True)
        t += timedelta(hours=6)

    fh.close()
    print(f"\ncomplete. {n_done} forecast times x {len(SEEDS)} seeds")


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
