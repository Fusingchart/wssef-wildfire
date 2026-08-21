"""Evaluate WILDFIRE-FM on Washington under the paper's three matching rules.

Exact    : same-cell agreement.
Tolerated: a prediction counts if it falls within `radius` cells of an
           observation, and an observation counts as caught if a prediction
           falls within `radius` cells of it.
Union    : accepted under either rule.

Also scores persistence -- the fire mask at issue time carried forward -- which
is the baseline this literature routinely under-reports.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation


def disk(r: int) -> np.ndarray:
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r


def score(pred: np.ndarray, obs: np.ndarray, rule: str, radius: int = 2) -> dict:
    pred, obs = pred.astype(bool), obs.astype(bool)
    if rule == "exact":
        tp = int((pred & obs).sum())
        fp = int((pred & ~obs).sum())
        fn = int((~pred & obs).sum())
    else:
        # Standard neighbourhood ("fuzzy") verification: precision is counted on
        # the prediction side, recall on the observation side. An earlier version
        # set tp = min/max of the two directional counts and then divided by
        # denominators taken from the other side, which is not internally
        # consistent -- under the old union rule tp+fn could exceed the number of
        # observed cells, so recall was measured against the wrong basis.
        r = radius if rule == "tolerated" else radius * 2
        obs_d = binary_dilation(obs, disk(r))
        pred_d = binary_dilation(pred, disk(r))
        tp_p = int((pred & obs_d).sum())      # predictions that land near an obs
        fp = int((pred & ~obs_d).sum())
        tp_o = int((obs & pred_d).sum())      # observations caught by a prediction
        fn = int((obs & ~pred_d).sum())
        tp = tp_p                              # reported tp is the prediction-side count
        prec = tp_p / (tp_p + fp) if tp_p + fp else 0.0
        rec = tp_o / (tp_o + fn) if tp_o + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return dict(tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=f1)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=f1)


def main() -> None:
    pred_p = np.load("out/wa_pred_statics_20250719_18z.npz")["prob"]
    t = np.load("out/wa_target_20250720_06z.npz")
    obs = t["occupancy"]
    land = np.load("out/wa_input_statics_20250719_18z.npz")["channels"][12] > 0

    n_obs = int(obs.sum())
    print(f"grid {obs.shape}   observed fire cells: {n_obs}   "
          f"base rate: {obs.mean():.5%}\n")

    # --- where did the model rank the true fire cells? -----------------
    fire_p = pred_p[obs > 0]
    pct = [100 * (pred_p[land] < v).mean() for v in fire_p]
    print("--- model probability at the cells that actually burned ---")
    print(f"  p at true fire cells : {np.sort(fire_p)}")
    print(f"  mean percentile      : {np.mean(pct):.1f}  (50 = coin flip)")
    print(f"  best cell percentile : {np.max(pct):.1f}")
    print(f"  mean p, fire cells   : {fire_p.mean():.4f}")
    print(f"  mean p, non-fire land: {pred_p[land & (obs == 0)].mean():.4f}")

    # --- threshold-free ------------------------------------------------
    from sklearn.metrics import average_precision_score, roc_auc_score
    y, s = obs[land].ravel(), pred_p[land].ravel()
    ap = average_precision_score(y, s)
    auroc = roc_auc_score(y, s)
    print(f"\n  PR-AUC (AP)          : {ap:.5f}   (random = {y.mean():.5f})")
    print(f"  AUROC                : {auroc:.4f}")
    print(f"  AP lift over random  : {ap / y.mean():.2f}x")

    # --- persistence baseline ------------------------------------------
    try:
        pers = np.load("out/wa_persist_20250719_18z.npz")["occupancy"]
    except FileNotFoundError:
        pers = None

    print("\n--- F1 under each matching rule (radius 2 cells = 10 km) ---")
    hdr = f"  {'model / threshold':<26}{'exact':>10}{'tolerated':>12}{'union':>10}"
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for thr in (0.1, 0.3, 0.5, 0.7, 0.9):
        p = (pred_p >= thr) & land
        row = [score(p, obs, r)["f1"] for r in ("exact", "tolerated", "union")]
        print(f"  WILDFIRE-FM p>={thr:<21.1f}{row[0]:>10.4f}{row[1]:>12.4f}{row[2]:>10.4f}")
    if pers is not None:
        row = [score(pers.astype(bool) & land, obs, r)["f1"] for r in ("exact", "tolerated", "union")]
        print(f"  {'PERSISTENCE':<26}{row[0]:>10.4f}{row[1]:>12.4f}{row[2]:>10.4f}")

    # --- operating characteristics at 0.5 ------------------------------
    print("\n--- detail at p>=0.5, exact matching ---")
    s5 = score((pred_p >= 0.5) & land, obs, "exact")
    print(f"  TP={s5['tp']}  FP={s5['fp']}  FN={s5['fn']}")
    print(f"  precision={s5['precision']:.5f}  recall={s5['recall']:.4f}")
    print(f"  cells flagged: {int(((pred_p>=0.5)&land).sum()):,}  vs {n_obs} that burned"
          f"   -> frequency bias {int(((pred_p>=0.5)&land).sum())/max(n_obs,1):.0f}x")


if __name__ == "__main__":
    main()
