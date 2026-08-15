"""Why is WILDFIRE-FM at chance on Washington? Mechanism diagnostics.

Uses the 301 cached predictions, so no HRRR refetch.
"""
from __future__ import annotations

import glob

import numpy as np
from scipy.stats import spearmanr

from evaluate import score


def main() -> None:
    files = sorted(glob.glob("data/preds/*.npz"))
    base = np.load("out/wa_input_full_sum_20250719_18z.npz")
    ch = base["channels"]
    land = ch[12] > 0
    lon, lat = base["lon"], base["lat"]

    P = np.stack([np.load(f)["prob"] for f in files])          # (T, H, W)
    O = np.stack([np.load(f)["obs"] for f in files]).astype(bool)
    R = np.stack([np.load(f)["pers"] for f in files]).astype(bool)
    T = len(files)
    print(f"loaded {T} cached predictions, grid {P.shape[1:]}\n")

    # ---- A. is the prediction essentially a static map? ------------------
    print("=" * 70)
    print("A. HOW MUCH DOES THE PREDICTION ACTUALLY CHANGE OVER TIME?")
    print("=" * 70)
    flat = P[:, land]
    mean_map = flat.mean(axis=0)
    # variance decomposition
    v_total = flat.var()
    v_spatial = mean_map.var()                       # variance of the time-mean map
    v_temporal = flat.var(axis=0).mean()             # mean over cells of temporal variance
    print(f"  total variance of predictions      : {v_total:.5f}")
    print(f"  variance explained by fixed pattern: {v_spatial:.5f}  ({100*v_spatial/v_total:.1f}%)")
    print(f"  mean per-cell temporal variance    : {v_temporal:.5f}  ({100*v_temporal/v_total:.1f}%)")

    idx = np.random.default_rng(0).choice(T, size=min(60, T), replace=False)
    cors = [spearmanr(flat[i], flat[j])[0] for k, i in enumerate(idx) for j in idx[k+1:]]
    print(f"\n  pairwise spatial rank correlation between timesteps:")
    print(f"    median {np.median(cors):.4f}   p10 {np.percentile(cors,10):.4f}   "
          f"p90 {np.percentile(cors,90):.4f}")
    print("    -> if this is near 1.0 the model is emitting a near-fixed map,")
    print("       i.e. a climatology, not a forecast.")

    # ---- B. is recall just a consequence of flagging a lot? --------------
    print("\n" + "=" * 70)
    print("B. IS RECALL BETTER THAN RANDOM FLAGGING OF THE SAME AREA?")
    print("=" * 70)
    n_land = int(land.sum())
    print(f"  {'thr':<7}{'cells flagged':>15}{'area frac':>11}{'model recall':>14}{'random recall':>15}{'ratio':>8}")
    for thr in (0.1, 0.3, 0.5, 0.7, 0.9):
        flagged = (P >= thr) & land
        n_flag = flagged.sum(axis=(1, 2))
        frac = n_flag / n_land
        tp = (flagged & O).sum(axis=(1, 2))
        n_obs = O.sum(axis=(1, 2))
        rec = tp.sum() / n_obs.sum()
        rand = (frac * n_obs).sum() / n_obs.sum()      # expected recall if flags were random
        print(f"  {thr:<7.1f}{n_flag.mean():>15.0f}{frac.mean():>11.3f}{rec:>14.4f}"
              f"{rand:>15.4f}{rec/max(rand,1e-9):>8.2f}x")
    print("    -> ratio ~1.0 means the model catches exactly what blanketing")
    print("       that much area would catch by chance.")

    # ---- C. can a leave-one-out climatology beat it? --------------------
    print("\n" + "=" * 70)
    print("C. LEAVE-ONE-OUT FIRE CLIMATOLOGY AS A PREDICTOR")
    print("=" * 70)
    freq = O.sum(axis=0).astype(float)
    TPm = FPm = FNm = 0
    TPc = FPc = FNc = 0
    for i in range(T):
        clim = freq - O[i]                       # exclude this timestep
        thr_c = np.quantile(clim[land], 0.995)   # flag top 0.5% of climatology
        predc = (clim >= max(thr_c, 1)) & land
        predm = (P[i] >= 0.5) & land
        for pred, acc in ((predc, "c"), (predm, "m")):
            s = score(pred, O[i], "exact")
            if acc == "c":
                TPc += s["tp"]; FPc += s["fp"]; FNc += s["fn"]
            else:
                TPm += s["tp"]; FPm += s["fp"]; FNm += s["fn"]
    for nm, (tp, fp, fn) in (("climatology (LOO)", (TPc, FPc, FNc)),
                             ("WILDFIRE-FM p>=0.5", (TPm, FPm, FNm))):
        pr = tp/(tp+fp) if tp+fp else 0; rc = tp/(tp+fn) if tp+fn else 0
        f1 = 2*pr*rc/(pr+rc) if pr+rc else 0
        print(f"  {nm:<22} precision {pr:.5f}  recall {rc:.4f}  F1 {f1:.5f}")

    # ---- D. what is the fixed pattern tracking? -------------------------
    print("\n" + "=" * 70)
    print("D. WHAT DOES THE TIME-MEAN PREDICTION MAP CORRELATE WITH?")
    print("=" * 70)
    obs_freq = O.sum(axis=0)[land].astype(float)
    for nm, v in [("housing_density", ch[14]), ("population", ch[15]),
                  ("canopy_cover", ch[13]), ("fuel_fbfm40", ch[12]),
                  ("observed fire frequency", None)]:
        vec = obs_freq if v is None else v[land]
        r = spearmanr(mean_map, vec)[0]
        print(f"  spearman(mean prediction, {nm:<24}) = {r:+.3f}")

    # ---- E. geography ---------------------------------------------------
    print("\n" + "=" * 70)
    print("E. EAST VS WEST")
    print("=" * 70)
    west = land & (lon < -121.5); east = land & (lon > -120)
    print(f"  observed fire cells  west {int(O[:, west].sum()):5d}   east {int(O[:, east].sum()):5d}")
    print(f"  mean predicted p     west {P[:, west].mean():.4f}  east {P[:, east].mean():.4f}")
    print(f"  ratio west/east      {P[:, west].mean()/P[:, east].mean():.2f}x")
    print(f"  -> the model puts {P[:, west].mean()/P[:, east].mean():.1f}x more probability on the")
    print(f"     wet west side, which had {int(O[:, west].sum())/max(int(O[:, east].sum()),1):.2f}x the fire.")


if __name__ == "__main__":
    main()
