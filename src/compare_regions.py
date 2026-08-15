"""Side-by-side: Washington (out of domain) vs California (training region).

Tests the prediction made before the CA data existed: that the static-map
behaviour is intrinsic, and that California's metrics look better only because
population and fire co-locate there.
"""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from evaluate import score

CFG = {
    "WA": dict(preds="data/preds", csv="out/season_results.csv",
               statics="out/wa_input_full_sum_20250719_18z.npz",
               label="Washington (out of domain, Jun-Sep 2025)"),
    "CA": dict(preds="data/preds_CA", csv="out/season_results_CA.csv",
               statics="out/CA_statics.npz",
               label="California (training region, Oct 2024 test month)"),
}


def load(region):
    c = CFG[region]
    files = sorted(glob.glob(f"{c['preds']}/*.npz"))
    P = np.stack([np.load(f)["prob"] for f in files])
    O = np.stack([np.load(f)["obs"] for f in files]).astype(bool)
    R = np.stack([np.load(f)["pers"] for f in files]).astype(bool)
    b = np.load(c["statics"])
    return P, O, R, b["channels"], b["channels"][12] > 0, pd.read_csv(c["csv"])


def pooled_f1(P, O, land, thr=None, R=None):
    TP = FP = FN = 0
    for i in range(len(O)):
        pred = (R[i] & land) if thr is None else ((P[i] >= thr) & land)
        s = score(pred, O[i], "exact")
        TP += s["tp"]; FP += s["fp"]; FN += s["fn"]
    pr = TP/(TP+FP) if TP+FP else 0; rc = TP/(TP+FN) if TP+FN else 0
    return 2*pr*rc/(pr+rc) if pr+rc else 0.0


def main():
    rows = {}
    for region in ("WA", "CA"):
        P, O, R, ch, land, df = load(region)
        flat = P[:, land]
        mean_map = flat.mean(axis=0)
        v_tot = flat.var(); v_sp = mean_map.var()

        rng = np.random.default_rng(0)
        idx = rng.choice(len(P), size=min(50, len(P)), replace=False)
        cors = [spearmanr(flat[i], flat[j])[0] for k, i in enumerate(idx) for j in idx[k+1:]]

        n_land = int(land.sum())
        flagged = (P >= 0.5) & land
        frac = flagged.sum(axis=(1, 2)) / n_land
        n_obs = O.sum(axis=(1, 2))
        rec = (flagged & O).sum() / n_obs.sum()
        rand = (frac * n_obs).sum() / n_obs.sum()

        obs_freq = O.sum(axis=0)[land].astype(float)
        a = df.auroc.dropna()

        rows[region] = dict(
            label=CFG[region]["label"],
            n=len(P), fire_cells=int(O.sum()),
            model_f1=pooled_f1(P, O, land, thr=0.5),
            pers_f1=pooled_f1(P, O, land, thr=None, R=R),
            auroc_med=a.median(), below_chance=100*(a < 0.5).mean(),
            static_pct=100*v_sp/v_tot,
            inter_r=float(np.median(cors)),
            r_pop=spearmanr(mean_map, ch[15][land])[0],
            r_house=spearmanr(mean_map, ch[14][land])[0],
            r_fire=spearmanr(mean_map, obs_freq)[0],
            recall=rec, rand_recall=rand,
            p_fire=float(P[O].mean()), p_land=float(P[:, land][~O[:, land]].mean()),
        )

    w, c = rows["WA"], rows["CA"]
    print(f"{'':<42}{'WASHINGTON':>16}{'CALIFORNIA':>16}")
    print(f"{'':<42}{'(out of domain)':>16}{'(training region)':>16}")
    print("-" * 74)
    def line(lbl, k, fmt="{:.4f}"):
        print(f"  {lbl:<40}{fmt.format(w[k]):>16}{fmt.format(c[k]):>16}")

    line("issue times scored", "n", "{:.0f}")
    line("observed fire cells", "fire_cells", "{:,.0f}")
    print()
    print("  --- headline performance ---")
    line("pooled exact F1, model p>=0.5", "model_f1", "{:.5f}")
    line("pooled exact F1, persistence", "pers_f1", "{:.5f}")
    print(f"  {'persistence / model':<40}{w['pers_f1']/max(w['model_f1'],1e-9):>15.0f}x"
          f"{c['pers_f1']/max(c['model_f1'],1e-9):>15.0f}x")
    line("median AUROC", "auroc_med", "{:.4f}")
    line("% issue times below chance", "below_chance", "{:.1f}%")
    print()
    print("  --- is it a static map? ---")
    line("variance in fixed spatial pattern", "static_pct", "{:.1f}%")
    line("median inter-timestep rank corr", "inter_r", "{:.4f}")
    print()
    print("  --- what does the fixed map track? ---")
    line("spearman(mean pred, population)", "r_pop", "{:+.3f}")
    line("spearman(mean pred, housing)", "r_house", "{:+.3f}")
    line("spearman(mean pred, OBSERVED FIRE)", "r_fire", "{:+.3f}")
    print()
    print("  --- recall vs blanketing the same area ---")
    line("model recall @0.5", "recall", "{:.4f}")
    line("random-flagging recall", "rand_recall", "{:.4f}")
    print(f"  {'ratio':<40}{w['recall']/max(w['rand_recall'],1e-9):>15.2f}x"
          f"{c['recall']/max(c['rand_recall'],1e-9):>15.2f}x")
    print()
    print("  --- separation ---")
    line("mean p at burned cells", "p_fire", "{:.4f}")
    line("mean p at unburned land", "p_land", "{:.4f}")
    print(f"  {'difference':<40}{w['p_fire']-w['p_land']:>16.4f}{c['p_fire']-c['p_land']:>16.4f}")


if __name__ == "__main__":
    main()
