"""Season-level analysis: WILDFIRE-FM vs persistence across all scored issue times."""
from __future__ import annotations

import glob
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from evaluate import disk, score  # noqa: E402
from scipy.ndimage import binary_dilation  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402


def pooled(rule: str, land: np.ndarray, thr: float | None) -> dict:
    """Micro-averaged: pool TP/FP/FN across every issue time, then compute F1.

    More robust than averaging per-timestep F1, which over-weights timesteps
    with a handful of fire cells.
    """
    TP = FP = FN = 0
    for f in sorted(glob.glob("data/preds/*.npz")):
        d = np.load(f)
        obs = d["obs"].astype(bool)
        pred = ((d["prob"] >= thr) & land) if thr is not None else (d["pers"].astype(bool) & land)
        s = score(pred, obs, rule)
        TP += s["tp"]; FP += s["fp"]; FN += s["fn"]
    prec = TP / (TP + FP) if TP + FP else 0.0
    rec = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tp=TP, fp=FP, fn=FN, precision=prec, recall=rec, f1=f1)


def main() -> None:
    df = pd.read_csv("out/season_results.csv")
    land = np.load("out/wa_input_full_sum_20250719_18z.npz")["channels"][12] > 0

    print(f"issue times scored: {len(df)}")
    print(f"date range        : {df.issue.min()} .. {df.issue.max()}")
    print(f"observed fire cells: total {df.n_obs.sum():,}  "
          f"median/timestep {df.n_obs.median():.0f}  max {df.n_obs.max()}")

    print("\n" + "=" * 68)
    print("PER-TIMESTEP: model vs persistence (best threshold for the model)")
    print("=" * 68)
    print(f"  {'rule':<12}{'model med':>11}{'pers med':>11}{'model mean':>12}{'pers mean':>11}{'model wins':>12}")
    for r in ("exact", "tol", "union"):
        m, p = df[f"m_f1_{r}"], df[f"p_f1_{r}"]
        wins = (m > p).sum()
        print(f"  {r:<12}{m.median():>11.4f}{p.median():>11.4f}"
              f"{m.mean():>12.4f}{p.mean():>11.4f}{wins:>8} /{len(df):<4}")

    print("\n  Wilcoxon signed-rank, model vs persistence (paired, per timestep):")
    for r in ("exact", "tol", "union"):
        m, p = df[f"m_f1_{r}"], df[f"p_f1_{r}"]
        try:
            stat, pv = wilcoxon(m, p)
            direction = "model worse" if m.median() < p.median() else "model better"
            print(f"    {r:<8} p = {pv:.3e}   ({direction})")
        except ValueError as e:
            print(f"    {r:<8} {e}")

    print("\n" + "=" * 68)
    print("POOLED (micro-averaged over every cell of every issue time)")
    print("=" * 68)
    print(f"  {'model':<28}{'precision':>11}{'recall':>9}{'F1':>9}")
    for thr in (0.1, 0.3, 0.5):
        s = pooled("exact", land, thr)
        print(f"  WILDFIRE-FM p>={thr:<21.1f}{s['precision']:>11.5f}{s['recall']:>9.4f}{s['f1']:>9.5f}")
    s = pooled("exact", land, None)
    print(f"  {'PERSISTENCE':<28}{s['precision']:>11.5f}{s['recall']:>9.4f}{s['f1']:>9.5f}")
    print(f"    (TP={s['tp']}  FP={s['fp']}  FN={s['fn']})")

    print("\n  under each matching rule:")
    print(f"  {'':<28}{'exact':>10}{'tolerated':>12}{'union':>10}")
    row = [pooled(r, land, 0.1)["f1"] for r in ("exact", "tolerated", "union")]
    print(f"  {'WILDFIRE-FM p>=0.1':<28}{row[0]:>10.5f}{row[1]:>12.5f}{row[2]:>10.5f}")
    row = [pooled(r, land, None)["f1"] for r in ("exact", "tolerated", "union")]
    print(f"  {'PERSISTENCE':<28}{row[0]:>10.5f}{row[1]:>12.5f}{row[2]:>10.5f}")

    print("\n" + "=" * 68)
    print("DISCRIMINATION")
    print("=" * 68)
    a = df.auroc.dropna()
    print(f"  AUROC  median {a.median():.4f}   mean {a.mean():.4f}   "
          f"IQR [{a.quantile(.25):.3f}, {a.quantile(.75):.3f}]")
    print(f"  below chance (<0.5): {(a < 0.5).sum()} / {len(a)}  ({100*(a<0.5).mean():.1f}%)")
    print(f"  below 0.3          : {(a < 0.3).sum()} / {len(a)}  ({100*(a<0.3).mean():.1f}%)")
    lift = (df.ap / df.base_rate).dropna()
    print(f"  PR-AUC lift over random: median {lift.median():.2f}x  "
          f"({(lift<1).sum()} of {len(lift)} below 1.0x)")
    print(f"  p at fire cells vs land: {df.p_fire.mean():.4f} vs {df.p_land.mean():.4f}")

    print("\n" + "=" * 68)
    print("DOES POOR AUROC CLUSTER? (median AUROC by subgroup)")
    print("=" * 68)
    df["hour"] = df.issue.str[-2:]
    print("  by issue hour (UTC):")
    for h, g in df.groupby("hour"):
        print(f"    {h}z  n={len(g):3d}  AUROC {g.auroc.median():.3f}  "
              f"model_f1 {g.m_f1_exact.median():.5f}  pers_f1 {g.p_f1_exact.median():.4f}")
    print("  by fire size (observed cells):")
    df["size"] = pd.cut(df.n_obs, [0, 2, 5, 15, 10000],
                        labels=["1-2", "3-5", "6-15", "16+"])
    for s, g in df.groupby("size", observed=True):
        print(f"    {str(s):<6} n={len(g):3d}  AUROC {g.auroc.median():.3f}  "
              f"model_f1 {g.m_f1_exact.median():.5f}  pers_f1 {g.p_f1_exact.median():.4f}")

    print("\n" + "=" * 68)
    print(f"  model flagged a median of {df.n_flagged_05.median():.0f} cells at p>=0.5 "
          f"against a median of {df.n_obs.median():.0f} that burned")
    print(f"  median frequency bias: {(df.n_flagged_05/df.n_obs).median():.0f}x")


if __name__ == "__main__":
    main()
