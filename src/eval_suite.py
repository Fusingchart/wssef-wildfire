"""One evaluation pass: seed ensemble, a wind-directed baseline, fire-level CIs.

Everything here is scored on STRICTLY new cells (never detected earlier in the
season; see build_burn_history.py), with every operating choice made on the
validation season and applied unchanged to test. No retraining.

1. Seed ensemble. The three seeds' probabilities are averaged per fold and the
   threshold chosen on validation. One model to report instead of three draws.

2. Wind-directed dilation. dil1 grows the mask one cell in every direction. The
   model's edge over it is precision, which suggests it has learned WHICH
   direction fire goes. The obvious rival explanation is "downwind", and a
   rule can do that without a network: predict cells within distance r of the
   fire whose wind alignment (alignment.py, ch 17: |wind| x cos of the angle
   between wind and the fire->cell direction, m/s) is at least a. r and a are
   chosen on validation per fold. a = -inf, r = 1.5 is exactly dil1 -- checked.

3. Fire-level bootstrap. n = 8 seasons cannot carry a significance claim after
   correction (AUDIT.md finding 4). Resampling whole FIRES within each season
   (tiles from one fire are not independent, so tiles must not be resampled)
   gives a 95% interval on the mean-over-seasons F1 margin.

usage: eval_suite.py [--tag=fixaug] [--samepass]
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch.utils.data import DataLoader

sys.path.insert(0, "src")
from alignment import alignment_channels, n_channels
from spread_data import (PREV_FIRE_CH, SpreadTiles, compute_norm, hist_path, list_tiles,
                         tile_year, year_split)
from spread_model import SpreadUNet

THRESHOLDS = (0.1, 0.3, 0.5, 0.7)
RADII = (1.5, 2.5, 3.5)                       # EDT distance; 1.5 == 8-neighbour dil1
ALIGNS = (-np.inf, -2.0, -1.0, 0.0, 1.0, 2.0)  # m/s; -inf == no wind condition
N_BOOT = 2000
SEEDS = (0, 1, 2)


def f1(c):
    tp, fp, fn = c
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def fire_id(path: str) -> str:
    b = os.path.basename(path)[:-4]
    return f"{b[:4]}_{b.split('_', 2)[2]}"      # year + tracker fire id


def strict_counts(pred, y, burned):
    """Per-tile (tp, fp, fn) on strictly new cells. All arrays (N, H, W) bool."""
    new = y & ~burned
    ax = tuple(range(1, pred.ndim))
    return np.stack([(pred & new).sum(ax), (pred & ~y & ~burned).sum(ax),
                     (~pred & new).sum(ax)], axis=1)


def load_target(f, target_dir):
    p = os.path.join(target_dir, os.path.basename(f)) if target_dir else f
    return np.load(p)["y"].astype(bool)


def baseline_counts(files, target_dir):
    """{(r, a): (N, 3) counts} for the wind-directed dilation grid."""
    out = {(r, a): [] for r in RADII for a in ALIGNS}
    for f in files:
        x = np.load(f)["x"].astype(np.float32)
        fire = x[PREV_FIRE_CH] > 0.5
        # EDT of an all-True array is not "infinitely far": scipy measures to an
        # implicit border and returns small distances. 13 tiles have an empty
        # input mask, and dilation of nothing must be nothing.
        dist = distance_transform_edt(~fire) if fire.any() else np.full(fire.shape, np.inf)
        walign = alignment_channels(x)[0]
        y = load_target(f, target_dir)
        b = np.load(hist_path(f))["burned"].astype(bool)
        for r in RADII:
            near = dist <= r
            for a in ALIGNS:
                pred = near if a == -np.inf else (near & ((walign >= a) | fire))
                out[(r, a)].append(strict_counts(pred[None], y[None], b[None])[0])
    return {k: np.array(v) for k, v in out.items()}


@torch.no_grad()
def seed_probs(files, norm, ckpts, dev, target_dir):
    """(n_seeds, N, H, W) probabilities, plus y and burned, in file order."""
    dl = DataLoader(SpreadTiles(files, norm, target_dir=target_dir), batch_size=32)
    probs, ys, bs = [[] for _ in ckpts], [], []
    models = []
    for ck in ckpts:
        m = SpreadUNet(in_ch=n_channels(False)).to(dev)
        m.load_state_dict(torch.load(ck, map_location=dev))
        models.append(m.eval())
    for x, y, b in dl:
        x = x.to(dev)
        for i, m in enumerate(models):
            probs[i].append(torch.sigmoid(m(x))[:, 0].cpu().numpy())
        ys.append(y[:, 0].numpy() > 0.5)
        bs.append(b[:, 0].numpy() > 0.5)
    return np.stack([np.concatenate(p) for p in probs]), np.concatenate(ys), np.concatenate(bs)


def model_counts(prob, y, b):
    return {th: strict_counts(prob >= th, y, b) for th in THRESHOLDS}


def pick(grid_counts):
    """Key whose pooled counts give the best strict F1 (validation)."""
    return max(grid_counts, key=lambda k: f1(grid_counts[k].sum(0)))


def main(*args):
    tag, samepass = "fixaug", False
    for a in args:
        if a.startswith("--tag="):
            tag = a.split("=", 1)[1]
        elif a == "--samepass":
            samepass, tag = True, "samepass"
        else:
            raise SystemExit(f"unknown option {a}")
    target_dir = "data/spread_y24" if samepass else None
    tiles = list_tiles()
    if samepass:
        tiles = [t for t in tiles if load_target(t, target_dir).sum() >= 2]
    years = sorted({tile_year(t) for t in tiles})
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"tag={tag}  target={'same-pass 24h' if samepass else '12h'}  {len(tiles):,} tiles",
          flush=True)

    per_tile = {}          # method -> list over folds of (N_test, 3)
    test_files, folds = [], []
    for ty in years:
        tr, va, te, vy = year_split(tiles, ty)
        norm = compute_norm(tr)
        ckpts = [f"out/folds/spread_test{ty}_seed{s}_{tag}.pt" for s in SEEDS]
        ckpts = [c for c in ckpts if os.path.exists(c)]
        vp, vy_, vb = seed_probs(va, norm, ckpts, dev, target_dir)
        tp_, ty_, tb = seed_probs(te, norm, ckpts, dev, target_dir)

        fold = dict(test_year=ty, val_year=vy, n_test=len(te))
        res = {}
        for i in range(len(ckpts)):
            thr = pick(model_counts(vp[i], vy_, vb))
            res[f"seed{i}"] = model_counts(tp_[i], ty_, tb)[thr]
        thr = pick(model_counts(vp.mean(0), vy_, vb))
        res["ensemble"] = model_counts(tp_.mean(0), ty_, tb)[thr]
        fold["ens_thr"] = thr

        vbase, tbase = baseline_counts(va, target_dir), baseline_counts(te, target_dir)
        res["dil1"] = tbase[(1.5, -np.inf)]
        res["dil2"] = tbase[(2.5, -np.inf)]
        k = pick(vbase)
        res["wind_dil"] = tbase[k]
        fold["wind_dil_r"], fold["wind_dil_a"] = k[0], (None if k[1] == -np.inf else k[1])

        for m, c in res.items():
            per_tile.setdefault(m, []).append(c)
            fold[m] = f1(c.sum(0))
        test_files.append(te)
        folds.append(fold)
        print(f"  {ty}: ens {fold['ensemble']:.4f} (seeds "
              f"{' '.join(f'{fold[f'seed{i}']:.4f}' for i in range(len(ckpts)))})  "
              f"dil1 {fold['dil1']:.4f}  wind-dil {fold['wind_dil']:.4f} "
              f"[r={k[0]}, a={fold['wind_dil_a']}]", flush=True)

    # sanity: the dil1 here must equal train_spread's max_pool dil1 (12 h target)
    if not samepass and os.path.exists("out/rescore_strict_fixaug.json"):
        ref = {r["test_year"]: r["dil1_strict"] for r in json.load(open("out/rescore_strict_fixaug.json"))}
        bad = [f["test_year"] for f in folds if abs(f["dil1"] - ref[f["test_year"]]) > 1e-6]
        print(f"\ndil1 consistency with rescore_strict: {'OK' if not bad else f'MISMATCH {bad}'}")

    # ---- summary
    methods = ["ensemble", "seed0", "seed1", "seed2", "wind_dil", "dil1", "dil2"]
    methods = [m for m in methods if m in per_tile]
    print(f"\n{'year':<6}" + "".join(f"{m:>10}" for m in methods))
    for f in folds:
        print(f"{f['test_year']:<6}" + "".join(f"{f[m]:>10.4f}" for m in methods))
    print(f"{'mean':<6}" + "".join(f"{np.mean([f[m] for f in folds]):>10.4f}" for m in methods))

    # ---- fire-level bootstrap, stratified by season
    rng = np.random.default_rng(0)
    groups = []
    for files in test_files:
        g = defaultdict(list)
        for i, f in enumerate(files):
            g[fire_id(f)].append(i)
        groups.append(list(g.values()))

    def boot(a, b):
        diffs = np.empty(N_BOOT)
        for n in range(N_BOOT):
            d = []
            for fi, grp in enumerate(groups):
                idx = np.concatenate([grp[j] for j in rng.integers(0, len(grp), len(grp))])
                d.append(f1(per_tile[a][fi][idx].sum(0)) - f1(per_tile[b][fi][idx].sum(0)))
            diffs[n] = np.mean(d)
        point = np.mean([f[a] - f[b] for f in folds])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        return point, lo, hi, float((diffs <= 0).mean())

    print(f"\nfire-level bootstrap ({N_BOOT} draws, fires resampled within season; "
          f"{sum(len(g) for g in groups)} fires)")
    cis = {}
    for a, b in (("ensemble", "dil1"), ("ensemble", "wind_dil"), ("wind_dil", "dil1"),
                 ("seed0", "dil1")):
        p, lo, hi, frac = boot(a, b)
        cis[f"{a}-{b}"] = dict(margin=p, lo=lo, hi=hi, frac_le0=frac)
        print(f"  {a:>9} - {b:<9} {p:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
              f"share of draws <= 0: {frac:.3f}")

    # ---- per-fire table: ensemble vs dil1, fires with the most new cells
    fires = []
    for fi, files in enumerate(test_files):
        g = defaultdict(list)
        for i, f in enumerate(files):
            g[fire_id(f)].append(i)
        for fid, idx in g.items():
            e, d = per_tile["ensemble"][fi][idx].sum(0), per_tile["dil1"][fi][idx].sum(0)
            w = per_tile["wind_dil"][fi][idx].sum(0)
            fires.append(dict(fire=fid, n_tiles=len(idx), new_cells=int(e[0] + e[2]),
                              ensemble=f1(e), dil1=f1(d), wind_dil=f1(w)))
    fires.sort(key=lambda r: -r["new_cells"])
    print("\nper fire, ensemble vs dil1 (F1 within each fire; ties are mostly both 0)")
    for lo, hi in ((1, 10), (10, 50), (50, 10**9)):
        g = [r for r in fires if lo <= r["new_cells"] < hi]
        w = sum(r["ensemble"] > r["dil1"] for r in g)
        t = sum(r["ensemble"] == r["dil1"] for r in g)
        print(f"  {lo:>3}-{'' if hi > 10**8 else hi - 1:<4} new cells: {len(g):>4} fires   "
              f"wins {w:>3}  ties {t:>3}  losses {len(g) - w - t:>3}")
    print(f"{'fire':<14}{'tiles':>6}{'new':>7}{'ens':>8}{'dil1':>8}{'wind':>8}")
    for r in fires[:15]:
        print(f"{r['fire']:<14}{r['n_tiles']:>6}{r['new_cells']:>7}"
              f"{r['ensemble']:>8.3f}{r['dil1']:>8.3f}{r['wind_dil']:>8.3f}")

    out = f"out/eval_suite_{tag}.json"
    json.dump(dict(folds=folds, bootstrap=cis, fires=fires), open(out, "w"), indent=1,
              default=float)
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
