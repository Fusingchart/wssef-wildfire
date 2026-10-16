"""Rothermel elliptical spread as a baseline, scored like everything else.

From every currently-burning cell, fire grows as an ellipse (Anderson 1983;
the shape FARSITE uses): ignition at the rear focus, head distance R*T along
the Rothermel max-spread direction, eccentricity from Behave's length-to-width
model, with R, direction and eccentricity from build_rothermel.py.

Because every axis of the ellipse scales linearly with T, each cell has a
minimum ARRIVAL TIME -- the smallest T at which any burning cell's ellipse
covers it. With s = 1/T, cell offset (p along the head direction, q across) and
per-minute ellipse parameters a1, b1, c1 (c1 = focus-to-centre), the cell is
inside when
        (p*s - c1)^2 / a1^2 + q^2 s^2 / b1^2 <= 1,
a quadratic in s whose larger root is 1/T_min. The arrival map is the minimum
over burning cells. It is saved (data/spread_arrival/) because it is also the
natural physics input for a hybrid model.

Predicting "burns within T minutes" for one T gives the baseline. T is not set
to 720 (12 h): Rothermel is a steady-state head-fire rate, while real fire
spends the night slow, so the effective burning time is chosen on the
validation season, from a grid, per fold. Unioning with dil1 is also a
validation-chosen option, because Rothermel at 1 km cannot reach a neighbouring
cell in fuels that spread at < 1.4 m/min.

usage: rothermel_baseline.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, "src")
from eval_suite import SEEDS, f1, fire_id, model_counts, pick, seed_probs, strict_counts
from spread_data import PREV_FIRE_CH, compute_norm, hist_path, list_tiles, tile_year, year_split

ROS_DIR, ARR_DIR = "data/spread_ros", "data/spread_arrival"
T_GRID = (15, 30, 60, 120, 240, 480, 720, 1440)          # minutes
N_BOOT = 2000


def arrival_map(tile: str) -> np.ndarray:
    """Minimum Rothermel arrival time (minutes) for every cell; inf if unreachable."""
    path = os.path.join(ARR_DIR, os.path.basename(tile))
    if os.path.exists(path):
        return np.load(path)["t"].astype(np.float32)
    x = np.load(tile)["x"]
    r = np.load(os.path.join(ROS_DIR, os.path.basename(tile)))
    out = arrival_from(x[PREV_FIRE_CH] > 0.5, r["ros"], r["ecc"], r["dx"], r["dy"])
    os.makedirs(ARR_DIR, exist_ok=True)
    # float16 tops out at 65504 min (45 days); anything slower is "never" anyway
    np.savez_compressed(path, t=np.minimum(out, 6e4).astype(np.float16))
    return out


def arrival_from(fire, ros_map, ecc_map, dx_map, dy_map) -> np.ndarray:
    """Arrival-time map from a fire mask and per-cell Rothermel fields."""
    r = dict(ros=ros_map, ecc=ecc_map, dx=dx_map, dy=dy_map)
    H, W = fire.shape
    out = np.full((H, W), np.inf, np.float32)
    fi, fj = np.nonzero(fire)
    if len(fi):
        ros = r["ros"][fi, fj].astype(np.float64) / 1000.0     # cells (km) per minute
        e = np.clip(r["ecc"][fi, fj].astype(np.float64), 0.0, 0.99)
        ex, ny = r["dx"][fi, fj].astype(np.float64), r["dy"][fi, fj].astype(np.float64)
        # grid: col = east, row = south. Head direction in (col, row) components:
        hc, hr = ex, -ny
        nrm = np.hypot(hc, hr); nrm[nrm == 0] = 1.0
        hc, hr = hc / nrm, hr / nrm
        back = ros * (1 - e) / (1 + e)
        a1 = (ros + back) / 2.0
        b1 = a1 * np.sqrt(1 - e ** 2)
        c1 = a1 - back                                         # rear focus -> centre
        ii, jj = np.indices((H, W))
        best = out.astype(np.float64).ravel()
        for k in np.nonzero(ros > 0)[0]:
            dc, dr = (jj - fj[k]).ravel(), (ii - fi[k]).ravel()
            p = dc * hc[k] + dr * hr[k]
            q = -dc * hr[k] + dr * hc[k]
            A = p ** 2 / a1[k] ** 2 + q ** 2 / b1[k] ** 2
            B = -2 * p * c1[k] / a1[k] ** 2
            C = c1[k] ** 2 / a1[k] ** 2 - 1                    # = e^2 - 1 < 0
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (-B + np.sqrt(B ** 2 - 4 * A * C)) / (2 * A)
                t = np.where(A > 0, 1.0 / s, 0.0)
            best = np.minimum(best, t)
        out = best.reshape(H, W).astype(np.float32)
        out[fire] = 0.0
    return out


def load_target_burned(f):
    return np.load(f)["y"].astype(bool), np.load(hist_path(f))["burned"].astype(bool)


def grid_counts(files):
    """{(T, with_dil1): (N, 3)} strict counts for every Rothermel option."""
    from scipy.ndimage import binary_dilation
    out = defaultdict(list)
    for f in files:
        arr = arrival_map(f)
        fire = np.load(f)["x"][PREV_FIRE_CH] > 0.5
        dil1 = binary_dilation(fire, np.ones((3, 3), bool)) if fire.any() else fire
        y, b = load_target_burned(f)
        out["dil1"].append(strict_counts(dil1[None], y[None], b[None])[0])
        for T in T_GRID:
            reach = arr <= T
            for u in (False, True):
                pred = reach | dil1 if u else reach
                out[(T, u)].append(strict_counts(pred[None], y[None], b[None])[0])
    return {k: np.array(v) for k, v in out.items()}


def main():
    tiles = list_tiles()
    years = sorted({tile_year(t) for t in tiles})
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    per_tile, folds, test_files = defaultdict(list), [], []
    for ty in years:
        tr, va, te, vy = year_split(tiles, ty)
        vg, tg = grid_counts(va), grid_counts(te)
        opts = {k: v for k, v in vg.items() if k != "dil1"}
        k_all = pick(opts)
        k_pure = pick({k: v for k, v in opts.items() if not k[1]})
        norm = compute_norm(tr)
        ck = [f"out/folds/spread_test{ty}_seed{s}_fixaug.pt" for s in SEEDS]
        vp, vy_, vb = seed_probs(va, norm, ck, dev, None)
        tp, ty_, tb = seed_probs(te, norm, ck, dev, None)
        thr = pick(model_counts(vp.mean(0), vy_, vb))
        res = dict(ensemble=model_counts(tp.mean(0), ty_, tb)[thr], dil1=tg["dil1"],
                   rothermel=tg[k_pure], rothermel_dil1=tg[k_all])
        fold = dict(test_year=ty, T_pure=k_pure[0], T_best=k_all[0], best_unions_dil1=k_all[1])
        for m, c in res.items():
            per_tile[m].append(c)
            fold[m] = f1(c.sum(0))
        folds.append(fold)
        test_files.append(te)
        print(f"  {ty}: ensemble {fold['ensemble']:.4f}  dil1 {fold['dil1']:.4f}  "
              f"rothermel {fold['rothermel']:.4f} [T={k_pure[0]} min]  "
              f"best rothermel option {fold['rothermel_dil1']:.4f} "
              f"[T={k_all[0]}, +dil1={k_all[1]}]", flush=True)

    methods = ["ensemble", "dil1", "rothermel", "rothermel_dil1"]
    print(f"\n{'year':<6}" + "".join(f"{m:>16}" for m in methods))
    for f in folds:
        print(f"{f['test_year']:<6}" + "".join(f"{f[m]:>16.4f}" for m in methods))
    print(f"{'mean':<6}" + "".join(f"{np.mean([f[m] for f in folds]):>16.4f}" for m in methods))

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
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        return np.mean([f[a] - f[b] for f in folds]), lo, hi

    print(f"\nfire-level bootstrap ({N_BOOT} draws)")
    cis = {}
    for a, b in (("ensemble", "rothermel_dil1"), ("rothermel_dil1", "dil1"), ("rothermel", "dil1")):
        p, lo, hi = boot(a, b)
        cis[f"{a}-{b}"] = dict(margin=p, lo=lo, hi=hi)
        print(f"  {a:>15} - {b:<15} {p:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")

    # who wins on which fires: the per-fire split from eval_suite, now three-way
    fires = []
    for fi, files in enumerate(test_files):
        g = defaultdict(list)
        for i, f in enumerate(files):
            g[fire_id(f)].append(i)
        for fid, idx in g.items():
            c = {m: per_tile[m][fi][idx].sum(0) for m in methods}
            fires.append(dict(fire=fid, n_tiles=len(idx), new_cells=int(c["dil1"][0] + c["dil1"][2]),
                              **{m: f1(c[m]) for m in methods}))
    big = [r for r in fires if r["new_cells"] >= 50]
    print(f"\nfires with >= 50 new cells ({len(big)}), best method per fire:")
    for lbl, sel in (("short (<= 5 tiles)", [r for r in big if r["n_tiles"] <= 5]),
                     ("long  (> 5 tiles)", [r for r in big if r["n_tiles"] > 5])):
        best = defaultdict(int)
        for r in sel:
            best[max(("ensemble", "dil1", "rothermel_dil1"), key=lambda m: r[m])] += 1
        print(f"  {lbl:<20} n={len(sel):>3}   " + "  ".join(f"{m} {best[m]}" for m in
                                                          ("ensemble", "dil1", "rothermel_dil1")))

    json.dump(dict(folds=folds, bootstrap=cis, fires=fires), open("out/rothermel_baseline.json", "w"),
              indent=1, default=float)
    print("\nwritten out/rothermel_baseline.json")


if __name__ == "__main__":
    main()
