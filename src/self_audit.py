"""Run Part 1's kind of audit on the Part 2 model: what is it actually using?

Part 1 showed WILDFIRE-FM's output was a population-shaped static map. The same
suspicion applies here, so the same kind of test: break one input at a time and
see what the score does. Uses the three-seed ensemble (fixaug checkpoints),
strict new-cell F1, threshold chosen on validation and never re-tuned under a
perturbation. No retraining.

A. Permutation importance. Each channel group is replaced by the same group from
   a different tile of the same test season (a permutation across tiles), which
   keeps every value realistic but severs it from this fire. A large drop means
   the model depends on that group for THIS fire. Weather is also shuffled
   within issue hour only, which keeps time-of-day intact -- if that costs far
   less than a free shuffle, the model was reading the clock.

B. Wind physics. If the model has learned that fire runs downwind, its predicted
   new cells should sit downwind of the current fire, and reversing the wind
   (u, v -> -u, -v) should move them upwind. Measured as the displacement of
   the predicted-new-cell centroid from the fire centroid, projected onto the
   wind direction, in km. Compared with where new cells actually appeared.

C. Reach. How far from the current fire are new cells, actually versus as
   predicted? A model that only ever predicts adjacent cells is a learned
   dilation and cannot catch a run of several km -- which is what the per-fire
   losses on short explosive fires (eval_suite.py) suggest.

usage: self_audit.py [--tag=fixaug]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, "src")
from diurnal_split import issue_hour
from eval_suite import SEEDS, THRESHOLDS, f1, strict_counts
from spread_data import PREV_FIRE_CH, build_input, compute_norm, list_tiles, tile_year, year_split
from spread_model import SpreadUNet

GROUPS = {
    "fire mask":          [PREV_FIRE_CH],
    "wind (u, v)":        [2, 3],
    "temp + dewpoint":    [0, 1],
    "CAPE/pres/BLH/vis":  [4, 5, 6, 7],
    "precipitation":      [8, 9],
    "fuel + canopy":      [11, 12],
    "terrain":            [13, 14, 15, 16],
    "all weather":        list(range(10)),
}
N_REPEAT = 2
MIN_WIND = 2.0      # m/s; below this the wind direction is too weak to test


def load(files):
    raw, y, b = zip(*(build_input(f) for f in files))
    return np.stack(raw), np.stack(y).astype(bool), np.stack(b).astype(bool)


@torch.no_grad()
def ensemble_prob(models, raw, norm, dev, bs=64):
    mean = norm["mean"][None, :, None, None]
    std = norm["std"][None, :, None, None]
    out = []
    for i in range(0, len(raw), bs):
        x = torch.from_numpy(((raw[i:i + bs] - mean) / std).astype(np.float32)).to(dev)
        out.append(torch.stack([torch.sigmoid(m(x))[:, 0] for m in models]).mean(0).cpu().numpy())
    return np.concatenate(out)


def score(prob, thr, y, b):
    return f1(strict_counts(prob >= thr, y, b).sum(0))


def downwind_km(weights, raw):
    """Per-tile displacement (km) of the weight centroid from the fire centroid,
    projected on the mean wind over the fire. NaN where undefined."""
    out = np.full(len(raw), np.nan)
    ii, jj = np.indices(raw.shape[2:])
    for k in range(len(raw)):
        fire = raw[k, PREV_FIRE_CH] > 0.5
        w = weights[k]
        if not fire.any() or w.sum() <= 0:
            continue
        u, v = raw[k, 2][fire].mean(), raw[k, 3][fire].mean()
        sp = np.hypot(u, v)
        if sp < MIN_WIND:
            continue
        di = (ii * w).sum() / w.sum() - ii[fire].mean()      # rows, southward
        dj = (jj * w).sum() / w.sum() - jj[fire].mean()      # cols, eastward
        out[k] = (dj * u + (-di) * v) / sp                   # 1 cell = 1 km
    return out


def reach(mask, raw):
    """Distances (km) from each cell in mask to the nearest current fire cell."""
    d = []
    for k in range(len(raw)):
        fire = raw[k, PREV_FIRE_CH] > 0.5
        if fire.any() and mask[k].any():
            d.append(distance_transform_edt(~fire)[mask[k]])
    return np.concatenate(d) if d else np.zeros(0)


def main(*args):
    tag = "fixaug"
    for a in args:
        if a.startswith("--tag="):
            tag = a.split("=", 1)[1]
    tiles = list_tiles()
    years = sorted({tile_year(t) for t in tiles})
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    rng = np.random.default_rng(0)

    imp = {g: [] for g in ["none", *GROUPS, "all weather, same hour"]}
    dw = dict(truth=[], model=[], reversed=[])
    dist = dict(truth=[], model=[], truth_2020=[], model_2020=[])
    for ty in years:
        tr, va, te, _ = year_split(tiles, ty)
        norm = compute_norm(tr)
        models = []
        for s in SEEDS:
            m = SpreadUNet().to(dev)
            m.load_state_dict(torch.load(f"out/folds/spread_test{ty}_seed{s}_{tag}.pt",
                                         map_location=dev))
            models.append(m.eval())
        vr, vy, vb = load(va)
        vp = ensemble_prob(models, vr, norm, dev)
        thr = max(THRESHOLDS, key=lambda t: score(vp, t, vy, vb))

        raw, y, b = load(te)
        prob = ensemble_prob(models, raw, norm, dev)
        base = score(prob, thr, y, b)
        imp["none"].append(base)
        hours = np.array([issue_hour(f) for f in te])

        for g, ch in GROUPS.items():
            drops = []
            for _ in range(N_REPEAT):
                x = raw.copy()
                x[:, ch] = raw[rng.permutation(len(raw))][:, ch]
                drops.append(score(ensemble_prob(models, x, norm, dev), thr, y, b))
            imp[g].append(np.mean(drops))
        drops = []
        for _ in range(N_REPEAT):
            x = raw.copy()
            for h in (0, 12):
                idx = np.where(hours == h)[0]
                x[idx[:, None], np.arange(10)[None]] = raw[rng.permutation(idx)][:, :10]
            drops.append(score(ensemble_prob(models, x, norm, dev), thr, y, b))
        imp["all weather, same hour"].append(np.mean(drops))

        # B. wind physics -- weights are probability mass on unburned cells
        newp = prob * ~b
        xr = raw.copy(); xr[:, 2:4] *= -1
        newr = ensemble_prob(models, xr, norm, dev) * ~b
        dw["truth"].append(downwind_km((y & ~b).astype(float), raw))
        dw["model"].append(downwind_km(newp, raw))
        dw["reversed"].append(downwind_km(newr, raw))

        # C. reach
        dt, dm = reach(y & ~b, raw), reach((prob >= thr) & ~b, raw)
        dist["truth"].append(dt); dist["model"].append(dm)
        if ty == 2020:
            dist["truth_2020"].append(dt); dist["model_2020"].append(dm)
        print(f"  {ty}: base {base:.4f}  " + "  ".join(
            f"{g.split()[0]} {imp[g][-1]:.3f}" for g in GROUPS), flush=True)

    print("\nA. PERMUTATION IMPORTANCE  (strict new-cell F1, ensemble, mean over 8 seasons)")
    b0 = np.mean(imp["none"])
    print(f"  {'intact':<26}{b0:.4f}")
    rows = sorted(((g, np.mean(v)) for g, v in imp.items() if g != "none"), key=lambda r: r[1])
    for g, v in rows:
        print(f"  {g:<26}{v:.4f}   drop {b0 - v:+.4f}  ({(b0 - v) / b0:5.1%})")

    print(f"\nB. WIND PHYSICS  (centroid displacement along the wind, km; tiles with "
          f">= {MIN_WIND} m/s)")
    res_b = {}
    for k, lbl in (("truth", "actual new cells"), ("model", "model, real wind"),
                   ("reversed", "model, wind reversed")):
        v = np.concatenate(dw[k]); v = v[~np.isnan(v)]
        res_b[k] = dict(mean=float(v.mean()), median=float(np.median(v)),
                        frac_downwind=float((v > 0).mean()), n=int(len(v)))
        print(f"  {lbl:<24} mean {v.mean():+.3f}  median {np.median(v):+.3f}  "
              f"downwind in {(v > 0).mean():.1%} of {len(v)} tiles")

    print("\nC. REACH  (distance of new cells from the current fire, km)")
    res_c = {}
    for k, lbl in (("truth", "actual, all seasons"), ("model", "model, all seasons"),
                   ("truth_2020", "actual, 2020"), ("model_2020", "model, 2020")):
        v = np.concatenate(dist[k])
        res_c[k] = dict(n=int(len(v)), le1=float((v <= 1.5).mean()),
                        le3=float((v <= 3.5).mean()), p90=float(np.percentile(v, 90)))
        print(f"  {lbl:<22} n={len(v):>6}  adjacent {(v <= 1.5).mean():6.1%}  "
              f"within 3 km {(v <= 3.5).mean():6.1%}  90th pct {np.percentile(v, 90):5.1f} km")

    out = f"out/self_audit_{tag}.json"
    json.dump(dict(importance={g: list(map(float, v)) for g, v in imp.items()},
                   wind=res_b, reach=res_c), open(out, "w"), indent=1)
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
