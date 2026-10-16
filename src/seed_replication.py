"""Repeat the full leave-one-season-out sweep at three seeds.

Why this exists: the reported Part 2 result is a single training run, and that
run was made BEFORE seeding was added, so it is not reproducible. These three
seeds are therefore three fresh draws, not an attempt to reproduce 0.2269. The
question they answer is not "does seed 0 give the published number" but "does
the CONCLUSION -- beats dilated persistence on new-cell F1 -- survive
re-initialisation".

Protocol is identical to the corrected one in train_spread.run_fold: the
operating threshold is chosen on the validation season and applied to test, so
these numbers are directly comparable to out/audit_threshold.json.

The dilated-persistence baseline does not depend on the seed, so it is also a
free consistency check: if dil1 moves between seeds, something is wrong.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "src")
from spread_data import list_tiles, summarise
from train_spread import run_fold

SEEDS = (0, 1, 2)
OUT = "out/seed_replication.json"
ALIGN = False   # set by --align


def main(*args):
    """--align adds the physics channels; --hist adds the season-to-date burned
    mask as an input and selects on STRICT new-cell F1; --tag=NAME namespaces
    outputs; --samepass trains and scores on the (t+12h, t+24h] same-pass target
    (strict selection), dropping tiles whose 24 h target has <2 cells, the same
    floor build_spread_dataset applies to the 12 h target; --roth adds the
    Rothermel arrival-time channel (rothermel_baseline.py) -- the hybrid.

    The tag matters more than it looks: without distinct names a second run
    would append into the first run's JSON and OVERWRITE its checkpoints, and
    the two configurations would be silently mixed.
    """
    global OUT
    args = list(args)
    align, hist, samepass, roth, tag = False, False, False, False, ""
    while args and args[0].startswith("--"):
        a = args.pop(0)
        if a == "--align":
            align = True
            tag = tag or "align"
        elif a == "--roth":
            roth = True
            tag = tag or "roth"
        elif a == "--samepass":
            samepass = True
            tag = tag or "samepass"
        elif a == "--hist":
            hist = True
            tag = tag or "hist"
        elif a.startswith("--tag="):
            tag = a.split("=", 1)[1]
        else:
            raise SystemExit(f"unknown option {a}")
    if tag:
        OUT = f"out/seed_replication_{tag}.json"
    seeds = [int(a) for a in args] or list(SEEDS)
    tiles = list_tiles()
    target_dir = None
    if samepass:
        target_dir = "data/spread_y24"
        tiles = [t for t in tiles
                 if np.load(os.path.join(target_dir, os.path.basename(t)))["y"].sum() >= 2]
    if not tiles:
        raise SystemExit("no tiles")
    years = sorted({int(os.path.basename(t)[:4]) for t in tiles})
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"{len(tiles):,} tiles | {summarise(tiles)}\ndevice {dev}\n"
          f"align={align}  hist={hist}  tag={tag or '(none)'}  -> {OUT}\n"
          f"seeds {seeds} x {len(years)} folds = {len(seeds)*len(years)} runs\n", flush=True)

    rows = json.load(open(OUT)) if os.path.exists(OUT) else []
    done = {(r["seed"], r["test_year"]) for r in rows}

    for seed in seeds:
        for ty in years:
            if (seed, ty) in done:
                print(f"  seed {seed} test {ty}: already done, skipping", flush=True)
                continue
            t0 = time.time()
            ck = f"_seed{seed}" + (f"_{tag}" if tag else "")
            r = run_fold(ty, tiles, dev, tag=ck, seed=seed, align=align, hist=hist,
                         select="strict" if (hist or samepass or roth) else "new",
                         target_dir=target_dir, roth=roth)
            if not r:
                continue
            r["seed"] = seed
            r["minutes"] = round((time.time() - t0) / 60, 1)
            rows.append(r)
            json.dump(rows, open(OUT, "w"), indent=1)      # checkpoint after every fold
            print(f"  [seed {seed} / test {ty}] new-cell F1 {r['model_new'][2]:.4f}"
                  f"  vs dil1 {r['dil1_new'][2]:.4f}  | strict {r['model_strict'][2]:.4f}"
                  f" vs {r['dil1_strict'][2]:.4f}  ({r['minutes']} min)\n", flush=True)

    report(rows, years)


def report(rows, years):
    from scipy.stats import wilcoxon
    print("\n" + "=" * 62)
    print("PER-FOLD, ACROSS SEEDS   (new-cell F1)")
    print(f"  {'year':<6}{'mean':>9}{'sd':>8}{'min':>9}{'max':>9}{'dil1':>9}{'beats':>7}")
    per_seed = {}
    for y in years:
        v = np.array([r["model_new"][2] for r in rows if r["test_year"] == y])
        d = np.array([r["dil1_new"][2] for r in rows if r["test_year"] == y])
        if not len(v):
            continue
        print(f"  {y:<6}{v.mean():>9.4f}{v.std(ddof=1) if len(v)>1 else 0:>8.4f}"
              f"{v.min():>9.4f}{v.max():>9.4f}{d.mean():>9.4f}{int((v>d).sum()):>4}/{len(v)}")
    for s in sorted({r["seed"] for r in rows}):
        m = np.array([r["model_new"][2] for r in rows if r["seed"] == s])
        d = np.array([r["dil1_new"][2] for r in rows if r["seed"] == s])
        if len(m) < len(years):
            continue
        p = wilcoxon(m, d)[1]
        per_seed[s] = dict(mean=float(m.mean()), wins=int((m > d).sum()),
                           margin=float((m - d).mean()), p=float(p))
    print("\nPER-SEED SUMMARY")
    print(f"  {'seed':<6}{'mean':>9}{'baseline':>10}{'margin':>9}{'wins':>7}{'wilcoxon p':>12}")
    for s, v in per_seed.items():
        print(f"  {s:<6}{v['mean']:>9.4f}{v['mean']-v['margin']:>10.4f}"
              f"{v['margin']:>+9.4f}{v['wins']:>5}/8{v['p']:>12.4f}")
    if per_seed:
        means = np.array([v["mean"] for v in per_seed.values()])
        margins = np.array([v["margin"] for v in per_seed.values()])
        print(f"\n  across seeds: mean {means.mean():.4f} "
              f"(sd {means.std(ddof=1) if len(means)>1 else 0:.4f}, "
              f"range {means.min():.4f}-{means.max():.4f})")
        print(f"  margin over baseline: {margins.mean():+.4f} "
              f"(range {margins.min():+.4f} to {margins.max():+.4f})")
        print(f"  published single-run value was 0.2269, margin +0.0471")
    json.dump(rows, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
