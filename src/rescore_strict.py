"""Re-score the saved three-seed checkpoints on STRICTLY new cells. No retraining.

The 12 h new-cell definition counts re-detections (cells that burned before the
input window) as spread -- 42% of "new" target cells across the dataset, per
build_burn_history.py. This asks whether the headline survives when only cells
never detected earlier in the season count.

Protocol matches train_spread.run_fold: threshold chosen on the validation
season (here on the strict metric), applied to test. Also re-reports the 12 h
metric at the original validation threshold as a consistency check: it must
reproduce the stored sweep numbers exactly, or the checkpoints/norms differ.

usage: rescore_strict.py [TAG]     TAG = fixaug (default), align, or "" (baseline)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from scipy.stats import wilcoxon
from torch.utils.data import DataLoader

sys.path.insert(0, "src")
from alignment import n_channels
from spread_data import SpreadTiles, compute_norm, list_tiles, tile_year, year_split
from spread_model import SpreadUNet
from train_spread import evaluate


def main(tag="fixaug"):
    align = tag == "align"
    src = f"out/seed_replication{'_' + tag if tag else ''}.json"
    stored = {(r["seed"], r["test_year"]): r for r in json.load(open(src))}
    tiles = list_tiles()
    years = sorted({tile_year(t) for t in tiles})
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    rows = []
    for ty in years:
        tr, va, te, vy = year_split(tiles, ty)
        norm = compute_norm(tr, align=align)
        mk = lambda fs: DataLoader(SpreadTiles(fs, norm, align=align), batch_size=16)
        vl, tl = mk(va), mk(te)
        for seed in (0, 1, 2):
            ck = f"out/folds/spread_test{ty}_seed{seed}{'_' + tag if tag else ''}.pt"
            if not os.path.exists(ck):
                continue
            m = SpreadUNet(in_ch=n_channels(align)).to(dev)
            m.load_state_dict(torch.load(ck, map_location=dev))
            v12 = evaluate(m, vl, dev, select="new")
            vst = evaluate(m, vl, dev, select="strict")
            t12 = evaluate(m, tl, dev, fixed_thr=v12["best_thr"], select="new")
            tst = evaluate(m, tl, dev, fixed_thr=vst["best_thr"], select="strict")
            old = stored[(seed, ty)]["model_new"][2]
            r = dict(seed=seed, test_year=ty,
                     model_new=t12["model_new"][2], dil1_new=t12["dil1_new"][2],
                     model_strict=tst["model_strict"][2], dil1_strict=tst["dil1_strict"][2],
                     dil2_strict=tst["dil2_strict"][2],
                     model_strict_pr=tst["model_strict"][:2], dil1_strict_pr=tst["dil1_strict"][:2],
                     thr_strict=vst["best_thr"], stored_new=old)
            rows.append(r)
            flag = "" if abs(r["model_new"] - old) < 1e-4 else f"   !! stored {old:.4f}"
            print(f"  {ty} seed {seed}:  12h {r['model_new']:.4f} vs dil1 {r['dil1_new']:.4f}"
                  f"  |  strict {r['model_strict']:.4f} vs dil1 {r['dil1_strict']:.4f}{flag}",
                  flush=True)

    out = f"out/rescore_strict{'_' + tag if tag else ''}.json"
    json.dump(rows, open(out, "w"), indent=1)

    print(f"\n{'year':<6}{'12h model':>11}{'12h dil1':>10}{'strict model':>14}"
          f"{'strict dil1':>13}{'wins':>7}")
    for y in years:
        r = [x for x in rows if x["test_year"] == y]
        g = lambda k: np.mean([x[k] for x in r])
        w = sum(x["model_strict"] > x["dil1_strict"] for x in r)
        print(f"{y:<6}{g('model_new'):>11.4f}{g('dil1_new'):>10.4f}"
              f"{g('model_strict'):>14.4f}{g('dil1_strict'):>13.4f}{w:>5}/{len(r)}")
    a = lambda k: np.array([x[k] for x in rows])
    for lbl, m, d in (("12h", "model_new", "dil1_new"), ("strict", "model_strict", "dil1_strict")):
        print(f"\n{lbl:>6}: model {a(m).mean():.4f}  dil1 {a(d).mean():.4f}  "
              f"margin {(a(m) - a(d)).mean():+.4f}  wins {(a(m) > a(d)).sum()}/{len(rows)}  "
              f"Wilcoxon p {wilcoxon(a(m), a(d))[1]:.4g}")
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
