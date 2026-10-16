"""A dilation baseline that also knows the overpass schedule.

diurnal_split.py shows the model's pooled margin over dil1 (+0.043 strict) is
larger than its margin within either issue hour (+0.018 at 00 UTC, +0.027 at
12 UTC). Part of the pooled gain is therefore from treating the two pass
pairings differently -- something dil1, which grows every mask by one cell
regardless, cannot do. The fair comparison is a baseline that may also do so.

For each fold, choose a dilation radius in {0, 1, 2, 3} SEPARATELY for 00 and
12 UTC tiles on the validation season (0 = predict no new cells), then score
the test season pooled. Strict new-cell F1, same definition as everywhere else.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.ndimage import binary_dilation

sys.path.insert(0, "src")
from spread_data import PREV_FIRE_CH, hist_path, list_tiles, tile_year, year_split
from diurnal_split import issue_hour

RADII = (0, 1, 2, 3)


def tile_counts(f):
    d = np.load(f)
    prev = d["x"][PREV_FIRE_CH] > 0.5
    tgt = d["y"].astype(bool)
    burned = np.load(hist_path(f))["burned"].astype(bool)
    new = tgt & ~burned
    out = {}
    for k in RADII:
        p = binary_dilation(prev, np.ones((3, 3), bool), iterations=k) if k else prev
        out[k] = np.array([(p & new).sum(), (p & ~tgt & ~burned).sum(), (~p & new).sum()])
    return out


def f1(c):
    tp, fp, fn = c
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def main():
    tiles = list_tiles()
    cache = {f: tile_counts(f) for f in tiles}
    years = sorted({tile_year(t) for t in tiles})
    sumc = lambda fs, k: sum((cache[f][k] for f in fs), np.zeros(3, int))
    rows = []
    for ty in years:
        _, va, te, _ = year_split(tiles, ty)
        pick, total = {}, np.zeros(3, int)
        for h in (0, 12):
            vh = [f for f in va if issue_hour(f) == h]
            th = [f for f in te if issue_hour(f) == h]
            # radius maximising POOLED val F1 given the other hour is unknown:
            # choose each hour's radius to maximise val F1 of that hour's cells
            pick[h] = max(RADII, key=lambda k: f1(sumc(vh, k)))
            total += sumc(th, pick[h])
        rows.append(dict(test_year=ty, r00=pick[0], r12=pick[12],
                         diurnal=f1(total), dil1=f1(sumc(te, 1))))
        print(f"  {ty}: radius 00 UTC={pick[0]} 12 UTC={pick[12]}  "
              f"diurnal-dil {rows[-1]['diurnal']:.4f}  dil1 {rows[-1]['dil1']:.4f}")
    model = json.load(open("out/rescore_strict_fixaug.json"))
    print(f"\n{'year':<6}{'model':>9}{'dil1':>9}{'diurnal':>9}{'model wins vs diurnal':>24}")
    wins = 0
    for r in rows:
        m = [x["model_strict"] for x in model if x["test_year"] == r["test_year"]]
        w = sum(v > r["diurnal"] for v in m); wins += w
        print(f"{r['test_year']:<6}{np.mean(m):>9.4f}{r['dil1']:>9.4f}{r['diurnal']:>9.4f}{w:>21}/3")
    mm = np.mean([x["model_strict"] for x in model])
    print(f"\nmean  model {mm:.4f}  dil1 {np.mean([r['dil1'] for r in rows]):.4f}  "
          f"diurnal-dil {np.mean([r['diurnal'] for r in rows]):.4f}   model wins {wins}/24")
    json.dump(rows, open("out/diurnal_baseline.json", "w"), indent=1)


if __name__ == "__main__":
    main()
