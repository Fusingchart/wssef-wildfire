"""Does the model beat dil1 within each overpass pairing, or only on the mix?

Tiles are issued at 00 or 12 UTC only, and Washington's VIIRS overpasses fall at
~09-10 UTC (night) and ~20-21 UTC (day). So every example pairs opposite passes:

    issue 00 UTC: input holds the DAY pass,   target the NIGHT pass
    issue 12 UTC: input holds the NIGHT pass, target the DAY pass

The night pass detects ~1.7x more fire here, so target/input is 1.45 at 00 UTC
and 0.57 at 12 UTC. HRRR temperature and radiation tell the model which case it
is in. A model could therefore score by learning "grow at 00, shrink at 12" --
a property of the satellite schedule, not of fire. If the margin over dil1
holds WITHIN each issue hour, that explanation is ruled out; if it exists only
in one, the headline is partly the schedule.

Uses the saved three-seed checkpoints. The operating threshold is chosen once
on the full validation season (strict metric), exactly as in rescore_strict.py,
then test tiles are scored separately by issue hour. No retraining.

usage: diurnal_split.py [TAG]     TAG = fixaug (default)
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


def issue_hour(path: str) -> int:
    return int(os.path.basename(path).split("_")[1][-2:])


def main(tag="fixaug"):
    align = tag == "align"
    tiles = list_tiles()
    years = sorted({tile_year(t) for t in tiles})
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    rows = []
    for ty in years:
        tr, va, te, _ = year_split(tiles, ty)
        norm = compute_norm(tr, align=align)
        mk = lambda fs: DataLoader(SpreadTiles(fs, norm, align=align), batch_size=16)
        vl = mk(va)
        parts = {h: mk([f for f in te if issue_hour(f) == h]) for h in (0, 12)}
        for seed in (0, 1, 2):
            ck = f"out/folds/spread_test{ty}_seed{seed}{'_' + tag if tag else ''}.pt"
            if not os.path.exists(ck):
                continue
            m = SpreadUNet(in_ch=n_channels(align)).to(dev)
            m.load_state_dict(torch.load(ck, map_location=dev))
            thr = evaluate(m, vl, dev, select="strict")["best_thr"]
            r = dict(seed=seed, test_year=ty, thr=thr)
            for h, dl in parts.items():
                res = evaluate(m, dl, dev, fixed_thr=thr, select="strict")
                for k in ("model_strict", "dil1_strict", "model_new", "dil1_new"):
                    r[f"{k}_{h:02d}"] = res[k][2]
                r[f"n_{h:02d}"] = len(dl.dataset)
            rows.append(r)
            print(f"  {ty} seed {seed}:  00 UTC {r['model_strict_00']:.4f} vs {r['dil1_strict_00']:.4f}"
                  f"   12 UTC {r['model_strict_12']:.4f} vs {r['dil1_strict_12']:.4f}", flush=True)

    out = f"out/diurnal_split{'_' + tag if tag else ''}.json"
    json.dump(rows, open(out, "w"), indent=1)
    a = lambda k: np.array([r[k] for r in rows])
    for metric in ("strict", "new"):
        print(f"\n{metric} new-cell F1")
        print(f"{'issue':<14}{'n tiles':>9}{'model':>9}{'dil1':>9}{'margin':>9}{'wins':>8}{'p':>9}")
        for h, lbl in ((0, "00 UTC day>ngt"), (12, "12 UTC ngt>day")):
            m, d = a(f"model_{metric}_{h:02d}"), a(f"dil1_{metric}_{h:02d}")
            n = sum(r[f"n_{h:02d}"] for r in rows) // 3
            print(f"{lbl:<14}{n:>9}{m.mean():>9.4f}{d.mean():>9.4f}{(m - d).mean():>+9.4f}"
                  f"{int((m > d).sum()):>5}/{len(m)}{wilcoxon(m, d)[1]:>9.4f}")
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
