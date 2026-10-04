"""Export per-fire backtest sequences for the web viewer.

The honesty constraint that shapes this file: a fire from season Y is predicted
ONLY by the checkpoint whose test fold was Y. That model never saw season Y in
training, so what the viewer shows is a genuine held-out forecast rather than a
model recalling something it was fitted on. Mixing that up would make the whole
demo worthless, so the checkpoint is selected by year and never by convenience.

The operating threshold likewise comes from each fold's VALIDATION season, read
back from the sweep results -- not re-tuned here, and not a round number chosen
to look good.

Output is one JSON per fire plus a catalogue. Masks ship as lists of lit cell
indices and the probability field as index/value pairs above a floor, which is
far smaller than dense 64x64 arrays for fields that are mostly empty.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "src")
from spread_data import PREV_FIRE_CH, compute_norm, list_tiles, year_split
from spread_model import SpreadUNet

MIN_TILES = 12          # enough steps to be worth animating
PROB_FLOOR = 0.02       # below this the model is saying "no", and it is noise
OUT_DIR = "web/data"


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return dict(p=round(p, 4), r=round(r, 4),
                f1=round(2 * p * r / (p + r), 4) if p + r else 0.0)


def score_new(pred, truth, prev):
    """Precision/recall/F1 restricted to cells that were not already burning."""
    new = truth & ~prev
    return prf(int((pred & new).sum()),
               int((pred & ~truth & ~prev).sum()),
               int((~pred & new).sum()))


def main(tag="fixaug", seed=0, align=False, limit=30):
    seed, limit, align = int(seed), int(limit), bool(align)
    tiles = list_tiles()
    groups = defaultdict(list)
    for t in tiles:
        m = re.match(r"(\d{4})_(.+)_(\d+)\.npz$", os.path.basename(t))
        groups[(int(m.group(1)), int(m.group(3)))].append(t)

    picked = sorted([(k, sorted(v)) for k, v in groups.items() if len(v) >= MIN_TILES],
                    key=lambda kv: -len(kv[1]))[:limit]
    print(f"{len(groups)} fires total; exporting {len(picked)} with >= {MIN_TILES} tiles")

    thr_by_year = {r["test_year"]: r["best_thr"]
                   for r in json.load(open(f"out/seed_replication_{tag}.json"))
                   if r["seed"] == seed}

    from region import build_grid
    _, _, lon, lat = build_grid("WA", 1000.0)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    os.makedirs(OUT_DIR, exist_ok=True)

    by_year = defaultdict(list)
    for (y, fid), ts in picked:
        by_year[y].append((fid, ts))

    catalogue = []
    for year in sorted(by_year):
        # one model and one normalisation per season -- both tied to the fold
        # that held this season out
        tr, _, _, _ = year_split(tiles, year)
        norm = compute_norm(tr, align=align)
        mean = torch.from_numpy(norm["mean"]).view(-1, 1, 1)
        std = torch.from_numpy(norm["std"]).view(-1, 1, 1)
        ckpt = f"out/folds/spread_test{year}_seed{seed}_{tag}.pt"
        model = SpreadUNet(in_ch=19 if align else 17).to(dev)
        model.load_state_dict(torch.load(ckpt, map_location=dev))
        model.eval()
        thr = thr_by_year[year]
        print(f"\n{year}: checkpoint {os.path.basename(ckpt)}  threshold {thr}")

        for fid, ts in by_year[year]:
            steps, agg_m, agg_b = [], [0, 0, 0], [0, 0, 0]
            origin = None
            for path in ts:
                d = np.load(path)
                raw = d["x"].astype(np.float32)
                origin = d["origin"].tolist()
                truth = torch.from_numpy(d["y"].astype(np.float32))[None, None]
                x = torch.from_numpy(raw)[None]
                if align:
                    from alignment import with_alignment
                    x = torch.from_numpy(with_alignment(raw))[None]
                xn = ((x - mean) / std).to(dev)
                with torch.no_grad():
                    prob = torch.sigmoid(model(xn)).cpu()

                prev = (x[:, PREV_FIRE_CH:PREV_FIRE_CH + 1] > 0.5)
                pred = prob >= thr
                base = (F.max_pool2d(prev.float(), 3, 1, 1) > 0.5)
                tru = truth > 0.5

                p2, t2, pr2, b2 = (a[0, 0].numpy() for a in (pred, tru, prev, base))
                probs = prob[0, 0].numpy()
                keep = probs >= PROB_FLOOR
                m_sc, b_sc = score_new(p2, t2, pr2), score_new(b2, t2, pr2)
                new = t2 & ~pr2
                for acc, pm in ((agg_m, p2), (agg_b, b2)):
                    acc[0] += int((pm & new).sum())
                    acc[1] += int((pm & ~t2 & ~pr2).sum())
                    acc[2] += int((~pm & new).sum())

                u, v = raw[2].mean(), raw[3].mean()
                steps.append(dict(
                    t=str(d["t"]),
                    prev=np.flatnonzero(pr2).tolist(),
                    truth=np.flatnonzero(t2).tolist(),
                    new=np.flatnonzero(new).tolist(),
                    pi=np.flatnonzero(keep).tolist(),
                    pv=(probs[keep] * 255).astype(np.uint8).tolist(),
                    base=np.flatnonzero(b2).tolist(),
                    wind=[round(float(u), 2), round(float(v), 2)],
                    m=m_sc, b=b_sc))

            x0, y0 = origin
            rec = dict(year=year, fire=fid, steps=len(steps), thr=thr,
                       checkpoint=os.path.basename(ckpt), align=align,
                       bbox=[round(float(lon[y0 + 63, x0]), 3), round(float(lat[y0 + 63, x0]), 3),
                             round(float(lon[y0, x0 + 63]), 3), round(float(lat[y0, x0 + 63]), 3)],
                       model=prf(*agg_m), baseline=prf(*agg_b))
            json.dump(dict(**rec, frames=steps),
                      open(f"{OUT_DIR}/fire_{year}_{fid}.json", "w"))
            catalogue.append(rec)
            print(f"   fire {fid:<5} {len(steps):>3} steps   "
                  f"model F1 {rec['model']['f1']:.3f}  baseline {rec['baseline']['f1']:.3f}")

    catalogue.sort(key=lambda r: (-r["steps"], r["year"]))
    json.dump(dict(config=tag, seed=seed, align=align, fires=catalogue),
              open(f"{OUT_DIR}/catalogue.json", "w"), indent=1)
    mb = sum(os.path.getsize(f) for f in glob.glob(f"{OUT_DIR}/*.json")) / 1e6
    print(f"\n{len(catalogue)} fires -> {OUT_DIR}  ({mb:.1f} MB)")
    w = sum(1 for r in catalogue if r["model"]["f1"] > r["baseline"]["f1"])
    print(f"model beats baseline on {w}/{len(catalogue)} exported fires")


if __name__ == "__main__":
    kw = dict(a.lstrip("-").split("=", 1) for a in sys.argv[1:] if "=" in a)
    main(**kw)
