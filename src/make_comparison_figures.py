"""Side-by-side maps: WILDFIRE-FM vs our spread model vs what actually burned.

Washington, 2025 season only, because that is the one season WILDFIRE-FM was
run over (data/preds, 5 km, 6-hourly issue times). Our model's 2025 forecasts
come from the 3-seed ensemble whose test fold was 2025, so the season was never
seen in training. Its threshold (0.5) is the one eval_suite picked on the 2025
fold's VALIDATION season. WILDFIRE-FM is drawn at p >= 0.1, the operating point
used throughout Part 1.

Examples are NOT chosen by how good they look. Rule: among 2025 tiles whose
issue time also has a WILDFIRE-FM prediction, take the one tile per fire with
the most strictly-new fire cells, then the top N fires by that count.

Windows differ slightly: our target is (t, t+12h] at 1 km; WILDFIRE-FM was
scored on t+12h +/- 3h at 5 km. The "actual" panel shows our 1 km target.

usage: make_comparison_figures.py [n=8]
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LightSource, ListedColormap
from matplotlib.patches import Rectangle

sys.path.insert(0, "src")
from region import build_grid
from spread_data import PREV_FIRE_CH, build_input, compute_norm, list_tiles, year_split
from spread_model import SpreadUNet

YEAR = 2025
TAG = "fixaug"
FM_THR = 0.1
OUT = "docs/figures/comparison"

INK, MUTED = "#1B2A3A", "#5C6B7A"
OURS, FMC = "#C1443C", "#1B6CA8"
BURNING, NEW, OLD = "#7A1F1A", "#F28C28", "#B9B2A8"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "text.color": INK, "figure.facecolor": "white", "savefig.facecolor": "white",
})


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def strict(pred, y, burned):
    new = y & ~burned
    return f1(int((pred & new).sum()), int((pred & ~y & ~burned).sum()),
              int((~pred & new).sum()))


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {OUT}/{name}.png")


def fm_on_tile(prob5, origin, g1, g5):
    """Nearest-neighbour WILDFIRE-FM 5 km cells onto a 64x64 1 km tile."""
    x0, y0 = origin
    xs, ys = g1[0][x0:x0 + 64], g1[1][y0:y0 + 64]
    c = np.clip(np.round((xs - g5[0][0]) / 5000).astype(int), 0, prob5.shape[1] - 1)
    r = np.clip(np.round((g5[1][0] - ys) / 5000).astype(int), 0, prob5.shape[0] - 1)
    return prob5[np.ix_(r, c)]


def pick_examples(tiles, n):
    """Top-n fires by strictly-new cells, one tile each. Tracker fires can share
    a footprint (see the 16 Oct audit), so a tile overlapping one already taken
    at the same issue time is skipped rather than shown twice."""
    best = {}
    for f in tiles:
        b = os.path.basename(f)[:-4]
        _, t, fid = b.split("_", 2)
        if not os.path.exists(f"data/preds/{t}.npz"):
            continue
        raw, y, burned = build_input(f)
        k = int(((y > 0.5) & ~(burned > 0.5)).sum())
        if k and k > best.get(fid, (0,))[0]:
            best[fid] = (k, f)
    picked = []
    for _, f in sorted(best.values(), reverse=True):
        t, o = os.path.basename(f).split("_")[1], np.load(f)["origin"]
        if any(t == os.path.basename(g).split("_")[1] and
               (np.abs(o - np.load(g)["origin"]) < 64).all() for g in picked):
            continue
        picked.append(f)
        if len(picked) == n:
            break
    return picked


def ensemble(files, tiles):
    tr, _, _, _ = year_split(tiles, YEAR)
    norm = compute_norm(tr)
    mean = torch.from_numpy(norm["mean"]).view(-1, 1, 1)
    std = torch.from_numpy(norm["std"]).view(-1, 1, 1)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    models = []
    for s in (0, 1, 2):
        m = SpreadUNet(in_ch=17).to(dev)
        m.load_state_dict(torch.load(f"out/folds/spread_test{YEAR}_seed{s}_{TAG}.pt",
                                     map_location=dev))
        models.append(m.eval())
    out = []
    for f in files:
        raw, _, _ = build_input(f)
        x = ((torch.from_numpy(raw)[None] - mean) / std).to(dev)
        with torch.no_grad():
            out.append(np.mean([torch.sigmoid(m(x))[0, 0].cpu().numpy() for m in models], 0))
    return out


def hillshade(elev):
    return LightSource(azdeg=315, altdeg=40).hillshade(elev, vert_exag=0.02, dx=1000, dy=1000)


def outline(ax, mask, color, lw=1.4):
    if mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=lw)


def panel_base(ax, hs, title):
    ax.imshow(hs, cmap="gray", vmin=0, vmax=1.3, alpha=0.55)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=11, loc="left")
    ax.plot([4, 14], [60, 60], color=INK, lw=2)
    ax.text(9, 58.5, "10 km", ha="center", fontsize=8)


def draw_row(axes, ex, compact=False):
    hs, prev, burned, y, fm, ours, thr = (ex[k] for k in
                                          ("hs", "prev", "burned", "y", "fm", "ours", "thr"))
    new = y & ~burned
    probmap = plt.get_cmap("magma_r")

    i = 0
    if not compact:
        ax = axes[i]; i += 1
        panel_base(ax, hs, "Burning at issue time")
        ax.imshow(np.ma.masked_where(~burned, burned), cmap=ListedColormap([OLD]), alpha=0.8)
        ax.imshow(np.ma.masked_where(~prev, prev), cmap=ListedColormap([BURNING]))
        u, v = ex["wind"]
        sp = float(np.hypot(u, v))
        if sp > 0.3:
            ax.annotate("", xy=(52 + 7 * u / sp, 16 - 7 * v / sp), xytext=(52, 16),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=2))
        ax.text(0.97, 0.97, f"wind {sp:.0f} m/s", transform=ax.transAxes, ha="right",
                va="top", fontsize=8, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))

    for prob, name, col, th, sc in ((fm, "WILDFIRE-FM\n(California-trained)", FMC, FM_THR,
                                     ex["f1_fm"]),
                                    (ours, "Our model\n(3-seed ensemble)", OURS, thr,
                                     ex["f1_ours"])):
        ax = axes[i]; i += 1
        panel_base(ax, hs, name)
        im = ax.imshow(np.ma.masked_where(prob < 0.02, prob), cmap=probmap, vmin=0, vmax=1,
                       alpha=0.85)
        outline(ax, prob >= th, col, 1.8)
        outline(ax, new, "#00A6A6", 1.0)
        ax.text(0.98, 0.03, f"new-spread F1 {sc:.2f}", transform=ax.transAxes, ha="right",
                fontsize=9, bbox=dict(fc="white", ec="none", alpha=0.8, pad=2))

    ax = axes[i]
    panel_base(ax, hs, "What actually burned\n(next 12 h, VIIRS)")
    ax.imshow(np.ma.masked_where(~(y & burned), y), cmap=ListedColormap([BURNING]))
    ax.imshow(np.ma.masked_where(~new, new), cmap=ListedColormap([NEW]))
    ax.text(0.98, 0.03, f"{int(new.sum())} new cells", transform=ax.transAxes, ha="right",
            fontsize=9, bbox=dict(fc="white", ec="none", alpha=0.8, pad=2))
    return im


def main(n=8):
    n = int(n)
    tiles = list_tiles()
    test = [t for t in tiles if os.path.basename(t).startswith(f"{YEAR}_")]
    files = pick_examples(test, n)
    probs = ensemble(files, tiles)
    thr = {f["test_year"]: f["ens_thr"]
           for f in json.load(open(f"out/eval_suite_{TAG}.json"))["folds"]}[YEAR]
    g1, g5 = build_grid("WA", 1000.0), build_grid("WA")
    lon1, lat1 = g1[2], g1[3]

    exs = []
    for f, ours in zip(files, probs):
        d = np.load(f)
        raw, y, burned = build_input(f)
        t = os.path.basename(f)[:-4].split("_", 2)[1]       # e.g. 2025-09-17T00
        fmz = np.load(f"data/preds/{t}.npz")
        fm = fm_on_tile(fmz["prob"], d["origin"].tolist(), g1, g5)
        y, burned = y > 0.5, burned > 0.5
        x0, y0 = d["origin"].tolist()
        exs.append(dict(
            file=f, t=t, fire=os.path.basename(f)[:-4].split("_", 2)[2], origin=(x0, y0),
            lon=float(lon1[y0 + 32, x0 + 32]), lat=float(lat1[y0 + 32, x0 + 32]),
            hs=hillshade(raw[13]), prev=raw[PREV_FIRE_CH] > 0.5, burned=burned, y=y,
            fm=fm, ours=ours, thr=thr, wind=(float(raw[2].mean()), float(raw[3].mean())),
            fm_full=fmz["prob"],
            f1_fm=strict(fm >= FM_THR, y, burned), f1_ours=strict(ours >= thr, y, burned),
            f1_dil1=strict(_dil1(raw[PREV_FIRE_CH] > 0.5), y, burned)))

    # one detailed figure per example
    for ex in exs:
        fig, axes = plt.subplots(1, 4, figsize=(15, 4.9), layout="constrained")
        im = draw_row(axes, ex)
        fig.suptitle(f"Fire {ex['fire']} near {ex['lat']:.2f}°N {-ex['lon']:.2f}°W  ·  "
                     f"forecast issued {ex['t'].replace('T', ' ')}:00 UTC",
                     x=0.01, ha="left", fontsize=13)
        _legend(fig, im)
        save(fig, f"fire_{ex['fire']}_{ex['t'][:10]}")

    # gallery
    fig, axes = plt.subplots(len(exs), 3, figsize=(10.5, 3.4 * len(exs)), layout="constrained")
    for row, ex in zip(np.atleast_2d(axes), exs):
        im = draw_row(row, ex, compact=True)
        row[0].set_ylabel(f"fire {ex['fire']}\n{ex['t'][:10]}", fontsize=10)
    fig.suptitle("Washington 2025 — where fire spread next: WILDFIRE-FM vs our model vs reality",
                 x=0.01, ha="left", fontsize=13)
    _legend(fig, im)
    save(fig, "gallery")

    # statewide view for the largest example
    _statewide(exs[0], g5)

    summary = [dict(fire=e["fire"], t=e["t"], lat=round(e["lat"], 3), lon=round(e["lon"], 3),
                    new_cells=int((e["y"] & ~e["burned"]).sum()),
                    f1_wildfire_fm=round(e["f1_fm"], 4), f1_ours=round(e["f1_ours"], 4),
                    f1_dil1=round(e["f1_dil1"], 4)) for e in exs]
    json.dump(dict(year=YEAR, ensemble_thr=thr, fm_thr=FM_THR, examples=summary),
              open(f"{OUT}/examples.json", "w"), indent=1)
    for s in summary:
        print(f"  fire {s['fire']:<5} {s['t']}  new {s['new_cells']:>4}  "
              f"FM {s['f1_wildfire_fm']:.3f}  ours {s['f1_ours']:.3f}  dil1 {s['f1_dil1']:.3f}")


def _dil1(prev):
    from scipy.ndimage import binary_dilation
    return binary_dilation(prev, structure=np.ones((3, 3), bool))


def _legend(fig, im):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Patch(color=BURNING, label="burning / re-detected"),
         Patch(color=NEW, label="new spread (actual)"),
         Line2D([], [], color="#00A6A6", label="new spread outline"),
         Line2D([], [], color=FMC, lw=2, label=f"WILDFIRE-FM p ≥ {FM_THR}"),
         Line2D([], [], color=OURS, lw=2, label="our model, forecast area"),
         Patch(color=OLD, label="burned earlier this season")]
    fig.legend(handles=h, loc="outside lower center", ncol=3, fontsize=9, frameon=False)
    fig.colorbar(im, ax=fig.axes, shrink=0.5, aspect=30, label="forecast probability")


def _statewide(ex, g5):
    fig, ax = plt.subplots(figsize=(11, 6.5))
    p = ex["fm_full"]
    obs = np.load(f"data/preds/{ex['t']}.npz")["obs"] > 0
    im = ax.imshow(p, cmap="magma_r", vmin=0, vmax=1)
    ys, xs = np.nonzero(obs)
    ax.scatter(xs, ys, s=14, c="#00A6A6", edgecolors=INK, linewidths=0.4,
               label="actual fire (next 12 h)")
    x0, y0 = ex["origin"]
    xc1, yc1 = build_grid("WA", 1000.0)[:2]
    c0 = (xc1[x0] - g5[0][0]) / 5000
    r0 = (g5[1][0] - yc1[y0]) / 5000
    ax.add_patch(Rectangle((c0, r0), 64 / 5, 64 / 5, fill=False, ec=OURS, lw=2,
                           label="area our model forecasts (64 km tile)"))
    ax.set_xticks([]); ax.set_yticks([])
    # population is input channel 15 of the WA statics WILDFIRE-FM was run on
    from scipy.stats import spearmanr
    ch = np.load("out/wa_input_full_sum_20250719_18z.npz")["channels"]
    rho = [spearmanr(c.ravel(), p.ravel())[0] if c.std() else np.nan for c in ch]
    top = int(np.nanargmax(rho))
    assert top == 15, f"population is no longer the top-correlated input (got {top})"
    ax.set_title(f"WILDFIRE-FM over all of Washington, issued {ex['t'].replace('T', ' ')}:00 UTC"
                 f"\nIts probability tracks population (Spearman ρ = {rho[15]:.2f}, the "
                 "strongest of its inputs), not the fires", loc="left", fontsize=12)
    fig.colorbar(im, ax=ax, shrink=0.7, label="WILDFIRE-FM probability")
    ax.legend(loc="lower left", fontsize=9)
    save(fig, f"statewide_{ex['t'][:10]}")


if __name__ == "__main__":
    kw = dict(a.lstrip("-").split("=", 1) for a in sys.argv[1:] if "=" in a)
    main(**kw)
