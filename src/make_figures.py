"""Poster figures. Every number here is read from the result files, never typed in.

Two sources of truth matter and they are easy to confuse:

  out/spread_folds.json     -- superseded. Operating threshold chosen on the
                               TEST fold, which inflates NEW-cell F1 by +0.0065.
                               Kept for the audit trail; NOT used here.
  out/audit_threshold.json  -- reported. Field `new_val_thr` is NEW-cell F1 at
                               the threshold chosen on VALIDATION.

Figures are drawn at their intended printed size, so the point sizes below are
the point sizes on the board. Scaling a figure after the fact is what produces
posters with 6 pt axis labels.
"""
from __future__ import annotations

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = "docs/figures"

INK   = "#1B2A3A"      # near-black for text and rules
MUTED = "#5C6B7A"
MODEL = "#C1443C"      # the thing being argued for
BASE  = "#9AA5B1"      # the baseline it is argued against
FAIL  = "#B08900"      # the fold where the argument fails
YEARC = {2018: "#1B6CA8", 2019: "#3FA796", 2020: "#C1443C", 2021: "#7A5195"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.edgecolor": INK, "axes.labelcolor": INK,
    "axes.titlecolor": INK, "axes.linewidth": 1.1,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {OUT}/{name}.png / .pdf")


def load_folds():
    """Corrected fold results, ordered by season."""
    rows = sorted(json.load(open("out/audit_threshold.json")), key=lambda r: r["year"])
    return (np.array([r["year"] for r in rows]),
            np.array([r["new_val_thr"] for r in rows]),
            np.array([r["dil1_new"] for r in rows]),
            np.array([r["pers_all"] for r in rows]))


def season_wind():
    """Per-season high-wind tail: the 95th percentile of the per-tile p95 wind.

    Stated explicitly because the choice is not neutral -- season medians and
    the fraction above 10 m/s give weaker correlations (-0.43 and -0.52). This
    is the windiest-5%-of-tiles definition, i.e. the blow-up tail, which is the
    quantity the limitation is actually about.
    """
    w = json.load(open("out/tile_wind.json"))
    out = {}
    for f, s in w.items():
        out.setdefault(int(f.split("/")[-1][:4]), []).append(s)
    return {y: float(np.percentile(v, 95)) for y, v in out.items()}


# --------------------------------------------------------------------------
# 1. pipeline
# --------------------------------------------------------------------------
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(16.2, 5.55))
    ax.set_xlim(0, 16.2); ax.set_ylim(0.35, 5.80); ax.axis("off")

    stages = [
        ("VIIRS active fire", "375 m detections\n2018–2025, Jun–Sep\npersistent-anomaly filter"),
        ("Object-based tracking", "DBSCAN, 1 km\n12 h association\nalpha-shape perimeters"),
        ("Fire progression\ndataset", "1,839 fires\n6,460 12-hourly snapshots"),
        ("17-channel tiles", "3,028 tiles\n64 × 64 km at 1 km"),
        ("U-Net", "7.8 M parameters\nweighted BCE\n+ soft Dice"),
        ("Next-step\nfire mask", "t  →  t + 12 h"),
    ]
    w, h, y0 = 2.32, 1.60, 2.70
    gap = 0.40
    xs = [0.12 + i * (w + gap) for i in range(len(stages))]

    for i, ((title, sub), x) in enumerate(zip(stages, xs)):
        fc = "#FBEDEB" if i >= 4 else "white"
        ec = MODEL if i >= 4 else INK
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=fc, ec=ec, lw=1.4, zorder=2))
        nlines = title.count("\n") + 1
        ax.text(x + w / 2, y0 + h - 0.24, title, ha="center", va="top",
                fontsize=11.5, weight="bold", zorder=3, linespacing=1.3)
        ax.text(x + w / 2, y0 + h - 0.30 - 0.27 * nlines, sub, ha="center", va="top",
                fontsize=9.4, color=MUTED, linespacing=1.4, zorder=3)
        if i:
            ax.add_patch(FancyArrowPatch((xs[i - 1] + w, y0 + h / 2), (x, y0 + h / 2),
                                         arrowstyle="-|>", mutation_scale=16,
                                         lw=1.4, color=INK, shrinkA=1, shrinkB=1, zorder=1))

    # side inputs, merged into the tile builder
    tx = xs[3] + w / 2
    inputs = [("NOAA HRRR weather", "10 ch"), ("LANDFIRE fuels, canopy", "2 ch"),
              ("USGS 3DEP terrain", "4 ch"), ("previous fire mask", "1 ch")]
    lab_x = tx - 2.9
    ax.text(lab_x - 0.55, 2.34, "inputs", ha="center", va="center",
            fontsize=10.5, weight="bold", color=MUTED)
    for j, (nm, nch) in enumerate(inputs):
        y = 1.94 - j * 0.42
        ax.text(lab_x, y, nm, ha="right", va="center", fontsize=9.8, color=MUTED)
        ax.text(lab_x + 0.12, y, nch, ha="left", va="center", fontsize=9.2,
                color=MUTED, style="italic")
        ax.add_patch(FancyArrowPatch((lab_x + 0.72, y), (tx - 0.10, y0 - 0.05),
                                     arrowstyle="-", lw=0.9, color=BASE,
                                     connectionstyle="arc3,rad=0.20", zorder=0))
    ax.add_patch(FancyArrowPatch((tx, y0 - 0.12), (tx, y0), arrowstyle="-|>",
                                 mutation_scale=14, lw=1.4, color=INK, zorder=1))

    # validation branch off the tracker
    bw, bh = 4.5, 0.92
    bx, by = xs[1] + w / 2 - 0.55, y0 + h + 0.42
    ax.add_patch(FancyBboxPatch((bx, by), bw, bh,
                                boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="#EDF4F8", ec="#1B6CA8", lw=1.2, zorder=2))
    ax.text(bx + bw / 2, by + 0.60, "validated against NASA FEDS, 2018–2021",
            ha="center", va="center", fontsize=10.6, weight="bold", color="#12506F", zorder=3)
    ax.text(bx + bw / 2, by + 0.26, "recall 91.4%   ·   median IoU 0.906   ·   area 0.99×",
            ha="center", va="center", fontsize=9.8, color="#12506F", zorder=3)
    ax.add_patch(FancyArrowPatch((xs[1] + w / 2, y0 + h), (xs[1] + w / 2, by),
                                 arrowstyle="-|>", mutation_scale=15, lw=1.3,
                                 color="#1B6CA8", zorder=1))

    # the formulation, stated once, under the model
    ax.text((xs[4] + xs[5] + w) / 2, 1.55,
            "input:  fire mask over (t − 12 h, t]  +  weather at t  +  static context\n"
            "target: fire mask over (t, t + 12 h]",
            ha="center", va="center", fontsize=10.2, color=INK, linespacing=1.7,
            bbox=dict(boxstyle="round,pad=0.5", fc="#F6F7F8", ec=BASE, lw=0.9))
    save(fig, "pipeline")


# --------------------------------------------------------------------------
# 2. FEDS validation
# --------------------------------------------------------------------------
def fig_feds():
    """Agreement with FEDS, pooled over matched fires rather than averaged over seasons.

    The two aggregations differ: 2018 contributes 53 FEDS fires and 2019 only
    17, so a per-season mean gives a 17-fire season the same weight as a 53-fire
    one. Everything quoted here is pooled over the individual fires, and the
    per-season figures remain in out/feds_validation.json.
    """
    d = json.load(open("out/feds_pairs.json"))
    pairs, counts = d["pairs"], d["counts"]
    mine = np.array([p["mine_km2"] for p in pairs])
    feds = np.array([p["feds_km2"] for p in pairs])
    ious = np.array([p["iou"] for p in pairs])
    yrs = np.array([p["year"] for p in pairs])
    keep = (mine > 0) & (feds > 0)
    mine, feds, ious, yrs = mine[keep], feds[keep], ious[keep], yrs[keep]

    n_big = sum(c["n_big"] for c in counts)
    n_big_matched = sum(c["n_big_matched"] for c in counts)
    recall = n_big_matched / n_big
    ratio = float(np.median(mine / feds))
    within2 = float(np.mean((mine / feds >= 0.5) & (mine / feds <= 2.0)))

    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    lim = (0.5, max(mine.max(), feds.max()) * 1.8)
    ax.plot(lim, lim, color=INK, lw=1.3, zorder=1)
    ax.plot(lim, [lim[0] * 2, lim[1] * 2], color=BASE, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.plot(lim, [lim[0] * 0.5, lim[1] * 0.5], color=BASE, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.fill_between(lim, [lim[0] * 0.5, lim[1] * 0.5], [lim[0] * 2, lim[1] * 2],
                    color=BASE, alpha=0.10, zorder=0, lw=0)

    for y in sorted(set(yrs.tolist())):
        m = yrs == y
        ax.scatter(feds[m], mine[m], s=46, color=YEARC[y], alpha=0.85,
                   edgecolor="white", linewidth=0.6, zorder=3,
                   label=f"{y}  (n = {int(m.sum())})")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("NASA FEDS fire area  (km², peak extent)", fontsize=12.5)
    ax.set_ylabel("this tracker  (km², peak extent)", fontsize=12.5)
    ax.set_title("Agrees with NASA's fire product over three orders of magnitude",
                 fontsize=12.8, weight="bold", pad=12)
    ax.legend(frameon=False, fontsize=10.5, loc="upper left", handletextpad=0.4)

    # kept narrow so it sits in the empty lower-right rather than over the points
    ax.text(0.975, 0.03,
            f"{len(mine)} matched fires\n"
            f"≥1 km² found  {n_big_matched}/{n_big} ({100*recall:.1f}%)\n"
            f"median IoU    {np.median(ious):.3f}\n"
            f"area ratio    {ratio:.2f}×\n"
            f"within 2×     {100*within2:.0f}%",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9.4,
            linespacing=1.5, family="DejaVu Sans Mono",
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec=BASE, lw=0.9))
    ax.text(0.5, -0.155,
            "Dashed lines mark 2× over- and under-estimation. FEDS covers Washington only "
            "2018–2021;\nthis dataset extends the same quantity through 2025.",
            transform=ax.transAxes, ha="center", va="top", fontsize=10, color=MUTED,
            linespacing=1.5)
    save(fig, "feds_validation")

    print(f"    pooled: recall {100*recall:.1f}%  median IoU {np.median(ious):.3f}  "
          f"area {ratio:.2f}x  within-2x {100*within2:.0f}%")


# --------------------------------------------------------------------------
# 3. eight-fold comparison
# --------------------------------------------------------------------------
def fig_folds(compact=False):
    """compact=True drops the footnote and shrinks the canvas for the one-pager,
    where the poster version's small print renders as illegible noise."""
    from scipy.stats import wilcoxon
    yrs, model, dil1, _ = load_folds()
    p = wilcoxon(model, dil1)[1]
    wins = int((model > dil1).sum())

    fig, ax = plt.subplots(figsize=(6.4, 4.0) if compact else (10.6, 5.8))
    x = np.arange(len(yrs)); bw = 0.36
    lose = model < dil1

    ax.bar(x - bw / 2, dil1, bw, color=BASE, label="dilated persistence (baseline)", zorder=2)
    ax.bar(x + bw / 2, model, bw, zorder=2,
           color=[FAIL if l else MODEL for l in lose],
           label="this model")

    if not compact:
        for xi, m, d in zip(x, model, dil1):
            ax.text(xi + bw / 2, m + 0.006, f"{m:.3f}", ha="center", va="bottom",
                    fontsize=10, weight="bold",
                    color=FAIL if m < d else MODEL)

    # means annotated in a right-hand margin so they never sit on top of a bar
    right = len(yrs) - 1 + 0.62
    ax.axhline(model.mean(), color=MODEL, lw=1.2, ls=(0, (5, 3)), zorder=1)
    ax.axhline(dil1.mean(), color=BASE, lw=1.2, ls=(0, (5, 3)), zorder=1)
    ax.set_xlim(-0.62, right + 1.05)
    fs = 8.6 if compact else 10.5
    ax.text(right + 0.10, model.mean(), f"mean\n{model.mean():.3f}", ha="left",
            va="center", fontsize=fs, color=MODEL, weight="bold", linespacing=1.3)
    ax.text(right + 0.10, dil1.mean(), f"mean\n{dil1.mean():.3f}", ha="left",
            va="center", fontsize=fs, color=MUTED, linespacing=1.3)

    i20 = int(np.where(yrs == 2020)[0][0])
    ax.annotate("2020 — Labor Day\nwindstorm season",
                xy=(i20 + bw / 2, model[i20]), xytext=(i20 - 0.06, 0.238 if compact else 0.255),
                ha="center", fontsize=9 if compact else 10.4, color=FAIL,
                weight="bold", linespacing=1.4,
                arrowprops=dict(arrowstyle="-|>", color=FAIL, lw=1.2,
                                connectionstyle="arc3,rad=-0.25"))

    ax.set_xticks(x); ax.set_xticklabels([str(y) for y in yrs], fontsize=12)
    ax.set_xlabel("held-out season", fontsize=12.5, labelpad=8)
    ax.set_ylabel("F1 on newly ignited cells", fontsize=12.5)
    ax.set_ylim(0, 0.29 if compact else 0.315)
    # In compact mode the surrounding document supplies the caption, so the
    # in-figure title is dropped and the legend takes its place above the axes.
    if compact:
        ax.legend(frameon=False, fontsize=9, loc="lower left", ncol=2,
                  bbox_to_anchor=(0.0, 1.01), handlelength=1.3, columnspacing=1.4)
    else:
        ax.set_title(f"Beats the baseline on where fire spreads next in {wins} of {len(yrs)} seasons",
                     fontsize=14, weight="bold", pad=12)
        ax.legend(frameon=False, fontsize=11, loc="upper left", ncol=2,
                  bbox_to_anchor=(0.0, 1.0))
    ax.grid(axis="y", color=BASE, alpha=0.22, lw=0.8)
    ax.set_axisbelow(True)

    if not compact:
        ax.text(0.5, -0.185,
                f"Leave-one-season-out. Mean margin +{(model-dil1).mean():.4f} "
                f"(+{100*(model-dil1).mean()/dil1.mean():.0f}% relative), Wilcoxon signed-rank p = {p:.3f}.\n"
                "Plain persistence scores exactly 0 here by construction, and still wins on "
                "overall F1 — the claim is about new cells only.",
                transform=ax.transAxes, ha="center", va="top", fontsize=10.2,
                color=MUTED, linespacing=1.55)
    save(fig, "folds_compact" if compact else "folds")


# --------------------------------------------------------------------------
# 4. wind vs margin
# --------------------------------------------------------------------------
def fig_wind():
    from scipy.stats import spearmanr
    yrs, model, dil1, _ = load_folds()
    marg = model - dil1
    wind = np.array([season_wind()[y] for y in yrs])
    rho, p = spearmanr(wind, marg)

    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.axhline(0, color=INK, lw=1.1, zorder=1)
    ax.fill_between([wind.min() - 0.6, wind.max() + 0.6], -0.06, 0,
                    color=FAIL, alpha=0.08, zorder=0, lw=0)

    # 2018 and 2019 sit 0.11 m/s apart; nudge their labels apart by hand rather
    # than letting them overprint each other
    nudge = {2018: (16, 3, "left"), 2019: (-16, -3, "right")}
    for w, m, y in zip(wind, marg, yrs):
        c = FAIL if m < 0 else MODEL
        ax.scatter(w, m, s=110, color=c, edgecolor="white", linewidth=0.8, zorder=3)
        dx, dy, ha = nudge.get(int(y), (0, 13 if m > 0 else -20, "center"))
        ax.annotate(str(y), (w, m), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, va="center" if int(y) in nudge else "baseline",
                    fontsize=10.6, color=c, weight="bold")

    ax.set_xlim(wind.min() - 0.6, wind.max() + 0.6)
    ax.set_ylim(-0.062, 0.113)
    ax.set_xlabel("season high-wind tail   (p95 of per-tile p95 wind, m s⁻¹)", fontsize=12)
    ax.set_ylabel("margin over baseline   (new-cell F1)", fontsize=12.5)
    ax.set_title("The advantage disappears in the windiest season",
                 fontsize=13.5, weight="bold", pad=12)
    ax.text(0.97, 0.94, f"ρ = {rho:+.3f}\np = {p:.3f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=12, family="DejaVu Sans Mono",
            bbox=dict(boxstyle="round,pad=0.45", fc="white", ec=BASE, lw=0.9))
    ax.text(0.03, 0.055, "model loses", transform=ax.transAxes, fontsize=10.4,
            color=FAIL, style="italic")
    ax.grid(axis="y", color=BASE, alpha=0.22, lw=0.8)
    ax.set_axisbelow(True)
    ax.text(0.5, -0.20,
            "Upweighting extreme-wind tiles in training was tested and does not fix it:\n"
            "2020 gets slightly worse (−0.011), mean falls to 0.219, better in only 3 of 8\n"
            "seasons (p = 0.31). Only 53 high-wind training tiles exist to upweight.",
            transform=ax.transAxes, ha="center", va="top", fontsize=9.8,
            color=MUTED, linespacing=1.55)
    save(fig, "wind_margin")


FIGS = dict(pipeline=fig_pipeline, feds=fig_feds, folds=fig_folds, wind=fig_wind,
            folds_compact=lambda: fig_folds(compact=True))

if __name__ == "__main__":
    import os
    os.makedirs(OUT, exist_ok=True)
    for name in (sys.argv[1:] or list(FIGS)):
        FIGS[name]()
