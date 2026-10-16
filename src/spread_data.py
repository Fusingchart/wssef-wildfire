"""Dataset and splits for next-step fire spread.

The split is the part most likely to produce a false result. Tiles from the
same fire at adjacent 12-hour steps share terrain, fuels, and most of the fire
mask -- a random tile split puts step t in train and t+1 in test, and a model
scores brilliantly by memorising. Splits here are strictly by SEASON
(leave-one-year-out), which is what WildfireSpreadTS uses and which makes that
leak impossible.

Normalisation statistics are computed from the training fold only. Computing
them over the whole dataset leaks test distribution into training -- a subtle
inflation that is very hard to detect after the fact.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import torch
from torch.utils.data import Dataset

TILE_DIR = "data/spread_tiles"
HIST_DIR = "data/spread_hist"   # season-to-date burned masks, build_burn_history.py
ARR_DIR = "data/spread_arrival" # Rothermel arrival times, rothermel_baseline.py
ARR_CAP_LOG = np.log10(1 + 6e4)  # cells Rothermel cannot reach within 45 days
PREV_FIRE_CH = 10          # channel index of the previous fire mask
N_CH = 17                  # channels stored on disk

# The two physics-anchored channels (see alignment.py) are DERIVED at load time
# from channels already present, so turning them on needs no dataset rebuild.
# They are computed from RAW values, before normalisation, because they are
# geometric projections of physical quantities.

# Channels that are already 0/1 or bounded and should not be standardised.
NO_NORM = {PREV_FIRE_CH, 15, 16}      # fire mask, aspect sin, aspect cos


def hist_path(tile: str) -> str:
    return os.path.join(HIST_DIR, os.path.basename(tile))


def load_burned(tile: str, prev: np.ndarray) -> np.ndarray:
    """Season-to-date burned mask for a tile; falls back to the 12 h mask."""
    p = hist_path(tile)
    return np.load(p)["burned"].astype(np.float32) if os.path.exists(p) else \
        (prev > 0.5).astype(np.float32)


def arrival_channel(f: str) -> np.ndarray:
    """log10(1 + Rothermel arrival minutes), capped; 0 on burning cells. Log,
    because the operationally relevant range runs from minutes to days."""
    t = np.load(os.path.join(ARR_DIR, os.path.basename(f)))["t"].astype(np.float32)
    return np.minimum(np.log10(1 + np.nan_to_num(t, posinf=6e4)), ARR_CAP_LOG)


def build_input(f: str, align: bool = False, hist: bool = False,
                target_dir: str | None = None, roth: bool = False):
    """Raw input stack for one tile, plus its burned mask.

    hist=True appends the burned mask as the LAST channel (17, or 19 with
    alignment). It is 0/1 and is left unnormalised, like the 12 h mask.
    target_dir replaces the stored (t, t+12h] target with a sidecar target of
    the same name, e.g. data/spread_y24 for same-pass (t+12h, t+24h].
    """
    d = np.load(f)
    raw = d["x"].astype(np.float32)
    burned = load_burned(f, raw[PREV_FIRE_CH])
    if align:
        from alignment import with_alignment
        raw = with_alignment(raw)        # from RAW values, before norm
    if roth:                             # before hist, which stays last
        raw = np.concatenate([raw, arrival_channel(f)[None]], axis=0)
    if hist:
        raw = np.concatenate([raw, burned[None]], axis=0)
    y = np.load(os.path.join(target_dir, os.path.basename(f)))["y"] if target_dir else d["y"]
    return raw, y, burned


def tile_year(path: str) -> int:
    m = re.match(r"(\d{4})_", os.path.basename(path))
    return int(m.group(1)) if m else -1


def list_tiles(tile_dir: str = TILE_DIR) -> list[str]:
    return sorted(glob.glob(f"{tile_dir}/*.npz"))


def year_split(tiles: list[str], test_year: int, val_year: int | None = None):
    """Leave-one-year-out. val_year defaults to the season before test_year."""
    years = sorted({tile_year(t) for t in tiles})
    if val_year is None:
        earlier = [y for y in years if y != test_year]
        val_year = max(earlier) if test_year == min(years) else \
            max([y for y in earlier if y < test_year] or earlier)
    train = [t for t in tiles if tile_year(t) not in (test_year, val_year)]
    val = [t for t in tiles if tile_year(t) == val_year]
    test = [t for t in tiles if tile_year(t) == test_year]
    return train, val, test, val_year


def compute_norm(train_tiles: list[str], max_tiles: int = 800,
                 align: bool = False, hist: bool = False, roth: bool = False) -> dict:
    """Per-channel mean/std from the TRAINING fold only."""
    from alignment import n_channels
    rng = np.random.default_rng(0)
    sel = train_tiles if len(train_tiles) <= max_tiles else \
        list(rng.choice(train_tiles, max_tiles, replace=False))
    nc = n_channels(align) + int(roth) + int(hist)
    s = np.zeros(nc); ss = np.zeros(nc); n = 0
    for f in sel:
        x = build_input(f, align, hist, roth=roth)[0].astype(np.float64)
        s += x.sum(axis=(1, 2))
        ss += (x ** 2).sum(axis=(1, 2))
        n += x.shape[1] * x.shape[2]
    mean = s / n
    var = np.maximum(ss / n - mean ** 2, 1e-8)
    std = np.sqrt(var)
    for c in NO_NORM | ({nc - 1} if hist else set()):
        mean[c], std[c] = 0.0, 1.0
    return dict(mean=mean.astype(np.float32), std=std.astype(np.float32))


class SpreadTiles(Dataset):
    """Yields (x, y, burned). `burned` is the season-to-date mask, used to score
    strictly-new cells; it is fed to the model only when hist=True."""

    def __init__(self, files: list[str], norm: dict, augment: bool = False,
                 align: bool = False, hist: bool = False, target_dir: str | None = None,
                 roth: bool = False):
        self.files = files
        self.roth = roth
        self.target_dir = target_dir
        self.align = align
        self.hist = hist
        self.mean = torch.from_numpy(norm["mean"]).view(-1, 1, 1)
        self.std = torch.from_numpy(norm["std"]).view(-1, 1, 1)
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        raw, y, burned = build_input(self.files[i], self.align, self.hist,
                                     self.target_dir, self.roth)
        x = torch.from_numpy(raw)
        y = torch.from_numpy(y.astype(np.float32))[None]
        b = torch.from_numpy(burned)[None]

        if self.augment:
            # Flips are applied to RAW values, BEFORE normalisation.
            #
            # Negating the NORMALISED value is wrong whenever a channel's mean
            # is non-zero. Washington's fire-season winds are prevailing
            # westerlies, so u10 has mean about +0.9 m/s: negating z=(u-m)/s
            # gives (m-u)/s, but the mirrored world's correct value is (-u-m)/s.
            # Those differ by 2m/s -- 0.70 sigma for u10, 0.48 for v10 -- on
            # every flipped sample, which is half of training. See AUDIT.md
            # finding 12.
            #
            # The alignment channels (17-18) are deliberately NOT negated: a
            # flip negates both the geometry's east component and u10, and the
            # two cancel in the projection. Verified in test_alignment.py.
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[2]); y = torch.flip(y, dims=[2])
                b = torch.flip(b, dims=[2])
                x[2] = -x[2]      # u10 (east-west wind)
                x[15] = -x[15]    # aspect sin (east-west component)
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[1]); y = torch.flip(y, dims=[1])
                b = torch.flip(b, dims=[1])
                x[3] = -x[3]      # v10 (north-south wind)
                x[16] = -x[16]    # aspect cos (north-south component)

        x = (x - self.mean) / self.std
        return x, y, b


def persistence_from_batch(x: torch.Tensor, norm: dict) -> torch.Tensor:
    """Recover the raw previous-fire mask from a normalised batch."""
    return (x[:, PREV_FIRE_CH:PREV_FIRE_CH + 1] > 0.5).float()


def summarise(tiles: list[str]) -> str:
    from collections import Counter
    c = Counter(tile_year(t) for t in tiles)
    return "  ".join(f"{y}:{n}" for y, n in sorted(c.items()))
