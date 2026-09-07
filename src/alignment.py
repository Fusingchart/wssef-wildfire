"""Physics-anchored input channels: how downwind and how upslope of the fire.

The model already receives wind as raw u/v components and terrain as slope and
aspect. To use them it must independently learn a piece of geometry -- find the
fire front, work out which direction this cell lies relative to it, and compare
that to the wind -- from 3,028 training examples. That is a lot to ask for a
relationship known since Rothermel (1972): fire runs downwind and upslope.

So compute it directly. For every cell, take the unit vector pointing from the
NEAREST BURNING CELL to this cell, and project the wind vector and the uphill
gradient onto it:

    ch 17  wind alignment   = |wind| * cos(angle between wind and fire->cell)
    ch 18  slope alignment  = slope * cos(angle between uphill and fire->cell)

Positive means this cell sits downwind (or upslope) of nearby fire; negative
means the opposite. Both are zero on cells that are already burning, where the
direction is undefined, and zero everywhere if the previous mask is empty.

This is deliberately different from the wind-upweighting ablation that failed.
That failed because only 53 high-wind tiles exist and resampling cannot create
data. A geometric feature needs no extra data -- a calm day teaches the same
relationship as a blow-up.

GRID ORIENTATION. Row index increases southward (row 0 is the northern edge), so
an array offset (di, dj) is (east=dj, north=-di). Getting this backwards silently
teaches the model that fire runs upwind, and nothing in the metrics would say so.

FLIP INVARIANCE. Under a horizontal flip the geometry's east component negates
AND the augmentation negates u10, so their product is unchanged. Same for slope
with aspect_sin. Both channels are therefore invariant under the existing flips
and must be flipped spatially WITHOUT negation -- see SpreadTiles.__getitem__.
"""
from __future__ import annotations

import numpy as np

# source channel indices in the stored 17-channel tile
U10, V10 = 2, 3
PREV_FIRE = 10
SLOPE, ASP_SIN, ASP_COS = 14, 15, 16

N_ALIGN = 2
WIND_ALIGN, SLOPE_ALIGN = 17, 18


def alignment_channels(x: np.ndarray) -> np.ndarray:
    """Return the (2, H, W) alignment channels for one raw 17-channel tile."""
    from scipy.ndimage import distance_transform_edt

    fire = x[PREV_FIRE] > 0.5
    out = np.zeros((N_ALIGN, *fire.shape), dtype=np.float32)
    if not fire.any():
        return out                      # nothing burning yet: no direction exists

    # For every cell, the indices of the nearest burning cell. EDT measures
    # distance to the nearest ZERO, so it is fed the complement of the mask.
    _, (ni, nj) = distance_transform_edt(~fire, return_indices=True)
    ii, jj = np.indices(fire.shape)
    di = (ii - ni).astype(np.float32)   # rows, increasing southward
    dj = (jj - nj).astype(np.float32)   # cols, increasing eastward

    norm = np.hypot(di, dj)
    safe = norm > 0                     # false on burning cells, where di=dj=0
    east = np.zeros_like(di)
    north = np.zeros_like(di)
    east[safe] = dj[safe] / norm[safe]
    north[safe] = -di[safe] / norm[safe]

    # wind: u is eastward, v is northward
    out[0] = east * x[U10] + north * x[V10]

    # aspect points DOWNHILL, so uphill is its negation
    out[1] = x[SLOPE] * (east * (-x[ASP_SIN]) + north * (-x[ASP_COS]))
    return out


def with_alignment(x: np.ndarray) -> np.ndarray:
    """Raw 17-channel tile -> 19 channels."""
    return np.concatenate([x, alignment_channels(x)], axis=0)


def n_channels(align: bool) -> int:
    return 19 if align else 17
