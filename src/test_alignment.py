"""Sign-convention tests for the alignment channels.

These exist because a swapped east/north or a dropped minus sign would teach the
model that fire runs upwind, and NOTHING in the training metrics would reveal it
-- the loss would fall, the folds would score, and the result would be wrong.
Synthetic tiles with known geometry are the only way to catch it.
"""
from __future__ import annotations
import sys
import numpy as np
sys.path.insert(0, "src")
from alignment import (ASP_COS, ASP_SIN, PREV_FIRE, SLOPE, U10, V10,
                       alignment_channels)

N = 21
MID = N // 2


def blank():
    x = np.zeros((17, N, N), dtype=np.float32)
    x[PREV_FIRE, MID, MID] = 1.0          # single burning cell at the centre
    return x


def check(name, got, want):
    ok = "PASS" if got == want else "FAIL"
    print(f"  [{ok}] {name}: {got}")
    return got == want


ok = True
print("wind, blowing due EAST (u=+10) -- cells east of the fire are downwind")
x = blank(); x[U10] = 10.0
a = alignment_channels(x)[0]
ok &= check("east of fire is positive", round(float(a[MID, MID + 5]), 2), 10.0)
ok &= check("west of fire is negative", round(float(a[MID, MID - 5]), 2), -10.0)
ok &= check("due north of fire is zero", round(float(a[MID - 5, MID]), 2), 0.0)

print("\nwind, blowing due NORTH (v=+10)")
x = blank(); x[V10] = 10.0
a = alignment_channels(x)[0]
ok &= check("north of fire (row-5) is positive", round(float(a[MID - 5, MID]), 2), 10.0)
ok &= check("south of fire (row+5) is negative", round(float(a[MID + 5, MID]), 2), -10.0)

print("\nslope: aspect 90deg faces EAST, so downhill is east and UPHILL IS WEST")
x = blank(); x[SLOPE] = 20.0; x[ASP_SIN] = 1.0; x[ASP_COS] = 0.0
a = alignment_channels(x)[1]
ok &= check("west of fire is upslope, positive", round(float(a[MID, MID - 5]), 2), 20.0)
ok &= check("east of fire is downslope, negative", round(float(a[MID, MID + 5]), 2), -20.0)

print("\nslope: aspect 0deg faces NORTH, so uphill is SOUTH")
x = blank(); x[SLOPE] = 20.0; x[ASP_SIN] = 0.0; x[ASP_COS] = 1.0
a = alignment_channels(x)[1]
ok &= check("south of fire (row+5) is upslope, positive", round(float(a[MID + 5, MID]), 2), 20.0)

print("\nedge cases")
x = np.zeros((17, N, N), dtype=np.float32); x[U10] = 10.0
ok &= check("empty fire mask gives all zeros", float(np.abs(alignment_channels(x)).max()), 0.0)
x = blank(); x[U10] = 10.0
ok &= check("burning cell itself is zero", float(alignment_channels(x)[0, MID, MID]), 0.0)

print("\nflip invariance -- the augmentation negates u10, geometry negates too")
x = blank(); x[U10] = 7.0; x[V10] = -3.0
a = alignment_channels(x)[0]
xf = x[:, :, ::-1].copy(); xf[U10] *= -1              # what SpreadTiles does
af = alignment_channels(xf)[0]
ok &= check("h-flip matches mirrored original",
            bool(np.allclose(af, a[:, ::-1], atol=1e-5)), True)
xf = x[:, ::-1, :].copy(); xf[V10] *= -1
af = alignment_channels(xf)[0]
ok &= check("v-flip matches mirrored original",
            bool(np.allclose(af, a[::-1, :], atol=1e-5)), True)

print("\n" + ("ALL PASS" if ok else "FAILURES ABOVE"))
sys.exit(0 if ok else 1)
