"""Check the ellipse arrival-time geometry against hand-computed answers.

One burning cell at the centre, Rothermel head rate 1 m/min (0.001 cells/min),
eccentricity e, head pointing EAST. Then, exactly:
    head, d cells east : T = d / 0.001
    back, d cells west : T = d / (0.001 * (1-e)/(1+e))
    flank, d cells north/south: from the ellipse equation with p = 0
and with the head pointing NORTH, a cell d rows UP (row index decreasing) is the
head. Getting row orientation backwards is the classic error here (see the
GRID ORIENTATION note in alignment.py).
"""
import sys

import numpy as np

sys.path.insert(0, "src")
from rothermel_baseline import arrival_from

N, C, e = 21, 10, 0.6
fire = np.zeros((N, N), bool); fire[C, C] = True
ros = np.full((N, N), 1.0, np.float32)
ecc = np.full((N, N), e, np.float32)
ok = True


def check(name, got, want):
    global ok
    good = abs(got - want) <= 1e-3 * max(1.0, want)
    ok &= good
    print(f"  [{'PASS' if good else 'FAIL'}] {name}: {got:.2f} (expected {want:.2f})")


east = arrival_from(fire, ros, ecc, np.ones_like(ros), np.zeros_like(ros))
back = 0.001 * (1 - e) / (1 + e)
a1 = (0.001 + back) / 2; b1 = a1 * np.sqrt(1 - e ** 2); c1 = a1 - back
check("head 5 east", east[C, C + 5], 5 / 0.001)
check("back 3 west", east[C, C - 3], 3 / back)
# flank: p = 0  ->  c1^2/a1^2 + q^2 s^2 / b1^2 = 1  ->  s = b1 sqrt(1 - c1^2/a1^2) / q
check("flank 4 north", east[C - 4, C], 4 / (b1 * np.sqrt(1 - c1 ** 2 / a1 ** 2)))
check("flank symmetric", east[C - 4, C], east[C + 4, C])
check("fire cell", east[C, C], 0.0)

north = arrival_from(fire, ros, ecc, np.zeros_like(ros), np.ones_like(ros))
check("head pointing north: 5 rows up", north[C - 5, C], 5 / 0.001)
check("head pointing north: 5 rows down is the back", north[C + 5, C], 5 / back)

none = arrival_from(np.zeros((N, N), bool), ros, ecc, np.ones_like(ros), np.zeros_like(ros))
check("no fire -> unreachable", float(np.isinf(none).all()), 1.0)
print("\nALL PASS" if ok else "\nFAILURES")
sys.exit(0 if ok else 1)
