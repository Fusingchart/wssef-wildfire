"""Dump per-fire matched pairs from the FEDS comparison, for the validation figure.

validate_against_feds.py reports only per-season aggregates (recall, median IoU,
median area ratio). The poster needs the underlying pairs so the agreement can
be shown as a scatter against the 1:1 line rather than asserted as three
numbers. Same matching, same cached FEDS records, same tracker parameters --
this only keeps what report() throws away.
"""
from __future__ import annotations

import json
import sys

sys.path.insert(0, "src")
from validate_against_feds import fetch_feds, feds_fires, match, run_tracker


def main(*years):
    years = [int(y) for y in years] or [2018, 2019, 2020, 2021]
    pairs, counts = [], []
    for y in years:
        feds = feds_fires(fetch_feds(y))
        mine = run_tracker(y)
        if not feds or not mine:
            print(f"{y}: skipped (feds={len(feds)}, mine={len(mine)})")
            continue
        matched, _, used_f = match(mine, feds)
        big = {k for k, v in feds.items() if v["area_km2"] >= 1.0}
        for mk, fk, iou in matched:
            pairs.append(dict(year=y, iou=float(iou),
                              mine_km2=float(mine[mk]["area_km2"]),
                              feds_km2=float(feds[fk]["area_km2"]),
                              feds_big=fk in big))
        # n_big is carried so recall can be pooled over fires rather than
        # averaged over seasons -- the two differ because 2019 contributes 17
        # FEDS fires and 2018 contributes 53.
        counts.append(dict(year=y, n_big=len(big),
                           n_big_matched=sum(1 for k in big if k in used_f),
                           n_matched=len(matched)))
        print(f"{y}: {len(matched)} pairs  "
              f"(recall on >=1 km2 {100*counts[-1]['n_big_matched']/max(len(big),1):.1f}%)",
              flush=True)
    json.dump(dict(pairs=pairs, counts=counts), open("out/feds_pairs.json", "w"), indent=1)
    nb = sum(c["n_big"] for c in counts); nbm = sum(c["n_big_matched"] for c in counts)
    print(f"\npooled: {nbm}/{nb} FEDS fires >=1 km2 matched  ({100*nbm/nb:.1f}%)")
    print(f"wrote out/feds_pairs.json  ({len(pairs)} pairs)")


if __name__ == "__main__":
    main(*sys.argv[1:])
