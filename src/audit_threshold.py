"""Re-score folds with the operating threshold chosen on VALIDATION, not test."""
from __future__ import annotations
import json, sys
import numpy as np, torch
from torch.utils.data import DataLoader
sys.path.insert(0, "src")
from spread_data import SpreadTiles, compute_norm, list_tiles, year_split, PREV_FIRE_CH
from spread_model import SpreadUNet
from train_spread import counts, prf, dilate

THRS = (0.1, 0.3, 0.5, 0.7)

@torch.no_grad()
def tally(model, loader, dev):
    acc = {th: (dict(tp=0,fp=0,fn=0), dict(tp=0,fp=0,fn=0)) for th in THRS}
    base = {n: (dict(tp=0,fp=0,fn=0), dict(tp=0,fp=0,fn=0)) for n in ("pers","dil1","dil2")}
    for x, y, *_ in loader:
        x, y = x.to(dev), y.to(dev)
        prev = (x[:, PREV_FIRE_CH:PREV_FIRE_CH+1] > 0.5).float()
        prob = torch.sigmoid(model(x))
        for th in THRS:
            a, n = counts((prob >= th).float(), y, prev)
            for k in a: acc[th][0][k]+=a[k]; acc[th][1][k]+=n[k]
        for nm, pred in (("pers",prev),("dil1",dilate(prev,1)),("dil2",dilate(prev,2))):
            a, n = counts(pred, y, prev)
            for k in a: base[nm][0][k]+=a[k]; base[nm][1][k]+=n[k]
    return acc, base

def main(tag=""):
    tiles = list_tiles()
    years = sorted({int(t.split("/")[-1][:4]) for t in tiles})
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    rows=[]
    for ty in years:
        tr, va, te, vy = year_split(tiles, ty)
        norm = compute_norm(tr)
        m = SpreadUNet().to(dev)
        m.load_state_dict(torch.load(f"out/folds/spread_test{ty}{tag}.pt"))
        m.eval()
        vacc, _ = tally(m, DataLoader(SpreadTiles(va, norm), batch_size=16), dev)
        thr_val = max(THRS, key=lambda th: prf(vacc[th][1])[2])
        tacc, tbase = tally(m, DataLoader(SpreadTiles(te, norm), batch_size=16), dev)
        thr_test = max(THRS, key=lambda th: prf(tacc[th][1])[2])
        rows.append(dict(year=ty, thr_val=thr_val, thr_test=thr_test,
                         new_val_thr=prf(tacc[thr_val][1])[2],
                         new_test_thr=prf(tacc[thr_test][1])[2],
                         all_val_thr=prf(tacc[thr_val][0])[2],
                         dil1_new=prf(tbase["dil1"][1])[2],
                         pers_all=prf(tbase["pers"][0])[2]))
        r=rows[-1]
        print(f"  {ty}  thr val={thr_val} test={thr_test}"
              f"   NEW-F1 val-thr {r['new_val_thr']:.4f}  test-thr {r['new_test_thr']:.4f}"
              f"   inflation {r['new_test_thr']-r['new_val_thr']:+.4f}", flush=True)
    v=np.array([r["new_val_thr"] for r in rows]); t=np.array([r["new_test_thr"] for r in rows])
    d=np.array([r["dil1_new"] for r in rows])
    print(f"\n  mean NEW-F1  honest(val-thr) {v.mean():.4f}   leaky(test-thr) {t.mean():.4f}"
          f"   inflation {t.mean()-v.mean():+.4f}")
    print(f"  beats dilate1:  honest {int((v>d).sum())}/8   leaky {int((t>d).sum())}/8")
    from scipy.stats import wilcoxon
    print(f"  Wilcoxon vs dilate1, honest: p = {wilcoxon(v,d)[1]:.4f}")
    print(f"  thresholds differ on {sum(1 for r in rows if r['thr_val']!=r['thr_test'])}/8 folds")
    json.dump(rows, open(f"out/audit_threshold{tag}.json","w"), indent=2)

if __name__ == "__main__":
    main(*sys.argv[1:])
