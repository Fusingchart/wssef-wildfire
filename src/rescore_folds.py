"""Re-score saved fold checkpoints against all baselines. No retraining."""
from __future__ import annotations
import json, sys
import numpy as np, torch
from torch.utils.data import DataLoader
sys.path.insert(0, "src")
from spread_data import SpreadTiles, compute_norm, list_tiles, year_split
from spread_model import SpreadUNet
from train_spread import evaluate

def main():
    tiles = list_tiles()
    years = sorted({int(t.split("/")[-1][:4]) for t in tiles})
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out = []
    for ty in years:
        tr, va, te, vy = year_split(tiles, ty)
        norm = compute_norm(tr)
        m = SpreadUNet().to(dev)
        m.load_state_dict(torch.load(f"out/folds/spread_test{ty}.pt"))
        res = evaluate(m, DataLoader(SpreadTiles(te, norm), batch_size=16), dev)
        out.append(dict(test_year=ty, val_year=vy, n_test=len(te),
                        best_thr=res["best_thr"],
                        **{k: list(res[k]) for k in
                           ("model_all", "model_new", "pers_all", "pers_new",
                            "dil1_all", "dil1_new", "dil2_all", "dil2_new")}))
        r = out[-1]
        print(f"  {ty}  n={len(te):4d}  model NEW-F1 {r['model_new'][2]:.4f}"
              f"  dil1 NEW-F1 {r['dil1_new'][2]:.4f}"
              f"  model all {r['model_all'][2]:.4f}  persist all {r['pers_all'][2]:.4f}",
              flush=True)
    json.dump(out, open("out/spread_folds.json", "w"), indent=2)

    print("\n--- across 8 folds ---")
    for k, lbl in (("model_new", "model   NEW-cell F1"),
                   ("dil1_new", "dilate1 NEW-cell F1"),
                   ("dil2_new", "dilate2 NEW-cell F1"),
                   ("model_all", "model   overall F1"),
                   ("pers_all", "persist overall F1")):
        v = [r[k][2] for r in out]
        print(f"  {lbl:<22} mean {np.mean(v):.4f}  median {np.median(v):.4f}"
              f"  min {np.min(v):.4f}  max {np.max(v):.4f}")
    wins = sum(1 for r in out if r["model_new"][2] > r["dil1_new"][2])
    print(f"\n  model beats dilate1 on NEW-cell F1 in {wins}/{len(out)} folds")
    d = [r["model_new"][2] - r["dil1_new"][2] for r in out]
    print(f"  mean margin {np.mean(d):+.4f}   min {np.min(d):+.4f}   max {np.max(d):+.4f}")
    from scipy.stats import wilcoxon
    try:
        print(f"  Wilcoxon signed-rank p = {wilcoxon([r['model_new'][2] for r in out], [r['dil1_new'][2] for r in out])[1]:.5f}")
    except Exception as e:
        print(f"  Wilcoxon: {e}")

if __name__ == "__main__":
    main()
