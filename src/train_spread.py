"""Train the spread model with leave-one-year-out folds, scored against persistence.

Persistence -- copy the previous fire mask forward -- already captures ~56% of
the next-step target, so overall F1 is dominated by what persistence gets for
free. Every metric here is therefore reported twice: over all target cells, and
over NEWLY IGNITED cells only (in target, not in the previous mask). The second
is where skill actually lives.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, "src")
from spread_data import (PREV_FIRE_CH, SpreadTiles, compute_norm, list_tiles,
                         summarise, year_split)
from spread_model import SpreadLoss, SpreadUNet


def counts(pred_b, targ_b, prev_b, burned_b=None):
    """TP/FP/FN over all cells, over cells new relative to the 12 h mask, and
    (if burned_b is given) over STRICTLY new cells -- never detected earlier in
    the season. The 12 h definition counts re-detections of cells that burned
    before the input window as spread; see build_burn_history.py."""
    p, t, pr = pred_b.bool(), targ_b.bool(), prev_b.bool()
    allc = dict(tp=(p & t).sum().item(), fp=(p & ~t).sum().item(),
                fn=(~p & t).sum().item())

    def restricted(old):
        new = t & ~old
        return dict(tp=(p & new).sum().item(), fp=(p & ~t & ~old).sum().item(),
                    fn=(~p & new).sum().item())

    out = (allc, restricted(pr))
    if burned_b is not None:
        out += (restricted(burned_b.bool()),)
    return out


def prf(c):
    pr = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    rc = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def dilate(t, k):
    return (F.max_pool2d(t, 2 * k + 1, stride=1, padding=k) > 0.5).float()


THRESHOLDS = (0.1, 0.3, 0.5, 0.7)
KEYS = ("all", "new", "strict")


@torch.no_grad()
def evaluate(model, loader, dev, thresholds=THRESHOLDS, fixed_thr=None, select="new"):
    """Score the model and three baselines.

    Plain persistence scores exactly 0 on newly-ignited cells by construction --
    it copies the previous mask and so can never predict a cell that was not
    already burning. Beating it there is trivially true for anything, so the
    honest baseline for spread is DILATED persistence: the previous mask grown
    by one or two cells, i.e. "fire spreads to its neighbours".
    """
    model.eval()
    zero = lambda: tuple(dict(tp=0, fp=0, fn=0) for _ in KEYS)
    acc = {th: zero() for th in thresholds}
    base = {n: zero() for n in ("pers", "dil1", "dil2")}

    def add(into, got):
        for slot, c in zip(into, got):
            for k in c:
                slot[k] += c[k]

    for x, y, b in loader:
        x, y, b = x.to(dev), y.to(dev), b.to(dev)
        prev = (x[:, PREV_FIRE_CH:PREV_FIRE_CH + 1] > 0.5).float()
        prob = torch.sigmoid(model(x))
        for th in thresholds:
            add(acc[th], counts((prob >= th).float(), y, prev, b))
        for nm, pred in (("pers", prev), ("dil1", dilate(prev, 1)), ("dil2", dilate(prev, 2))):
            add(base[nm], counts(pred, y, prev, b))
    si = KEYS.index(select)
    best = fixed_thr if fixed_thr is not None else \
        max(thresholds, key=lambda th: prf(acc[th][si])[2])   # select on chosen new-cell F1
    # NOTE: when this is called on the TEST loader, `best` is chosen on test
    # data -- threshold tuning on the reported set. run_fold now passes an
    # externally chosen threshold via `fixed_thr` for test scoring. See
    # docs/AUDIT.md finding 1.
    res = dict(best_thr=best, by_thr={th: prf(acc[th][si])[2] for th in thresholds})
    for i, k in enumerate(KEYS):
        res[f"model_{k}"] = prf(acc[best][i])
        for nm in base:
            res[f"{nm}_{k}"] = prf(base[nm][i])
    return res


def wind_weights(train_f, wmax):
    """Sampling weights that favour high-wind tiles.

    Thresholds come from the TRAINING fold only -- deriving them over all tiles
    would leak the test season's wind distribution into training.
    """
    import json as _json
    stats = _json.load(open("out/tile_wind.json"))
    v = np.array([stats.get(f, 0.0) for f in train_f])
    lo, hi = np.percentile(v, 50), np.percentile(v, 95)
    if hi <= lo:
        return None, (lo, hi, 0)
    w = 1.0 + (wmax - 1.0) * np.clip((v - lo) / (hi - lo), 0, 1)
    return w, (lo, hi, int((v > 10).sum()))


def run_fold(test_year, tiles, dev, epochs=25, bs=16, lr=3e-4, out_dir="out/folds",
             wind_wmax=1.0, tag="", seed=0, align=False, hist=False, select="new",
             target_dir=None, roth=False):
    # Seed everything that touches model init, shuffling, and augmentation.
    # Results reported before 17 Aug 2026 were run WITHOUT this and are
    # therefore single-draw and not exactly reproducible.
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_f, val_f, test_f, val_year = year_split(tiles, test_year)
    if not train_f or not test_f:
        print(f"  {test_year}: insufficient data"); return None
    norm = compute_norm(train_f, align=align, hist=hist, roth=roth)

    sampler = None
    if wind_wmax > 1.0:
        from torch.utils.data import WeightedRandomSampler
        w, (lo, hi, nhi) = wind_weights(train_f, wind_wmax)
        if w is not None:
            sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                            num_samples=len(train_f), replacement=True)
            print(f"    wind sampling: lo={lo:.1f} hi={hi:.1f} m/s, "
                  f"wmax={wind_wmax}, {nhi} tiles >10 m/s in train", flush=True)

    dl = lambda fs, sh, aug: DataLoader(SpreadTiles(fs, norm, augment=aug, align=align, hist=hist,
                                                                    target_dir=target_dir, roth=roth),
                                        batch_size=bs, shuffle=sh, num_workers=0)
    tr = DataLoader(SpreadTiles(train_f, norm, augment=True, align=align, hist=hist,
                                target_dir=target_dir, roth=roth), batch_size=bs,
                    sampler=sampler, shuffle=(sampler is None), num_workers=0)
    va, te = dl(val_f, False, False), dl(test_f, False, False)

    from alignment import n_channels
    model = SpreadUNet(in_ch=n_channels(align) + int(roth) + int(hist)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = SpreadLoss()

    best_val, best_state, patience = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, y, _ in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        sched.step()
        v = evaluate(model, va, dev, select=select)
        score = v[f"model_{select}"][2]    # select on new-cell F1, not overall
        if score > best_val:
            best_val, patience = score, 0
            best_state = {k: v_.detach().cpu().clone() for k, v_ in model.state_dict().items()}
        else:
            patience += 1
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"    ep {ep:2d}  loss {tot/max(len(tr),1):.4f}  "
                  f"val new-F1 {score:.4f}  (best {best_val:.4f})", flush=True)
        if patience >= 8:
            print(f"    early stop at epoch {ep}"); break

    model.load_state_dict(best_state)
    # Choose the operating threshold on VALIDATION, then apply it to test.
    vres = evaluate(model, va, dev, select=select)
    res = evaluate(model, te, dev, fixed_thr=vres["best_thr"], select=select)
    os.makedirs(out_dir, exist_ok=True)
    torch.save(best_state, f"{out_dir}/spread_test{test_year}{tag}.pt")

    print(f"  === test {test_year} (val {val_year}) ===")
    print(f"    {'':<12}{'precision':>11}{'recall':>9}{'F1':>9}")
    for lbl, k in (("model all", "model_all"), ("persist all", "pers_all"),
                   ("dilate1 all", "dil1_all"),
                   ("model NEW", "model_new"), ("persist NEW", "pers_new"),
                   ("dilate1 NEW", "dil1_new"), ("dilate2 NEW", "dil2_new"),
                   ("model STRICT", "model_strict"), ("dilate1 STR", "dil1_strict")):
        p, r, f = res[k]
        print(f"    {lbl:<12}{p:>11.4f}{r:>9.4f}{f:>9.4f}")
    return dict(test_year=test_year, val_year=val_year,
                n_train=len(train_f), n_test=len(test_f),
                **{f"{m}_{k}": list(res[f"{m}_{k}"])
                   for m in ("model", "pers", "dil1", "dil2") for k in KEYS},
                best_thr=res["best_thr"], select=select, hist=hist,
                target=target_dir or "12h", roth=roth)


def main(*args):
    args = list(args)
    wind_wmax, tag, results, align = 1.0, "", "out/spread_folds.json", False
    if args and args[0] == "--align":
        args.pop(0); align = True; tag = "_align"
        results = "out/spread_folds_align.json"
    if args and args[0].startswith("--wind="):
        wind_wmax = float(args.pop(0).split("=")[1])
        tag = f"_wind{wind_wmax:g}"
        results = f"out/spread_folds_wind{wind_wmax:g}.json"
    years = args
    tiles = list_tiles()
    if not tiles:
        raise SystemExit("no tiles yet")
    all_years = sorted({int(os.path.basename(t)[:4]) for t in tiles})
    years = [int(y) for y in years] or all_years
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"{len(tiles):,} tiles  |  {summarise(tiles)}\n device {dev}\n")

    out = []
    for ty in years:
        t0 = time.time()
        r = run_fold(ty, tiles, dev, wind_wmax=wind_wmax, tag=tag, align=align)
        if r:
            r["minutes"] = round((time.time() - t0) / 60, 1)
            out.append(r)
            json.dump(out, open(results, "w"), indent=2)
    if out:
        print("\n--- across folds ---")
        for k, lbl in (("model_new", "model   NEW-cell F1"),
                       ("dil1_new", "dilate1 NEW-cell F1"),
                       ("dil2_new", "dilate2 NEW-cell F1"),
                       ("model_all", "model   overall F1"),
                       ("pers_all", "persist overall F1"),
                       ("dil1_all", "dilate1 overall F1")):
            v = [r[k][2] for r in out]
            print(f"  {lbl:<22} mean {np.mean(v):.4f}  median {np.median(v):.4f}"
                  f"  min {np.min(v):.4f}  max {np.max(v):.4f}")
        wins = sum(1 for r in out if r["model_new"][2] > r["dil1_new"][2])
        print(f"\n  model beats dilate1 on NEW-cell F1 in {wins}/{len(out)} folds")


if __name__ == "__main__":
    main(*sys.argv[1:])
