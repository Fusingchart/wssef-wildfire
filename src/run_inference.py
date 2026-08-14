"""Run the released California WILDFIRE-FM checkpoint on a Washington input tensor."""
from __future__ import annotations

import sys

import numpy as np
import torch

sys.path.insert(0, "src")
from modeling_unet import UNetSmallFlex  # noqa: E402

BURDOIN = (45.72, -121.42)  # east of Bingen, Klickitat County


def load_model(ckpt_path: str, device: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = UNetSmallFlex(
        in_ch=16,
        base=cfg["base_channels"],
        dropout=cfg["dropout"],
        norm_type=cfg["norm_type"],
        norm_groups=cfg["norm_groups"],
        use_aux_spatial_head=cfg["use_aux_spatial_head"],
    )
    model.load_state_dict(ck["model"], strict=True)
    return model.eval().to(device), ck


def main(npz_path: str, ckpt_path: str = "data/wildfire_fm_seed42.pt") -> None:
    d = np.load(npz_path)
    ch = d["channels"]
    lon, lat = d["lon"], d["lat"]
    statics_present = bool(d["statics_present"])

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, ck = load_model(ckpt_path, device)

    x = torch.from_numpy(ch).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

    print(f"input  : {npz_path}")
    print(f"statics loaded: {statics_present}")
    print(f"output : {prob.shape}")
    print(f"prob   : min={prob.min():.5f}  median={np.median(prob):.5f}  "
          f"max={prob.max():.5f}  mean={prob.mean():.5f}")
    print()

    for thr in (0.1, 0.3, 0.5, 0.7, 0.9):
        n = int((prob >= thr).sum())
        print(f"  cells p>={thr:<4} : {n:6d}  ({100*n/prob.size:6.2f}% of WA grid"
              f" = {n*25:,} km2)")

    # value at the actual Burdoin Fire location
    dist = (lat - BURDOIN[0]) ** 2 + (lon - BURDOIN[1]) ** 2
    j, i = np.unravel_index(np.argmin(dist), dist.shape)
    print()
    print(f"Burdoin Fire cell (lat {lat[j,i]:.3f}, lon {lon[j,i]:.3f}):")
    print(f"  predicted p = {prob[j,i]:.5f}")
    print(f"  percentile within WA grid = {100*(prob < prob[j,i]).mean():.1f}")

    np.savez_compressed(npz_path.replace("wa_input", "wa_pred"),
                        prob=prob, lon=lon, lat=lat)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 7))
        im = ax.pcolormesh(lon, lat, prob, cmap="inferno", vmin=0, vmax=1, shading="auto")
        ax.plot(*BURDOIN[::-1], marker="*", ms=22, mfc="#38bdf8", mec="white",
                mew=1.5, ls="none", label="Burdoin Fire (18 Jul 2025)")
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        title = "WILDFIRE-FM (California weights) applied to Washington\n"
        title += "19 Jul 2025 18z + 12 h lead"
        if not statics_present:
            title += "   [PLUMBING TEST — 4/16 static channels zeroed]"
        ax.set_title(title, fontsize=11)
        ax.legend(loc="lower left")
        fig.colorbar(im, ax=ax, label="predicted fire occupancy probability")
        fig.tight_layout()
        out_png = npz_path.replace("wa_input", "wa_pred").replace(".npz", ".png")
        fig.savefig(out_png, dpi=140)
        print(f"\nwrote {out_png}")
    except Exception as e:
        print(f"plot skipped: {e}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out/wa_input_20250719_18z.npz")
