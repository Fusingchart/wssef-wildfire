"""Add LandScan Global 2024 population as channel 15, both aggregation ways.

Population is an extensive quantity (persons per cell). Going from LandScan's
30 arc-second cells to the model's 5 km cells, 'sum' conserves total population
while 'nearest' samples a single sub-cell -- they differ by roughly 25-30x. The
WILDFIRE-FM input contract does not say which was used, so build both and let
the sensitivity decide how much the ambiguity matters.
"""
from __future__ import annotations

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

SRC = "data/statics/landscan-global-2024.tif"
GRID_RES_M = 5000.0


def regrid(method: Resampling, xc, yc) -> np.ndarray:
    dst = np.zeros((len(yc), len(xc)), dtype=np.float64)
    transform = rasterio.transform.from_origin(
        xc[0] - GRID_RES_M / 2, yc[0] + GRID_RES_M / 2, GRID_RES_M, GRID_RES_M
    )
    with rasterio.open(SRC) as ds:
        reproject(
            source=rasterio.band(ds, 1),
            destination=dst,
            src_transform=ds.transform,
            src_crs=ds.crs,
            src_nodata=ds.nodata,
            dst_transform=transform,
            dst_crs="EPSG:5070",
            dst_nodata=0,
            resampling=method,
        )
    dst = np.where(np.isfinite(dst) & (dst > -9000), dst, 0.0)
    return dst.astype(np.float32)


def main(npz_in: str = "out/wa_input_statics_20250719_18z.npz") -> None:
    d = np.load(npz_in)
    xc, yc = d["x"], d["y"]

    variants = {}
    for name, method in [("sum", Resampling.sum), ("nearest", Resampling.nearest),
                         ("average", Resampling.average)]:
        arr = regrid(method, xc, yc)
        variants[name] = arr
        print(f"  {name:<8} total={arr.sum():>13,.0f}  max={arr.max():>9,.0f}  "
              f"mean(nonzero)={arr[arr>0].mean():>8,.1f}  nonzero={100*(arr>0).mean():5.1f}%")

    for name, arr in variants.items():
        ch = d["channels"].copy()
        ch[15] = arr
        # static_valid: fraction of the four static layers valid at each cell
        valid = np.stack([(ch[12] > 0), (ch[12] > 0), np.ones_like(arr, bool),
                          np.ones_like(arr, bool)]).astype(np.float32)
        ch[11] = valid.mean(axis=0)
        out = npz_in.replace("wa_input_statics", f"wa_input_full_{name}")
        np.savez_compressed(out, channels=ch, x=xc, y=yc, lon=d["lon"], lat=d["lat"],
                            statics_present=True, pop_method=name)
        print(f"  wrote {out}")


if __name__ == "__main__":
    main()
