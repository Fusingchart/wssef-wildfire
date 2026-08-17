"""Terrain channels for the spread model, from USGS 3DEP.

Slope and aspect drive upslope runs, which is a large part of how fire actually
moves, and LANDFIRE's LF2024 folder carries no topography (it doesn't change,
so it lives elsewhere). 3DEP serves elevation with server-side Slope Degrees
and Aspect Degrees raster functions.

Two things worth knowing about what this produces:

* Slope is computed at the *requested* output resolution, so 1 km slope is the
  gradient across a 1 km cell, not hillslope steepness. That is the right
  quantity for a 1 km spread model but it is much gentler than terrain a
  firefighter would describe, and it should not be compared to field slope.

* Aspect is circular. Feeding degrees directly would make 359 deg and 1 deg
  maximally distant when they are adjacent, so it is stored as sin/cos.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.parse

import numpy as np
import rasterio

from region import build_grid

BASE = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"


def export(bb, size, rule: str | None, outdir: str, name: str) -> np.ndarray:
    xmin, ymin, xmax, ymax = bb
    params = {
        "bbox": f"{xmin},{ymin},{xmax},{ymax}",
        "bboxSR": "5070", "imageSR": "5070",
        "size": f"{size[0]},{size[1]}",
        "format": "tiff", "f": "image",
        "interpolation": "RSP_BilinearInterpolation",
    }
    if rule:
        params["renderingRule"] = json.dumps({"rasterFunction": rule})
    url = BASE + "?" + urllib.parse.urlencode(params)
    dst = os.path.join(outdir, f"{name}.tif")
    if not os.path.exists(dst):
        subprocess.run(["curl", "-sf", "--max-time", "300", url, "-o", dst], check=True)
    with rasterio.open(dst) as ds:
        arr = ds.read(1).astype(np.float32)
        nd = ds.nodata
    valid = np.isfinite(arr)
    if nd is not None:
        valid &= arr != nd
    valid &= arr > -9000
    print(f"  {name:<14} valid={100*valid.mean():5.1f}%  "
          f"range=[{arr[valid].min():8.1f}, {arr[valid].max():8.1f}]")
    return np.where(valid, arr, 0.0).astype(np.float32), valid


def main(region: str = "WA", res_m: float = 1000.0) -> None:
    res = float(res_m)
    xc, yc, lon, lat = build_grid(region, res)
    bb = (xc[0] - res/2, yc[-1] - res/2, xc[-1] + res/2, yc[0] + res/2)
    size = (len(xc), len(yc))
    print(f"{region} terrain: {len(yc)} x {len(xc)} @ {res/1000:g} km")

    outdir = f"data/statics/{region}_terrain_{res/1000:g}km"
    os.makedirs(outdir, exist_ok=True)

    elev, v_e = export(bb, size, None, outdir, "elevation")
    slope, v_s = export(bb, size, "Slope Degrees", outdir, "slope_deg")
    aspect, v_a = export(bb, size, "Aspect Degrees", outdir, "aspect_deg")

    # aspect is circular; -1 marks flat cells in 3DEP, which get zero on both
    # components so the model sees "no preferred direction" rather than north
    rad = np.deg2rad(aspect)
    flat = (aspect < 0) | (~v_a)
    asp_sin = np.where(flat, 0.0, np.sin(rad)).astype(np.float32)
    asp_cos = np.where(flat, 0.0, np.cos(rad)).astype(np.float32)
    print(f"  aspect: {100*flat.mean():.1f}% flat/invalid -> zero on both components")

    out = f"out/{region}_terrain_{res/1000:g}km.npz"
    np.savez_compressed(out, elevation=elev, slope_deg=slope,
                        aspect_sin=asp_sin, aspect_cos=asp_cos, x=xc, y=yc)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    sys.path.insert(0, "src")
    main(*(sys.argv[1:] or []))
