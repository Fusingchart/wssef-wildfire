"""Build the 6 static channels (11-15) for any region on its 5 km grid."""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

from region import GRID_RES_M, build_grid

SERVICES = {
    "fuel_fbfm40": dict(ch=12, interp="RSP_NearestNeighbor",
        url="https://lfps.usgs.gov/arcgis/rest/services/Landfire_LF2024/LF2024_FBFM40_CONUS/ImageServer/exportImage"),
    "canopy_cover": dict(ch=13, interp="RSP_BilinearInterpolation",
        url="https://lfps.usgs.gov/arcgis/rest/services/Landfire_LF2024/LF2024_CC_CONUS/ImageServer/exportImage"),
    "housing_density": dict(ch=14, interp="RSP_BilinearInterpolation",
        url="https://imagery.geoplatform.gov/iipp/rest/services/Fire_Aviation/USFS_EDW_RMRS_WRC_HousingUnitDensity/ImageServer/exportImage"),
}
LANDSCAN = "data/statics/landscan-global-2024.tif"


def export(name, spec, bb, size, outdir):
    xmin, ymin, xmax, ymax = bb
    url = spec["url"] + "?" + "&".join([
        f"bbox={xmin},{ymin},{xmax},{ymax}", "bboxSR=5070", "imageSR=5070",
        f"size={size[0]},{size[1]}", f"interpolation={spec['interp']}",
        "format=tiff", "f=image"])
    dst = os.path.join(outdir, f"{name}.tif")
    if not os.path.exists(dst):
        subprocess.run(["curl", "-sf", "--max-time", "300", url, "-o", dst], check=True)
    with rasterio.open(dst) as ds:
        arr = ds.read(1).astype(np.float32)
        nd = ds.nodata
    valid = np.isfinite(arr) & (arr > -9000)
    if nd is not None:
        valid &= arr != nd
    print(f"  ch{spec['ch']:>2} {name:<16} valid={100*valid.mean():5.1f}%  "
          f"range=[{arr[valid].min():.1f}, {arr[valid].max():.1f}]")
    return np.where(valid, arr, 0.0).astype(np.float32), valid


def main(region: str = "CA", res_m: float = None) -> None:
    res = float(res_m) if res_m else GRID_RES_M
    xc, yc, lon, lat = build_grid(region, res)
    bb = (xc[0] - res/2, yc[-1] - res/2,
          xc[-1] + res/2, yc[0] + res/2)
    size = (len(xc), len(yc))
    print(f"{region}: grid {len(yc)} x {len(xc)} @ {res/1000:g} km EPSG:5070")

    outdir = f"data/statics/{region}_{res/1000:g}km"
    os.makedirs(outdir, exist_ok=True)
    ch = np.zeros((16, len(yc), len(xc)), dtype=np.float32)
    valids = []
    for name, spec in SERVICES.items():
        arr, v = export(name, spec, bb, size, outdir)
        ch[spec["ch"]] = arr
        valids.append(v.astype(np.float32))

    # population by sum (extensive quantity)
    dst = np.zeros((len(yc), len(xc)), dtype=np.float64)
    tr = rasterio.transform.from_origin(xc[0]-res/2, yc[0]+res/2, res, res)
    with rasterio.open(LANDSCAN) as ds:
        reproject(source=rasterio.band(ds, 1), destination=dst,
                  src_transform=ds.transform, src_crs=ds.crs, src_nodata=ds.nodata,
                  dst_transform=tr, dst_crs="EPSG:5070", dst_nodata=0,
                  resampling=Resampling.sum)
    ch[15] = np.where(np.isfinite(dst) & (dst > -9000), dst, 0.0).astype(np.float32)
    valids.append(np.ones_like(ch[15]))
    print(f"  ch15 population      total={ch[15].sum():,.0f}  max={ch[15].max():,.0f}")

    ch[10] = 1.0
    ch[11] = np.mean(valids, axis=0)

    out = f"out/{region}_statics_{res/1000:g}km.npz" if res != GRID_RES_M else f"out/{region}_statics.npz"
    np.savez_compressed(out, channels=ch, x=xc, y=yc, lon=lon, lat=lat)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
