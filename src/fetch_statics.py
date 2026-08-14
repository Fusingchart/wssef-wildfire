"""Fetch the ungated static channels for the WILDFIRE-FM input contract.

Channels 12-15 are fuel_fbfm40, canopy_cover, housing_density, population.
This script gets the first three from public ArcGIS ImageServers, resampled
server-side onto the 5 km EPSG:5070 Washington grid. LandScan (population,
channel 15) requires an ORNL account and is not fetched here.

FBFM40 is categorical, so it is resampled nearest-neighbour; the continuous
layers use bilinear.
"""
from __future__ import annotations

import io
import os
import subprocess

import numpy as np

GRID_RES_M = 5000.0

SERVICES = {
    "fuel_fbfm40": dict(
        ch=12,
        url="https://lfps.usgs.gov/arcgis/rest/services/Landfire_LF2024/LF2024_FBFM40_CONUS/ImageServer/exportImage",
        interp="RSP_NearestNeighbor",
        bbox_sr=5070,
    ),
    "canopy_cover": dict(
        ch=13,
        url="https://lfps.usgs.gov/arcgis/rest/services/Landfire_LF2024/LF2024_CC_CONUS/ImageServer/exportImage",
        interp="RSP_BilinearInterpolation",
        bbox_sr=5070,
    ),
    "housing_density": dict(
        ch=14,
        url="https://imagery.geoplatform.gov/iipp/rest/services/Fire_Aviation/USFS_EDW_RMRS_WRC_HousingUnitDensity/ImageServer/exportImage",
        interp="RSP_BilinearInterpolation",
        bbox_sr=5070,
    ),
}


def export(name: str, spec: dict, bbox: tuple, size: tuple, outdir: str) -> np.ndarray:
    import rasterio

    xmin, ymin, xmax, ymax = bbox
    params = [
        f"bbox={xmin},{ymin},{xmax},{ymax}",
        f"bboxSR={spec['bbox_sr']}",
        "imageSR=5070",
        f"size={size[0]},{size[1]}",
        f"interpolation={spec['interp']}",
        "format=tiff",
        "f=image",
    ]
    url = spec["url"] + "?" + "&".join(params)
    dst = os.path.join(outdir, f"static_{name}.tif")

    if not os.path.exists(dst):
        subprocess.run(["curl", "-sf", "--max-time", "180", url, "-o", dst], check=True)

    with rasterio.open(dst) as ds:
        arr = ds.read(1).astype(np.float32)
        nodata = ds.nodata
    mb = os.path.getsize(dst) / 1e6
    valid = np.isfinite(arr) & (arr > -9000)
    if nodata is not None:
        valid &= arr != nodata
    print(f"  ch{spec['ch']:>2} {name:<16} {arr.shape}  {mb:5.2f} MB  "
          f"valid={100*valid.mean():5.1f}%  range=[{arr[valid].min():.1f}, {arr[valid].max():.1f}]")
    return arr, valid


def main(npz_in: str = "out/wa_input_20250719_18z.npz") -> None:
    d = np.load(npz_in)
    ch = d["channels"].copy()
    xc, yc = d["x"], d["y"]

    bbox = (xc[0] - GRID_RES_M / 2, yc[-1] - GRID_RES_M / 2,
            xc[-1] + GRID_RES_M / 2, yc[0] + GRID_RES_M / 2)
    size = (len(xc), len(yc))
    print(f"target {size[1]} x {size[0]} @ 5 km EPSG:5070")
    print(f"bbox   {bbox}\n")

    os.makedirs("data/statics", exist_ok=True)
    valid_stack = []
    for name, spec in SERVICES.items():
        arr, valid = export(name, spec, bbox, size, "data/statics")
        arr = np.where(valid, arr, 0.0)
        ch[spec["ch"]] = arr.astype(np.float32)
        valid_stack.append(valid.astype(np.float32))

    # population (ch 15) stays 0 -- LandScan needs an ORNL account
    valid_stack.append(np.zeros_like(valid_stack[0]))
    ch[11] = np.mean(valid_stack, axis=0).astype(np.float32)  # static_valid

    print(f"\n  ch11 static_valid     unique={sorted(set(np.unique(ch[11]).tolist()))}")

    out = npz_in.replace("wa_input", "wa_input_statics")
    np.savez_compressed(out, channels=ch, x=xc, y=yc, lon=d["lon"], lat=d["lat"],
                        statics_present=True)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
