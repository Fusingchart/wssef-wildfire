"""Region definitions and a generalised 5 km EPSG:5070 grid builder.

The WILDFIRE-FM contract fixes the CRS and resolution; only the extent varies.
Keeping the grid construction in one place lets the same pipeline run over
Washington (out of domain) and California (the model's own training region).
"""
from __future__ import annotations

import numpy as np

GRID_RES_M = 5000.0
CRS_TARGET = "EPSG:5070"

REGIONS = {
    "WA": dict(lon=(-124.9, -116.8), lat=(45.4, 49.1),
               label="Washington (out of domain)"),
    "CA": dict(lon=(-124.5, -114.0), lat=(32.5, 42.1),
               label="California (model's training region)"),
}


def build_grid(region: str = "WA", res_m: float | None = None):
    """Return (xc, yc, lon, lat) for the region's EPSG:5070 grid.

    res_m defaults to GRID_RES_M (5 km, the WILDFIRE-FM contract). The spread
    model uses 1 km: 5 km is too coarse for a 12-hour step (most steps show no
    movement at all), while VIIRS-native 375 m gives ~1.4M cells per timestep
    for precision the 12-hour step cannot use.
    """
    from pyproj import Transformer

    res = res_m or GRID_RES_M
    r = REGIONS[region]
    fwd = Transformer.from_crs("EPSG:4326", CRS_TARGET, always_xy=True)
    cl = [r["lon"][0], r["lon"][1], r["lon"][0], r["lon"][1]]
    ca = [r["lat"][0], r["lat"][0], r["lat"][1], r["lat"][1]]
    xs, ys = fwd.transform(cl, ca)

    x0 = np.floor(min(xs) / res) * res
    x1 = np.ceil(max(xs) / res) * res
    y0 = np.floor(min(ys) / res) * res
    y1 = np.ceil(max(ys) / res) * res

    xc = np.arange(x0 + res / 2, x1, res)
    yc = np.arange(y1 - res / 2, y0, -res)
    xx, yy = np.meshgrid(xc, yc)

    inv = Transformer.from_crs(CRS_TARGET, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(xx.ravel(), yy.ravel())
    return xc, yc, lon.reshape(xx.shape), lat.reshape(xx.shape)


def bbox(region: str) -> tuple:
    r = REGIONS[region]
    return (r["lon"][0], r["lat"][0], r["lon"][1], r["lat"][1])
