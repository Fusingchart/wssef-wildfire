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


def build_grid(region: str = "WA"):
    """Return (xc, yc, lon, lat) for the region's 5 km EPSG:5070 grid."""
    from pyproj import Transformer

    r = REGIONS[region]
    fwd = Transformer.from_crs("EPSG:4326", CRS_TARGET, always_xy=True)
    cl = [r["lon"][0], r["lon"][1], r["lon"][0], r["lon"][1]]
    ca = [r["lat"][0], r["lat"][0], r["lat"][1], r["lat"][1]]
    xs, ys = fwd.transform(cl, ca)

    x0 = np.floor(min(xs) / GRID_RES_M) * GRID_RES_M
    x1 = np.ceil(max(xs) / GRID_RES_M) * GRID_RES_M
    y0 = np.floor(min(ys) / GRID_RES_M) * GRID_RES_M
    y1 = np.ceil(max(ys) / GRID_RES_M) * GRID_RES_M

    xc = np.arange(x0 + GRID_RES_M / 2, x1, GRID_RES_M)
    yc = np.arange(y1 - GRID_RES_M / 2, y0, -GRID_RES_M)
    xx, yy = np.meshgrid(xc, yc)

    inv = Transformer.from_crs(CRS_TARGET, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(xx.ravel(), yy.ravel())
    return xc, yc, lon.reshape(xx.shape), lat.reshape(xx.shape)


def bbox(region: str) -> tuple:
    r = REGIONS[region]
    return (r["lon"][0], r["lat"][0], r["lon"][1], r["lat"][1])
