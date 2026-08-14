"""Build a VIIRS fire-occupancy target on the 5 km WA grid for a target window.

The WILDFIRE-FM contract predicts occupancy at a 12 h lead from the issue time,
so for an 18z input the target window is centred on 06z the next day. We collect
every VNP14IMG granule intersecting WA in that window and rasterise the 375 m
fire pixels onto the model grid.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import numpy as np

CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
TOKEN = open(".secrets/earthdata.token").read().strip()
WA_BBOX = (-125, 45, -116, 49)


def find_granules(t0: datetime, t1: datetime) -> list[dict]:
    url = (f"{CMR}?short_name=VNP14IMG"
           f"&temporal={t0:%Y-%m-%dT%H:%M:%SZ},{t1:%Y-%m-%dT%H:%M:%SZ}"
           f"&bounding_box={','.join(map(str, WA_BBOX))}&page_size=100")
    out = subprocess.run(["curl", "-sL", "--max-time", "60", url],
                         capture_output=True, text=True, check=True).stdout
    entries = json.loads(out)["feed"]["entry"]
    res = []
    for e in entries:
        nc = [l["href"] for l in e.get("links", []) if l.get("href", "").endswith(".nc")]
        if nc:
            res.append({"name": e["title"], "url": nc[0], "time": e["time_start"]})
    return res


def fetch(g: dict, outdir: str) -> str:
    dst = os.path.join(outdir, g["name"] + ".nc")
    if not os.path.exists(dst):
        subprocess.run(["curl", "-sL", "--max-time", "180",
                        "-H", f"Authorization: Bearer {TOKEN}", g["url"], "-o", dst],
                       check=True)
    return dst


def main(issue: str = "2025-07-19T18", lead_h: int = 12, window_h: float = 3.0) -> None:
    import netCDF4 as nc
    from pyproj import Transformer

    t_issue = datetime.strptime(issue, "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)
    t_target = t_issue + timedelta(hours=lead_h)
    t0, t1 = t_target - timedelta(hours=window_h), t_target + timedelta(hours=window_h)
    print(f"issue  {t_issue:%Y-%m-%d %H}z   +{lead_h} h")
    print(f"target {t_target:%Y-%m-%d %H}z   window +/- {window_h} h "
          f"({t0:%H}z..{t1:%H}z)\n")

    grans = find_granules(t0, t1)
    print(f"granules intersecting WA: {len(grans)}")
    os.makedirs("data/viirs", exist_ok=True)

    lats, lons, confs = [], [], []
    for g in grans:
        p = fetch(g, "data/viirs")
        ds = nc.Dataset(p)
        if "FP_latitude" not in ds.variables:
            print(f"  {g['name'][:40]:<42} no fire pixels"); ds.close(); continue
        la = np.asarray(ds.variables["FP_latitude"][:])
        lo = np.asarray(ds.variables["FP_longitude"][:])
        cf = np.asarray(ds.variables["FP_confidence"][:]) if "FP_confidence" in ds.variables else np.full(la.shape, 9)
        m = (la > WA_BBOX[1]) & (la < WA_BBOX[3]) & (lo > WA_BBOX[0]) & (lo < WA_BBOX[2])
        print(f"  {g['name'][:40]:<42} {g['time'][11:16]}Z  {int(m.sum()):4d} in WA")
        lats.append(la[m]); lons.append(lo[m]); confs.append(cf[m])
        ds.close()

    lat = np.concatenate(lats) if lats else np.array([])
    lon = np.concatenate(lons) if lons else np.array([])
    conf = np.concatenate(confs) if confs else np.array([])
    print(f"\ntotal WA fire pixels in target window: {len(lat)}")

    # nominal-and-above confidence only (VIIRS: 0=low, 1=nominal, 2=high; some
    # products use 7/8/9). Keep everything that is not flagged low.
    keep = conf != 0 if conf.size and conf.max() <= 2 else conf >= 7
    lat, lon = lat[keep], lon[keep]
    print(f"after dropping low-confidence:         {len(lat)}")

    d = np.load("out/wa_input_statics_20250719_18z.npz")
    xc, yc = d["x"], d["y"]
    fwd = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    px, py = fwd.transform(lon, lat)

    occ = np.zeros((len(yc), len(xc)), dtype=np.float32)
    ix = np.round((px - xc[0]) / 5000.0).astype(int)
    iy = np.round((yc[0] - py) / 5000.0).astype(int)
    ok = (ix >= 0) & (ix < len(xc)) & (iy >= 0) & (iy < len(yc))
    np.add.at(occ, (iy[ok], ix[ok]), 1.0)
    binary = (occ > 0).astype(np.float32)

    print(f"\noccupied 5 km cells: {int(binary.sum())}  "
          f"({100*binary.mean():.4f}% of grid)")
    print(f"max detections in one cell: {int(occ.max())}")

    out = f"out/wa_target_{t_target:%Y%m%d_%H}z.npz"
    np.savez_compressed(out, occupancy=binary, counts=occ, x=xc, y=yc,
                        lon=d["lon"], lat=d["lat"])
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
