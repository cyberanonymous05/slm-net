"""Independent *measured* test set: multibeam-only bathymetry from the GMRT synthesis (topo-mask layer).

GMRT's ``topo-mask`` layer holds only cells covered by multibeam surveys (~100 m), NaN elsewhere. It is therefore
measured seafloor, unlike ETOPO 2022 whose deep-ocean cells are partly predicted from satellite altimetry.
Windows are far (>= 2.4 deg edge-to-edge) from every ETOPO training/validation tile. Tiles use the same 15 arcsec /
256 x 256 lattice as the main benchmark, so every trained model can be evaluated zero-shot on them.

    python -m slmnet.data_gmrt            # downloads ~35 windows (~0.5 GB), writes data/gmrt/tiles_256.npz
"""
from __future__ import annotations
import json, os, sys, time, tempfile, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .data_real import RES_DEG, TILE, read_window

URL = ("https://www.gmrt.org/services/GridServer?minlongitude={w}&maxlongitude={e}&minlatitude={s}&maxlatitude={n}"
       "&format=netcdf&layer=topo-mask&mresolution={res}")
CACHE = os.path.join(os.path.dirname(__file__), "..", "data", "gmrt", "tiles_256.npz")
CANDS = os.path.join(os.path.dirname(__file__), "..", "data", "gmrt", "candidates.json")


import threading
_NC_LOCK = threading.Lock()          # netCDF4 / HDF5 is not thread-safe: downloads run in parallel, parsing does not


def fetch(lat0, lon0, size=4, res=232, tries=5):
    """Return (z, lat_n, lat_s, lon_w, lon_e) with z (ny, nx) elevation in metres, row 0 = north, NaN = no multibeam."""
    import netCDF4
    url = URL.format(w=lon0, e=lon0 + size, s=lat0, n=lat0 + size, res=res)
    for k in range(tries):
        try:
            with tempfile.TemporaryDirectory() as td:
                f = os.path.join(td, "g.nc")
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "slmnet-benchmark"}), timeout=300) as r, open(f, "wb") as o:
                    o.write(r.read())
                with _NC_LOCK:
                    d = netCDF4.Dataset(f)
                    nx, ny = [int(v) for v in d.variables["dimension"][:]]
                    xr, yr = np.asarray(d.variables["x_range"][:], float), np.asarray(d.variables["y_range"][:], float)
                    z = np.asarray(d.variables["z"][:], np.float32).reshape(ny, nx)
                    d.close()
            return z, yr[1], yr[0], xr[0], xr[1]
        except Exception as e:                    # network hiccup / server throttling -> back off
            err = e; time.sleep(5 + 10 * k)
    raise RuntimeError(f"GMRT download failed for ({lat0},{lon0}): {err}")


def _block_mean(z, fy, fx):
    """Box-average by integer factors; any NaN inside a block makes the block NaN (only fully surveyed cells survive)."""
    ny, nx = (z.shape[0] // fy) * fy, (z.shape[1] // fx) * fx
    return z[:ny, :nx].reshape(ny // fy, fy, nx // fx, fx).mean(axis=(1, 3))


def resample(z, lat_n, lat_s, lon_w, lon_e, lat0, lon0, size=4):
    """Area-average the ~75 m GMRT grid down to the ~463 m ETOPO footprint, then bilinear-sample it at the centres of the
    15-arcsec lattice of the window (rows north->south). Any cell with a NaN neighbour stays NaN."""
    from scipy.ndimage import map_coordinates
    ny0, nx0 = z.shape
    dy_m = (lat_n - lat_s) / ny0 * 111_195.0
    dx_m = (lon_e - lon_w) / nx0 * 111_195.0 * np.cos(np.radians((lat_n + lat_s) / 2))
    fy, fx = max(1, int(round(463.8 / dy_m))), max(1, int(round(463.8 / dx_m)))
    if fy > 1 or fx > 1:
        z = _block_mean(z, fy, fx)
        lat_s = lat_n - (lat_n - lat_s) * z.shape[0] * fy / ny0                    # trimmed rows are at the south end
        lon_e = lon_w + (lon_e - lon_w) * z.shape[1] * fx / nx0
    n = int(round(size / RES_DEG))
    lat = lat0 + size - (np.arange(n) + 0.5) * RES_DEG
    lon = lon0 + (np.arange(n) + 0.5) * RES_DEG
    ny, nx = z.shape
    r = (lat_n - lat) / (lat_n - lat_s) * (ny - 1)
    c = (lon - lon_w) / (lon_e - lon_w) * (nx - 1)
    R, C = np.meshgrid(r, c, indexing="ij")
    inside = (R >= 0) & (R <= ny - 1) & (C >= 0) & (C <= nx - 1)
    out = map_coordinates(z, [np.clip(R, 0, ny - 1), np.clip(C, 0, nx - 1)], order=1, mode="nearest", cval=np.nan)
    out[~inside] = np.nan
    return out.astype(np.float32)


def _job(a):
    la, lo = a
    try:
        z = fetch(la, lo)
        zr = resample(*z, la, lo)
        ze = None
        for k in range(4):
            try:
                ze = read_window(la, la + 4, lo, lo + 4)[::-1]        # ETOPO for the same window (north-up), for diagnostics
                break
            except Exception:
                time.sleep(4 + 8 * k)
        return la, lo, zr, ze
    except Exception as e:
        print("FAILED", la, lo, e, flush=True)
        return la, lo, None, None


def build(cands=None, procs=4, force=False, min_tiles=1):
    path = os.path.abspath(CACHE)
    if os.path.exists(path) and not force:
        return path
    cands = cands or [tuple(c[:2]) for c in json.load(open(os.path.abspath(CANDS)))]
    t0 = time.time()
    with ThreadPoolExecutor(procs) as ex:
        res = list(ex.map(_job, cands))
    tiles, etopo, meta = [], [], []
    for la, lo, zr, ze in res:
        if zr is None:
            continue
        n = zr.shape[0]
        for a in range(n // TILE):
            for b in range(n // TILE):
                t = zr[a * TILE:(a + 1) * TILE, b * TILE:(b + 1) * TILE]
                if np.isnan(t).any() or (t > -10).any():
                    continue                                          # same rule as the ETOPO tiles: no land, coast or gaps
                tiles.append(-t)
                e = None
                if ze is not None:
                    e = ze[a * TILE:(a + 1) * TILE, b * TILE:(b + 1) * TILE]
                    e = -e if not np.isnan(e).any() else None
                etopo.append(e if e is not None else np.full_like(t, np.nan))
                meta.append(dict(region=f"gmrt_{la}_{lo}", cls="multibeam", split="gmrt",
                                 lat=float(la + 4 - (a + 0.5) * TILE * RES_DEG), lon=float(lo + (b + 0.5) * TILE * RES_DEG)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, tiles=np.stack(tiles).astype(np.float32), etopo=np.stack(etopo).astype(np.float32), meta=json.dumps(meta))
    print(f"GMRT multibeam tiles: {len(tiles)} from {len({m['region'] for m in meta})} windows in {time.time()-t0:.0f}s")
    return path


def load(path=None):
    d = np.load(path or os.path.abspath(CACHE), allow_pickle=False)
    return d["tiles"], d["etopo"], json.loads(str(d["meta"]))


if __name__ == "__main__":
    build(force="--force" in sys.argv)
