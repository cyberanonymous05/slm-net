"""Download ETOPO-2022 15-arc-second windows over OPeNDAP in parallel, cut tiles, cache to one npz."""
from __future__ import annotations
import os, sys, time, json
import numpy as np
from multiprocessing import Pool
from .regions import REGIONS, TEST_REGIONS, VAL_REGIONS

BASE = "https://www.ngdc.noaa.gov/thredds/dodsC/global/ETOPO2022/15s/15s_surface_elev_netcdf/"
RES_DEG = 15.0 / 3600.0
TILE = 256
CACHE = os.path.join(os.path.dirname(__file__), "..", "data", "etopo", "tiles_256.npz")


def _tile_name(top: int, west: int) -> str:
    ns = f"N{top:02d}" if top >= 0 else f"S{abs(top):02d}"
    ew = f"E{west:03d}" if west >= 0 else f"W{abs(west):03d}"
    return f"ETOPO_2022_v1_15s_{ns}{ew}_surface.nc"


def read_window(lat0: float, lat1: float, lon0: float, lon1: float) -> np.ndarray:
    """Return z (metres, up) for the window as float32 array, rows south->north."""
    import netCDF4
    n_r, n_c = int(round((lat1 - lat0) / RES_DEG)), int(round((lon1 - lon0) / RES_DEG))
    out = np.full((n_r, n_c), np.nan, np.float32)
    for top in range(int(np.floor((lat1 - 1e-9) / 15)) * 15 + 15, int(np.floor(lat0 / 15)) * 15, -15):
        for west in range(int(np.floor(lon0 / 15)) * 15, int(np.floor((lon1 - 1e-9) / 15)) * 15 + 15, 15):
            ds = netCDF4.Dataset(BASE + _tile_name(top, west))
            lat, lon = ds.variables["lat"][:], ds.variables["lon"][:]
            i0, i1 = np.searchsorted(lat, lat0), np.searchsorted(lat, lat1)
            j0, j1 = np.searchsorted(lon, lon0), np.searchsorted(lon, lon1)
            i0, i1 = max(i0, 0), min(i1, len(lat)); j0, j1 = max(j0, 0), min(j1, len(lon))
            if i1 > i0 and j1 > j0:
                z = np.asarray(ds.variables["z"][i0:i1, j0:j1], dtype=np.float32)
                oi = int(round((lat[i0] - lat0) / RES_DEG)); oj = int(round((lon[j0] - lon0) / RES_DEG))
                oi = max(oi, 0); oj = max(oj, 0)
                h = min(z.shape[0], n_r - oi); w = min(z.shape[1], n_c - oj)
                out[oi:oi + h, oj:oj + w] = z[:h, :w]
            ds.close()
    return out


def _job(args):
    name, cls, lat0, lon0 = args
    for attempt in range(6):
        try:
            z = read_window(lat0, lat0 + 4, lon0, lon0 + 4)
            return name, cls, lat0, lon0, z
        except Exception as e:  # network hiccup -> retry
            err = str(e); time.sleep(3 + attempt * 5)
    return name, cls, lat0, lon0, None


def build(force: bool = False, procs: int = 12):
    path = os.path.abspath(CACHE)
    if os.path.exists(path) and not force:
        return path
    t0 = time.time()
    with Pool(min(procs, len(REGIONS))) as p:
        res = p.map(_job, REGIONS, chunksize=1)
    tiles, meta = [], []
    for name, cls, lat0, lon0, z in res:
        if z is None:
            print("FAILED", name); continue
        z = z[::-1]                                  # north-up (row 0 = north)
        nr, nc = z.shape
        for a in range(nr // TILE):
            for b in range(nc // TILE):
                t = z[a * TILE:(a + 1) * TILE, b * TILE:(b + 1) * TILE]
                if np.isnan(t).any() or (t > -10).any():   # drop any tile touching land / coast / missing
                    continue
                lat_c = lat0 + 4 - (a + 0.5) * TILE * RES_DEG
                split = "test" if name in TEST_REGIONS else ("val" if name in VAL_REGIONS else "train")
                tiles.append(-t)                         # depth, positive down (metres)
                meta.append(dict(region=name, cls=cls, split=split, lat=float(lat_c),
                                 lon=float(lon0 + (b + 0.5) * TILE * RES_DEG)))
    tiles = np.stack(tiles).astype(np.float32)
    np.savez_compressed(path, tiles=tiles, meta=json.dumps(meta))
    print(f"saved {len(tiles)} tiles from {len({m['region'] for m in meta})} regions in {time.time()-t0:.0f}s -> {path}")
    return path


EXCLUDE = {"hudson_canyon"}      # overlaps a test window (see regions.py); filtered from caches built earlier


def load(path: str | None = None):
    d = np.load(path or os.path.abspath(CACHE), allow_pickle=False)
    tiles, meta = d["tiles"], json.loads(str(d["meta"]))
    keep = [i for i, m in enumerate(meta) if m["region"] not in EXCLUDE]
    if len(keep) != len(meta):
        tiles, meta = tiles[keep], [meta[i] for i in keep]
    return tiles, meta


# --------------------------------------------------------------------------- extra training-only windows
CACHE_EXTRA = os.path.join(os.path.dirname(__file__), "..", "data", "etopo", "tiles_extra.npz")


def build_extra(n_windows: int = 280, seed: int = 0, procs: int = 6, force: bool = False):
    """Random 4x4-degree ocean windows, training only, >=4 degrees away from every val/test region."""
    path = os.path.abspath(CACHE_EXTRA)
    if os.path.exists(path) and not force:
        return path
    rng = np.random.RandomState(seed)
    held = [(la, lo) for (n, c, la, lo) in REGIONS if n in TEST_REGIONS or n in VAL_REGIONS]
    cur = [(la, lo) for (n, c, la, lo) in REGIONS]
    cands = []
    while len(cands) < n_windows:
        la, lo = int(rng.randint(-62, 58)), int(rng.randint(-180, 176))
        if any(abs(la - a) < 4 and abs(lo - b) < 4 for a, b in held):
            continue
        if any(abs(la - a) < 4 and abs(lo - b) < 4 for a, b in cur) or any(abs(la - a) < 4 and abs(lo - b) < 4 for a, b in cands):
            continue
        cands.append((la, lo))
    jobs = [(f"extra_{i:03d}", "extra", la, lo) for i, (la, lo) in enumerate(cands)]
    t0 = time.time()
    with Pool(procs) as p:
        res = p.map(_job, jobs, chunksize=1)
    tiles, meta = [], []
    for name, cls, lat0, lon0, z in res:
        if z is None:
            continue
        z = z[::-1]
        nr, nc = z.shape
        for a in range(nr // TILE):
            for b in range(nc // TILE):
                t = z[a * TILE:(a + 1) * TILE, b * TILE:(b + 1) * TILE]
                if np.isnan(t).any() or (t > -10).any() or t.std() < 5:
                    continue
                tiles.append(-t)
                meta.append(dict(region=name, cls=cls, split="train", lat=float(lat0 + 4 - (a + 0.5) * TILE * RES_DEG),
                                 lon=float(lon0 + (b + 0.5) * TILE * RES_DEG)))
    tiles = np.stack(tiles).astype(np.float32)
    np.savez_compressed(path, tiles=tiles, meta=json.dumps(meta))
    print(f"extra: saved {len(tiles)} tiles from {len({m['region'] for m in meta})} windows in {time.time()-t0:.0f}s")
    return path


CACHE_EXTRA2 = os.path.join(os.path.dirname(__file__), "..", "data", "etopo", "tiles_extra2.npz")


def build_extra2(n_new: int = 400, procs: int = 6, force: bool = False, gmrt_gap: int = 8):
    """A second pool of random training windows (data-scaling experiment). Continues the random stream of build_extra so it never
    overlaps the first pool, any curated window, or any val/test window, and stays >= `gmrt_gap` degrees (corner to corner) away
    from every candidate window of the multibeam held-out set."""
    path = os.path.abspath(CACHE_EXTRA2)
    if os.path.exists(path) and not force:
        return path
    gm = [tuple(c[:2]) for c in json.load(open(os.path.join(os.path.dirname(__file__), "..", "data", "gmrt", "candidates.json")))]
    rng = np.random.RandomState(0)
    held = [(la, lo) for (n, c, la, lo) in REGIONS if n in TEST_REGIONS or n in VAL_REGIONS]
    cur = [(la, lo) for (n, c, la, lo) in REGIONS]
    cands = []
    while len(cands) < 280 + n_new:                      # same draws as build_extra for the first 280, then n_new more
        la, lo = int(rng.randint(-62, 58)), int(rng.randint(-180, 176))
        if any(abs(la - a) < 4 and abs(lo - b) < 4 for a, b in held):
            continue
        if any(abs(la - a) < 4 and abs(lo - b) < 4 for a, b in cur) or any(abs(la - a) < 4 and abs(lo - b) < 4 for a, b in cands):
            continue
        if len(cands) >= 280 and any(abs(la - a) < gmrt_gap and abs(lo - b) < gmrt_gap for a, b in gm):
            continue
        cands.append((la, lo))
    jobs = [(f"extra2_{i:03d}", "extra", la, lo) for i, (la, lo) in enumerate(cands[280:])]
    t0 = time.time()
    with Pool(procs) as p:
        res = p.map(_job, jobs, chunksize=1)
    tiles, meta = [], []
    for name, cls, lat0, lon0, z in res:
        if z is None:
            continue
        z = z[::-1]
        nr, nc = z.shape
        for a in range(nr // TILE):
            for b in range(nc // TILE):
                t = z[a * TILE:(a + 1) * TILE, b * TILE:(b + 1) * TILE]
                if np.isnan(t).any() or (t > -10).any() or t.std() < 5:
                    continue
                tiles.append(-t)
                meta.append(dict(region=name, cls=cls, split="train", lat=float(lat0 + 4 - (a + 0.5) * TILE * RES_DEG), lon=float(lon0 + (b + 0.5) * TILE * RES_DEG)))
    np.savez_compressed(path, tiles=np.stack(tiles).astype(np.float32), meta=json.dumps(meta))
    print(f"extra2: saved {len(tiles)} tiles from {len({m['region'] for m in meta})} windows in {time.time()-t0:.0f}s")
    return path


if __name__ == "__main__":
    if "--extra2" in sys.argv:
        build_extra2(force="--force" in sys.argv); sys.exit(0)
    if "--extra" in sys.argv:
        build_extra(force="--force" in sys.argv); sys.exit(0)
    build(force="--force" in sys.argv)
    t, m = load()
    import collections
    print(t.shape, collections.Counter(x["split"] for x in m), collections.Counter(x["cls"] for x in m))
