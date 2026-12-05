"""Random-ocean confirmation test set (a replication of the main benchmark on regions that were NOT hand-picked).

Windows are drawn uniformly at random (seeded) from the global ocean, restricted to windows whose centre is >= 6 degrees
from the centre of every tile used anywhere else in this study (training pools 1 and 2, validation, curated test, GMRT set).
Tiles use exactly the same rules as the curated test set (256 x 256 cells of ETOPO 2022 at 15 arcsec, no land / coast / gaps).
At most 5 tiles per window are kept (drawn at random) to bound evaluation cost.

    python -m slmnet.data_confirm
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from .data_real import _job, RES_DEG, TILE, load, CACHE_EXTRA, CACHE_EXTRA2
from . import data_gmrt

CACHE = os.path.join(os.path.dirname(__file__), "..", "data", "confirm", "tiles_256.npz")
SEED, N_DRAW, MAX_PER_WINDOW, MAX_WINDOWS, MIN_DIST = 2026, 450, 5, 40, 5.0


def used_centres():
    c = []
    for p in (None, CACHE_EXTRA, CACHE_EXTRA2):
        path = os.path.abspath(p) if p else None
        if p is not None and not os.path.exists(path):
            continue
        _, m = load(path) if p is None else load(path)
        c += [(x["lat"], x["lon"]) for x in m]
    _, _, gm = data_gmrt.load()
    c += [(x["lat"], x["lon"]) for x in gm]
    return np.array(c)


def build(force=False, procs=6):
    path = os.path.abspath(CACHE)
    if os.path.exists(path) and not force:
        return path
    used = used_centres()
    rng = np.random.RandomState(SEED)
    cands = []
    while len(cands) < N_DRAW:
        la, lo = int(rng.randint(-62, 58)), int(rng.randint(-180, 176))
        if (np.maximum(np.abs(used[:, 0] - (la + 2)), np.abs(used[:, 1] - (lo + 2))) < MIN_DIST).any():
            continue
        if any(abs(la - a) < 4 and abs(lo - b) < 4 for a, b in cands):
            continue
        cands.append((la, lo))
    jobs = [(f"conf_{i:03d}", "random", la, lo) for i, (la, lo) in enumerate(cands)]
    t0 = time.time()
    with Pool(procs) as p:
        res = p.map(_job, jobs, chunksize=1)
    tiles, meta = [], []
    n_fail = sum(r[4] is None for r in res); n_empty = 0
    for name, cls, lat0, lon0, z in res:
        if z is None:
            continue
        z = z[::-1]; wt, wm = [], []
        for a in range(z.shape[0] // TILE):
            for b in range(z.shape[1] // TILE):
                t = z[a * TILE:(a + 1) * TILE, b * TILE:(b + 1) * TILE]
                if np.isnan(t).any() or (t > -10).any():
                    continue                                            # same rule as the curated test tiles (no std filter)
                wt.append(-t); wm.append(dict(region=name, cls=cls, split="confirm", lat=float(lat0 + 4 - (a + 0.5) * TILE * RES_DEG), lon=float(lon0 + (b + 0.5) * TILE * RES_DEG)))
        n_empty += (not wt)
        if wt:
            keep = np.random.RandomState(SEED + len(tiles)).permutation(len(wt))[:MAX_PER_WINDOW]
            tiles += [wt[i] for i in sorted(keep)]; meta += [wm[i] for i in sorted(keep)]
    regions = sorted({m["region"] for m in meta})[:MAX_WINDOWS]
    sel = [i for i, m in enumerate(meta) if m["region"] in set(regions)]
    tiles, meta = [tiles[i] for i in sel], [meta[i] for i in sel]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, tiles=np.stack(tiles).astype(np.float32), meta=json.dumps(meta))
    print(f"windows drawn {len(res)}: download failed {n_fail}, no valid tile {n_empty}")
    print(f"confirmation set: {len(tiles)} tiles from {len({m['region'] for m in meta})} windows in {time.time()-t0:.0f}s")
    return path


def loadc(path=None):
    d = np.load(path or os.path.abspath(CACHE), allow_pickle=False)
    return d["tiles"], json.loads(str(d["meta"]))


if __name__ == "__main__":
    build(force="--force" in sys.argv)
