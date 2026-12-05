"""Real-survey cross-validation (RSCV) set: REAL multibeam survey coverage inside the held-out tiles.

For every curated-test, confirmation and validation tile, the GMRT multibeam-only layer (``topo-mask``) is resampled to the
tile's own 15-arcsec lattice (NaN-strict: a 15" cell counts as surveyed only if it is fully covered by multibeam data), then
aggregated to the 64 x 64 model lattice: a lattice cell is *surveyed* if >= 8 of its 16 sub-cells are surveyed, and its value
is the mean surveyed depth. A tile qualifies if 0.5 % <= surveyed fraction <= 12 % (the coverage range the models were trained
for) and it has >= 20 surveyed cells. Inputs AND truth are then measured multibeam depths only: no satellite-altimetry
prediction enters the test (see results/rscv_protocol.md for the evaluation protocol).

    python -m slmnet.data_rscv           # writes data/rscv/cells.npz
"""
from __future__ import annotations
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .data_real import RES_DEG, TILE
from .data_gmrt import fetch, resample

CACHE = os.path.join(os.path.dirname(__file__), "..", "data", "rscv", "cells.npz")
G, SUB = 64, TILE // 64
MIN_SUB, FMIN, FMAX, NMIN = 8, 0.005, 0.12, 20


def tile_cells(lat, lon):
    """(mask (64,64) bool, depth (64,64) metres positive down, surveyed 15" fraction) for the tile centred at (lat, lon)."""
    size = TILE * RES_DEG
    lat0, lon0 = lat - size / 2, lon - size / 2
    z, ln, ls, lw, le = fetch(lat0, lon0, size=size, res=232)
    zr = resample(z, ln, ls, lw, le, lat0, lon0, size=size)          # (256, 256) elevation, row 0 = north, NaN = not surveyed
    d = -zr
    sub = np.isfinite(d) & (d > 10)
    cnt = sub.reshape(G, SUB, G, SUB).sum((1, 3))
    tot = np.where(sub, d, 0.0).reshape(G, SUB, G, SUB).sum((1, 3))
    mask = cnt >= MIN_SUB
    depth = np.where(mask, tot / np.maximum(cnt, 1), np.nan).astype(np.float32)
    return mask, depth, float(sub.mean())


def candidates():
    from . import train, data_confirm
    d = train.load_split("cpu")
    out = []
    for sp in ("test", "val"):
        out += [dict(set=sp, idx=i, region=m["region"], lat=m["lat"], lon=m["lon"]) for i, m in enumerate(d[sp]["meta"])]
    _, cm = data_confirm.loadc()
    out += [dict(set="confirm", idx=i, region=m["region"], lat=m["lat"], lon=m["lon"]) for i, m in enumerate(cm)]
    return out


def _job(c):
    half = TILE * RES_DEG / 2
    if c["lon"] - half < -180 or c["lon"] + half > 180:
        return c, None
    for k in range(3):
        try:
            return c, tile_cells(c["lat"], c["lon"])
        except Exception as e:
            err = e; time.sleep(5 + 10 * k)
    print("FAILED", c["set"], c["region"], c["lat"], c["lon"], err, flush=True)
    return c, None


def build(force=False, threads=4):
    path = os.path.abspath(CACHE)
    if os.path.exists(path) and not force:
        return path
    cands = candidates()
    t0 = time.time()
    res = []
    with ThreadPoolExecutor(threads) as ex:
        for i, r in enumerate(ex.map(_job, cands)):
            res.append(r)
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(cands)} tiles ({time.time() - t0:.0f}s)", flush=True)
    meta, masks, depths, n_fail = [], [], [], 0
    for c, r in res:
        if r is None:
            n_fail += 1
            continue
        mask, depth, f15 = r
        f = float(mask.mean())
        c = dict(c, frac=f, frac15=f15, n_cells=int(mask.sum()), qualifies=bool(FMIN <= f <= FMAX and mask.sum() >= NMIN))
        meta.append(c); masks.append(mask); depths.append(depth)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, mask=np.stack(masks), depth=np.stack(depths), meta=json.dumps(meta))
    q = [m for m in meta if m["qualifies"]]
    by = {s: sum(m["set"] == s for m in q) for s in ("test", "confirm", "val")}
    print(f"RSCV: {len(meta)} tiles fetched ({n_fail} failed) in {time.time()-t0:.0f}s; qualifying tiles {len(q)} {by}; "
          f"regions {len({(m['set'], m['region']) for m in q})}")
    return path


def load(path=None):
    d = np.load(path or os.path.abspath(CACHE), allow_pickle=False)
    return d["mask"], d["depth"], json.loads(str(d["meta"]))


if __name__ == "__main__":
    build(force="--force" in sys.argv)
