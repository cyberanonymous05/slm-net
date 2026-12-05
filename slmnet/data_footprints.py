"""Bank of REAL multibeam survey footprints (where ships actually surveyed), taken from TRAINING tiles only.

For every training tile (all three training pools), the GMRT multibeam-only layer is resampled to the tile's 15" lattice and
aggregated to the 64 x 64 model lattice exactly as for the real-survey cross-validation (a cell is surveyed if >= 8 of its 16
sub-cells are). Only the footprint (a boolean mask) is kept, never a depth: during training the sounding positions of a
"footprint" batch are drawn inside such masks and their values are read from the ETOPO training tile as for every other
sampling geometry. No validation, test, confirmation or multibeam-test tile contributes a footprint.

    python -m slmnet.data_footprints        # writes data/footprints/masks.npz
"""
from __future__ import annotations
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .data_real import RES_DEG, TILE, CACHE, CACHE_EXTRA, CACHE_EXTRA2

OUT = os.path.join(os.path.dirname(__file__), "..", "data", "footprints", "masks.npz")
FMIN, FMAX = 0.003, 0.30          # keep footprints covering 0.3 %-30 % of the lattice (thinned to the batch size in training)


def training_tiles():
    out, seen = [], set()
    for pool, f in (("p1", CACHE), ("extra", CACHE_EXTRA), ("extra2", CACHE_EXTRA2)):
        f = os.path.abspath(f)
        if not os.path.exists(f):
            continue
        meta = json.loads(str(np.load(f, allow_pickle=False)["meta"]))
        for m in meta:
            if m["split"] != "train":
                continue
            key = (round(m["lat"], 2), round(m["lon"], 2))
            if key in seen:
                continue
            seen.add(key); out.append(dict(pool=pool, region=m["region"], lat=m["lat"], lon=m["lon"]))
    return out


def _job(c):
    from .data_rscv import tile_cells
    half = TILE * RES_DEG / 2
    if c["lon"] - half < -180 or c["lon"] + half > 180:
        return c, None
    for k in range(3):
        try:
            mask, _, f15 = tile_cells(c["lat"], c["lon"])
            return c, mask
        except Exception as e:
            err = e; time.sleep(5 + 10 * k)
    print("FAILED", c["region"], c["lat"], c["lon"], err, flush=True)
    return c, None


def _save(path, res):
    masks, meta = [], []
    for c, m in res:
        if m is None:
            continue
        f = float(m.mean())
        if FMIN <= f <= FMAX:
            masks.append(m); meta.append(dict(c, frac=f, n_cells=int(m.sum())))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, mask=np.stack(masks).astype(bool), meta=json.dumps(meta))
    os.replace(tmp, path)                                  # atomic: a training job never reads a half-written bank
    return meta


def build(threads=10, force=False, max_tiles=None, chunk=400):
    """Training tiles in a fixed random order (seed 0), saved after every chunk, so that any prefix is a uniform random sample."""
    path = os.path.abspath(OUT)
    if os.path.exists(path) and not force:
        return path
    cands = training_tiles()
    order = np.random.RandomState(0).permutation(len(cands))
    cands = [cands[i] for i in order][:max_tiles]
    print(f"footprints: {len(cands)} training tiles (random order)", flush=True)
    t0, res = time.time(), []
    with ThreadPoolExecutor(threads) as ex:
        for a in range(0, len(cands), chunk):
            res += list(ex.map(_job, cands[a:a + chunk]))
            meta = _save(path, res)
            print(f"  {len(res)}/{len(cands)} tiles ({time.time() - t0:.0f}s): bank {len(meta)} footprints", flush=True)
    n_fail = sum(m is None for _, m in res)
    fr = np.array([m["frac"] for m in meta])
    print(f"footprints: kept {len(meta)} of {len(res)} tiles ({n_fail} failed or off the antimeridian) in {time.time() - t0:.0f}s; "
          f"coverage median {100 * np.median(fr):.1f} %, 10-90 % {100 * np.percentile(fr, 10):.1f}-{100 * np.percentile(fr, 90):.1f} %", flush=True)
    return path


def heldout_bank(sets=("val",), fmin=FMIN, fmax=FMAX):
    """Footprints of HELD-OUT tiles (from the RSCV download) for the real-footprint evaluation geometry: 'val' for decisions,
    ('test', 'confirm') for reporting. Never used for training."""
    from . import data_rscv
    mask, _, meta = data_rscv.load()
    keep = [i for i, m in enumerate(meta) if m["set"] in sets and fmin <= m["frac"] <= fmax]
    return mask[keep], [meta[i] for i in keep]


def load(path=None):
    d = np.load(path or os.path.abspath(OUT), allow_pickle=False)
    return d["mask"], json.loads(str(d["meta"]))


if __name__ == "__main__":
    mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
    build(force="--force" in sys.argv, max_tiles=mx)
