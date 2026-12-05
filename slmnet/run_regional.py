"""Regional demonstration: a whole 4 x 4 degree held-out window gridded from its REAL multibeam survey layout.

The window is a curated TEST region (no tile of it was used for training or model selection). Soundings: the cells of the
window's 1.84-km lattice (4 x 4 ETOPO cells, as in the benchmark) that GMRT marks as multibeam-surveyed (>= 8 of 16 sub-cells,
as in the real-survey cross-validation); a random `cov` share of all lattice cells is drawn inside the surveyed cells (all
surveyed cells if fewer), at a jittered position, with the ETOPO depth read there (the truth is ETOPO 2022, as everywhere in
the benchmark). The whole 960 x 960 window is then gridded at 15 arc-seconds by
  * SLM-Net-FP and SLM-Net (deep ensembles), and ordinary / anisotropic kriging, each in blended 256-cell windows
    (slmnet.predict.grid_windowed, the procedure of the command-line tool);
  * GMT surface in one pass over the whole window (how large areas are usually gridded).
Reported: RMSE over the window, and over cells near (< 5 km) / far (> 20 km) from a sounding (a window with fewer than 20
soundings is predicted from a 2x wider window centred on it, for every windowed method alike).

    python -m slmnet.run_regional --runs runs/main_v3 --region mar_north --cov 0.02
"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np, torch
from scipy.ndimage import map_coordinates, distance_transform_edt
from . import core, models, evalkit, data_real, data_gmrt, classical as C
from .regions import REGIONS, TEST_REGIONS
from .run_eval import load_nets
from .predict import grid_windowed

SUB, MIN_SUB = 4, 8                  # lattice cell = 4 x 4 ETOPO cells; surveyed if >= 8 sub-cells have multibeam
KM_PER_CELL = 0.4633                 # 15 arc-seconds of latitude (longitude: times cos(latitude))


def fetch_region(name, cache_dir="data/regional"):
    """ETOPO depth (960, 960, positive down, row 0 = north) and the GMRT multibeam mask on the same lattice."""
    os.makedirs(cache_dir, exist_ok=True)
    f = os.path.join(cache_dir, f"{name}.npz")
    if os.path.exists(f):
        d = np.load(f); return d["depth"], d["surveyed"], json.loads(str(d["meta"]))
    reg = {r[0]: r for r in REGIONS}[name]
    lat0, lon0 = reg[2], reg[3]
    for k in range(6):                                                                   # the OPeNDAP server is sometimes busy
        try:
            z = data_real.read_window(lat0, lat0 + 4, lon0, lon0 + 4)[::-1].copy()      # rows north -> south
            break
        except OSError:
            if k == 5:
                raise
            time.sleep(10 + 20 * k)
    g, ln, ls, lw, le = data_gmrt.fetch(lat0, lon0, size=4)
    mb = data_gmrt.resample(g, ln, ls, lw, le, lat0, lon0, size=4)                     # (960, 960), NaN = not surveyed
    surveyed = np.isfinite(mb) & (-mb > 10)
    # ETOPO edge rows / columns that the OPeNDAP subset did not fill (e.g. the southernmost row) are cropped
    rows, cols = np.isfinite(z).all(1), np.isfinite(z).all(0)
    r0, r1 = np.argmax(rows), len(rows) - np.argmax(rows[::-1]); c0, c1 = np.argmax(cols), len(cols) - np.argmax(cols[::-1])
    z, surveyed = z[r0:r1, c0:c1], surveyed[r0:r1, c0:c1]
    assert np.isfinite(z).all(), "missing ETOPO cells inside the window"
    meta = dict(region=name, lat0=lat0, lon0=lon0, kind=reg[1], crop=[int(r0), int(r1), int(c0), int(c1)])
    np.savez_compressed(f, depth=(-z).astype(np.float32), surveyed=surveyed, meta=json.dumps(meta))
    return (-z).astype(np.float32), surveyed, meta


def draw_soundings(depth, surveyed, cov, seed=0):
    """Positions (cell units: column, row) and depths of soundings drawn inside the surveyed lattice cells."""
    ny, nx = depth.shape[0] // SUB, depth.shape[1] // SUB
    lat_cells = surveyed[:ny * SUB, :nx * SUB].reshape(ny, SUB, nx, SUB).sum((1, 3)) >= MIN_SUB
    rs = np.random.RandomState(seed)
    cand = np.flatnonzero(lat_cells.ravel())
    k = min(len(cand), int(round(cov * ny * nx)))
    pick = rs.choice(cand, k, replace=False)
    iy, ix = pick // nx, pick % nx
    cx = (ix + rs.uniform(0.01, 0.99, k)) * SUB
    cy = (iy + rs.uniform(0.01, 0.99, k)) * SUB
    val = map_coordinates(depth.astype(np.float64), [cy - 0.5, cx - 0.5], order=1, mode="nearest")
    return cx, cy, val, float(lat_cells.mean())


def gmt_whole(cx, cy, val, shape, T=0.25):
    """GMT surface over the whole window in one pass (unit square = the window)."""
    ny, nx = shape
    side = max(ny, nx)
    sb = core.SensorBatch(torch.tensor(np.stack([cx / side, cy / side], 1), dtype=torch.float32)[None],
                          torch.tensor(val, dtype=torch.float32)[None])
    out = C.Classical("gmt", T=T)(sb, side)[0, 0].cpu().numpy()
    return out[:ny, :nx]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs/main_v3"]); ap.add_argument("--region", default="mar_north")
    ap.add_argument("--cov", type=float, default=0.02); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/regional")
    a = ap.parse_args()
    assert a.region in TEST_REGIONS, "the demonstration must use a held-out test region"
    os.makedirs(a.out, exist_ok=True)
    if os.environ.get("SLM_MEM_FRAC"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["SLM_MEM_FRAC"]))
    depth, surveyed, meta = fetch_region(a.region)
    cx, cy, val, frac = draw_soundings(depth, surveyed, a.cov, a.seed)
    print(f"[regional] {a.region}: {surveyed.mean() * 100:.1f} % of 15\" cells surveyed, {frac * 100:.1f} % of lattice cells; "
          f"{len(val)} soundings", flush=True)
    nets = load_nets(a.runs)
    grids, times, res_windows = {}, {}, {}
    gridders = {"slm_net_fp": [evalkit.net_fn(n) for _, n in nets.get("slm_net_fp", [])],
                "slm_net": [evalkit.net_fn(n) for _, n in nets.get("slm_net", [])],
                "ok": [C.Classical("ok")], "ok_aniso": [C.Classical("ok_aniso")]}
    for name, fns in gridders.items():
        if not fns:
            continue
        t0 = time.time()
        grids[name], spread, info = grid_windowed(cx, cy, val, depth.shape, fns, device="cuda")
        times[name] = time.time() - t0
        if spread is not None:
            np.save(f"{a.out}/{a.region}_{name}_spread.npy", spread.astype(np.float32))
        print(f"[regional] {name}: {info['windows']} windows ({info['zoomed']} needed a wider context), {times[name]:.1f} s", flush=True)
        res_windows[name] = info
    t0 = time.time(); grids["gmt"] = gmt_whole(cx, cy, val, depth.shape); times["gmt"] = time.time() - t0
    # distance of every cell to the nearest sounding (km)
    occ = np.zeros(depth.shape, bool); occ[np.clip(cy.astype(int), 0, depth.shape[0] - 1), np.clip(cx.astype(int), 0, depth.shape[1] - 1)] = True
    coslat = np.cos(np.radians(meta["lat0"] + 2))
    dist_km = distance_transform_edt(~occ, sampling=(KM_PER_CELL, KM_PER_CELL * coslat))
    res = dict(meta, cov=a.cov, seed=a.seed, n_soundings=int(len(val)), surveyed_frac=float(surveyed.mean()), windows=res_windows,
               lattice_surveyed_frac=frac, near_km=5, far_km=20, share_far=float((dist_km > 20).mean()), methods={})
    common = np.logical_and.reduce([np.isfinite(g) for g in grids.values()])    # cells every method gridded (windows need >= 20 soundings)
    res["common_frac"] = float(common.mean())
    for name, g in grids.items():
        e = g - depth; ok = common
        res["methods"][name] = dict(rmse=float(np.sqrt(np.mean(e[ok] ** 2))), covered=float(np.isfinite(g).mean()),
                                    rmse_near=float(np.sqrt(np.mean(e[ok & (dist_km < 5)] ** 2))),
                                    rmse_far=float(np.sqrt(np.mean(e[ok & (dist_km > 20)] ** 2))), seconds=times[name])
        np.save(f"{a.out}/{a.region}_{name}.npy", g.astype(np.float32))
        print(f"[regional] {name:11s} RMSE {res['methods'][name]['rmse']:7.1f} m (near {res['methods'][name]['rmse_near']:6.1f}, "
              f"far {res['methods'][name]['rmse_far']:6.1f}); gridded {np.isfinite(g).mean() * 100:.1f} % of cells; {times[name]:.1f} s", flush=True)
    np.save(f"{a.out}/{a.region}_truth.npy", depth); np.savez(f"{a.out}/{a.region}_soundings.npz", cx=cx, cy=cy, val=val)
    json.dump(res, open(f"{a.out}/{a.region}.json", "w"), indent=1)
