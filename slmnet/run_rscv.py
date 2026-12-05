"""Real-survey cross-validation (RSCV). Protocol: results/rscv_protocol.md (fixed before any method was run on these data).

Inputs are real multibeam-surveyed lattice cells of a held-out tile, targets are the surveyed cells of held-out 15 km blocks
(5 folds). Every method sees identical inputs; errors are measured only at surveyed cells (measured depth, no altimetry).

    python -m slmnet.run_rscv --runs runs/main --out results/rscv
"""
from __future__ import annotations
import argparse, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, torch
from . import data_rscv, core, classical as C
from .run_eval import load_nets, methods_for

NB, NF = 8, 5          # 8 x 8 blocks of 8 x 8 lattice cells, 5 folds


def fold_map(tile_index: int) -> np.ndarray:
    rng = np.random.RandomState(tile_index)
    f = np.arange(NB * NB) % NF
    rng.shuffle(f)
    return np.kron(f.reshape(NB, NB), np.ones((core.G // NB, core.G // NB), dtype=int))


def tasks(mask, depth, meta):
    """One task per (qualifying tile, fold): input cells, target cells."""
    out = []
    for t, m in enumerate(meta):
        if not m["qualifies"]:
            continue
        fm = fold_map(t)
        for k in range(NF):
            inp = mask[t] & (fm != k); tgt = mask[t] & (fm == k)
            if inp.sum() < 8 or tgt.sum() == 0:
                continue
            iy, ix = np.nonzero(inp)
            pos = np.stack([(ix + 0.5) / core.G, (iy + 0.5) / core.G], 1).astype(np.float32)
            out.append(dict(t=t, fold=k, pos=pos, val=depth[t][inp].astype(np.float32), tgt=tgt, truth=depth[t][tgt]))
    return out


def _warm_linalg(device):
    """torch initialises its CUDA linear-algebra back-ends lazily, and that first call is not thread-safe ("lazy wrapper
    should be called at most once"): make the calls the gridders use once in the main thread, before any thread pool."""
    if str(device).startswith("cuda") and torch.cuda.is_available():
        for dt in (torch.float32, torch.float64):
            A = (torch.eye(4, device=device, dtype=dt) * 2 + 0.1)[None]
            b = torch.ones(1, 4, 1, device=device, dtype=dt)
            torch.linalg.solve_ex(A, b); torch.linalg.pinv(A); torch.linalg.solve(A, b)
        torch.cuda.synchronize()


def run(methods, tk, device="cuda", threads=6):
    """Returns per-(tile, method, seed) sums of squared / absolute errors over all folds."""
    acc = {}
    _warm_linalg(device)

    def one(fn, task):
        sb = core.SensorBatch(torch.tensor(task["pos"], device=device)[None], torch.tensor(task["val"], device=device)[None])
        with torch.no_grad():
            p = fn(sb, core.G)[0, 0].float().cpu().numpy()
        e = p[task["tgt"]] - task["truth"]
        return float((e ** 2).sum()), float(np.abs(e).sum()), int(e.size)

    for label, seed, fn in methods:
        t0 = time.time()
        if isinstance(fn, C.Classical) and fn.kind != "idw":        # CPU-bound classical methods: run tile-folds concurrently
            with ThreadPoolExecutor(threads) as ex:
                res = list(ex.map(lambda task: one(fn, task), tk))
        else:
            res = [one(fn, task) for task in tk]
        for task, (se, ae, n) in zip(tk, res):
            a = acc.setdefault((task["t"], label, seed), [0.0, 0.0, 0])
            a[0] += se; a[1] += ae; a[2] += n
        print(f"[rscv] {label} s{seed} done ({time.time()-t0:.0f}s)", flush=True)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs/main"]); ap.add_argument("--which", default="")
    ap.add_argument("--classical", default="nearest,linear,idw,tps,ok,uk,tps_gpu,gmt,ok_aniso")
    ap.add_argument("--no_classical", action="store_true"); ap.add_argument("--only_classical", action="store_true")
    ap.add_argument("--out", default="results/rscv"); ap.add_argument("--tag", default="")
    ap.add_argument("--sets", default="test,confirm,val", help="restrict to these tile sets (e.g. val, for decisions)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mask, depth, meta = data_rscv.load()
    sets = set(a.sets.split(","))
    tk = [t for t in tasks(mask, depth, meta) if meta[t["t"]]["set"] in sets]
    q = [m for m in meta if m["qualifies"]]
    print(f"[rscv] {len(q)} qualifying tiles, {len(tk)} tile-folds", flush=True)
    nets = {} if a.only_classical else load_nets(a.runs)
    which = [w for w in a.which.split(",") if w]
    ms = methods_for(nets, which, ens=True, tta=False, classical_set=() if a.no_classical else tuple(a.classical.split(",")))
    acc = run(ms, tk)
    rows = []
    for (t, label, seed), (se, ae, n) in acc.items():
        m = meta[t]
        rows.append(dict(set=m["set"], region=m["region"], tile=t, lat=m["lat"], lon=m["lon"], frac=m["frac"], method=label, seed=seed,
                         n_targets=n, rmse=np.sqrt(se / n), mae=ae / n))
    out = f"{a.out}/rscv{a.tag}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("[rscv] wrote", out, flush=True)


if __name__ == "__main__":
    main()
