"""Case-study figure on REAL survey data (real-survey cross-validation): a held-out test tile with real multibeam coverage.

Row 1: measured multibeam cells (inputs of one fold and its held-out 15 km blocks), the ETOPO 2022 grid for context.
Row 2: gridded surfaces from the inputs (SLM-Net, SLM-Net-FP, ordinary kriging, GMT surface).
Row 3: errors at the held-out measured cells.
The tile is chosen automatically, before looking at any method's result on it: the qualifying curated-test tile whose surveyed
fraction is closest to the median of the qualifying test tiles (ties: larger number of targets).

    python -m slmnet.fig_case --runs runs/main_v3
"""
from __future__ import annotations
import argparse, os
import numpy as np, torch
from . import data_rscv, run_rscv, core, train, models, evalkit, classical as C, plotstyle as PS
from .run_eval import load_nets


def pick_tile(meta, tk):
    q = [i for i, m in enumerate(meta) if m["qualifies"] and m["set"] == "test"]
    med = np.median([meta[i]["frac"] for i in q])
    ntg = {i: sum(int(t["tgt"].sum()) for t in tk if t["t"] == i) for i in q}
    return min(q, key=lambda i: (abs(meta[i]["frac"] - med), -ntg[i]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs/main_v3"]); ap.add_argument("--out", default="outputs/figures/fig_case.pdf")
    ap.add_argument("--fold", type=int, default=0)
    a = ap.parse_args()
    plt = PS.setup()
    mask, depth, meta = data_rscv.load()
    tk = run_rscv.tasks(mask, depth, meta)
    t = pick_tile(meta, tk)
    task = [x for x in tk if x["t"] == t and x["fold"] == a.fold][0]
    sb = core.SensorBatch(torch.tensor(task["pos"], device="cuda")[None], torch.tensor(task["val"], device="cuda")[None])
    nets = load_nets(a.runs)
    meths = {}
    for n in ("slm_net", "slm_net_fp", "slm_net_fpt"):
        if n in nets:
            fns = [evalkit.net_fn(m) for _, m in nets[n]]
            meths[n] = (lambda fns: (lambda s, R: torch.stack([f(s, R) for f in fns]).mean(0)))(fns)
    meths["ok"] = C.Classical("ok"); meths["gmt"] = C.Classical("gmt")
    with torch.no_grad():
        pred = {k: f(sb, 64)[0, 0].float().cpu().numpy() for k, f in meths.items()}
    # ETOPO grid of the same tile (context only), at the 64 x 64 lattice
    d = train.load_split("cpu"); m_ = meta[t]
    split = d[m_["set"]] if m_["set"] in d else None
    etopo = None
    if split is not None:
        tiles = split["tiles"][m_["idx"]:m_["idx"] + 1]
        etopo = torch.nn.functional.avg_pool2d(tiles, 4)[0, 0].numpy()
    inp = np.full((64, 64), np.nan); inp[mask[t] & ~task["tgt"]] = depth[t][mask[t] & ~task["tgt"]]
    tgt = np.full((64, 64), np.nan); tgt[task["tgt"]] = depth[t][task["tgt"]]
    vmin, vmax = np.nanpercentile(depth[t], 1), np.nanpercentile(depth[t], 99)
    names = {"slm_net": "SLM-Net", "slm_net_fp": "SLM-Net-FP", "slm_net_fpt": "SLM-Net-FPT", "ok": "Ordinary kriging", "gmt": "GMT surface"}
    cols = list(pred)
    fig, ax = plt.subplots(3, len(cols), figsize=(PS.COL2, PS.COL2 * 0.78))
    cm = "viridis_r"
    ax[0, 0].imshow(inp, cmap=cm, vmin=vmin, vmax=vmax); ax[0, 0].set_title("Input soundings (multibeam)", fontsize=7)
    ax[0, 1].imshow(tgt, cmap=cm, vmin=vmin, vmax=vmax); ax[0, 1].set_title("Held-out measured cells", fontsize=7)
    if etopo is not None and len(cols) > 2:
        ax[0, 2].imshow(etopo, cmap=cm, vmin=vmin, vmax=vmax); ax[0, 2].set_title("ETOPO 2022 (context)", fontsize=7)
    for j, k in enumerate(cols):
        ax[1, j].imshow(pred[k], cmap=cm, vmin=vmin, vmax=vmax); ax[1, j].set_title(names[k], fontsize=7)
        err = np.full((64, 64), np.nan); err[task["tgt"]] = pred[k][task["tgt"]] - depth[t][task["tgt"]]
        rm = np.sqrt(np.nanmean(err ** 2))
        im = ax[2, j].imshow(err, cmap="RdBu_r", vmin=-300, vmax=300); ax[2, j].set_title(f"Error, RMSE {rm:.0f} m", fontsize=7)
    for x in ax.flat:
        x.set_xticks([]); x.set_yticks([]); x.grid(False)
    for j in range(3, len(cols)):
        ax[0, j].axis("off")
    fig.colorbar(im, ax=ax[2, :].tolist(), shrink=0.8, label="Prediction - measured (m)")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out); plt.close(fig)
    print(f"[case] tile {t} ({m_['set']} {m_['region']}, lat {m_['lat']:.2f}, lon {m_['lon']:.2f}, surveyed {100 * m_['frac']:.1f} %), "
          f"fold {a.fold}, {len(task['val'])} inputs, {int(task['tgt'].sum())} targets -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
