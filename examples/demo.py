"""Reconstruct a seafloor tile from a handful of simulated soundings and compare with the classical baselines.

    python examples/demo.py --ckpt runs/main/slm_net_s0.pt --coverage 0.03 --geometry transect --out demo.png

Works on CPU (a few seconds) or GPU. Needs the cached ETOPO tiles (python -m slmnet.data_real) or falls back to a
procedural terrain.
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from slmnet import core, models, evalkit, synth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/main/slm_net_s0.pt")
    ap.add_argument("--coverage", type=float, default=0.03, help="fraction of a 64x64 lattice, e.g. 0.03 = 123 soundings")
    ap.add_argument("--geometry", default="transect", choices=list(core.STRATEGIES))
    ap.add_argument("--res", type=int, default=128, help="output grid size (any value, the model is resolution-free)")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="demo.png")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    cache = os.path.join(os.path.dirname(__file__), "..", "data", "etopo", "tiles_256.npz")
    if os.path.exists(cache):
        from slmnet.data_real import load
        tiles, meta = load(cache); i = [k for k, m in enumerate(meta) if m["split"] == "test"][a.seed]
        tile = torch.tensor(tiles[i:i + 1], dtype=torch.float32)[:, None].to(dev); title = f"ETOPO tile ({meta[i]['region']})"
    else:
        tile = synth.generate(1, 256, dev, a.seed)[:, None] if synth.generate(1, 256, dev, a.seed).ndim == 3 else synth.generate(1, 256, dev, a.seed); title = "procedural terrain"
    g = torch.Generator(device=dev); g.manual_seed(a.seed)
    sb, truth = core.make_batch(tile, core.n_from_coverage(a.coverage), a.geometry, a.res, False, g)   # soundings are read from the full-res tile

    net = models.build("slm_net").to(dev).eval()
    ck = torch.load(a.ckpt, map_location=dev); net.load_state_dict(ck["ema"])
    with torch.no_grad():
        pred = evalkit.tta_fn(evalkit.net_fn(net))(sb, a.res)
        tps = (models.tps_grid(sb.pos, sb.vn, a.res) * sb.sd[:, :, None, None] + sb.mu[:, :, None, None])
    t, p, q = truth[0, 0].cpu().numpy(), pred[0, 0].cpu().numpy(), tps[0, 0].cpu().numpy()
    rm = lambda x: float(np.sqrt(((x - t) ** 2).mean()))
    print(f"{sb.pos.shape[1]} soundings, {a.geometry}, output {a.res}x{a.res}:  SLM-Net RMSE {rm(p):.1f} m   thin-plate spline RMSE {rm(q):.1f} m")

    fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))
    lim = np.percentile(np.abs(np.concatenate([(p - t).ravel(), (q - t).ravel()])), 98)
    ax[0].imshow(t, cmap="Blues_r"); pts = sb.pos[0].cpu().numpy() * a.res; ax[0].scatter(pts[:, 0], pts[:, 1], s=4, c="tab:orange"); ax[0].set_title(f"{title}\n{sb.pos.shape[1]} soundings")
    ax[1].imshow(p, cmap="Blues_r", vmin=t.min(), vmax=t.max()); ax[1].set_title("SLM-Net")
    ax[2].imshow(p - t, cmap="coolwarm", vmin=-lim, vmax=lim); ax[2].set_title(f"SLM-Net error (RMSE {rm(p):.0f} m)")
    ax[3].imshow(q - t, cmap="coolwarm", vmin=-lim, vmax=lim); ax[3].set_title(f"TPS error (RMSE {rm(q):.0f} m)")
    for x in ax: x.axis("off")
    fig.tight_layout(); fig.savefig(a.out, dpi=150); print("saved", a.out)


if __name__ == "__main__":
    main()
