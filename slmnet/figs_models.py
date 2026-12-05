"""Figures that need trained models: example reconstructions with error maps and ensemble uncertainty."""
from __future__ import annotations
import os
import numpy as np, torch
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from . import core, models, evalkit, plotstyle as ps, train
from .run_eval import load_nets, detail_index

DIV = LinearSegmentedColormap.from_list("div", [ps.BLUE, "#f7f7f7", ps.ORANGE])


def _shade(z, vmin, vmax):
    hs = ps.hillshade(z, exag=2.5)
    rgb = plt.get_cmap("Blues_r")(Normalize(vmin, vmax)(z))[..., :3]
    return np.clip(rgb * (0.45 + 0.55 * hs[..., None]), 0, 1)


def fig_examples(out, fns, split, picks, cov, strategy, seed=7, ens_fns=None):
    """picks: list of test-tile indices. Columns: truth+soundings, TPS error, SLM-Net error, ensemble sigma."""
    ps.setup()
    dev = split["tiles"].device
    ncol = 4 if ens_fns else 3
    fig, axs = plt.subplots(len(picks), ncol + 1, figsize=(ps.COL2, 1.55 * len(picks)), squeeze=False)
    for r, ti in enumerate(picks):
        g = torch.Generator(device=dev); g.manual_seed(seed + r)
        tile = split["tiles"][ti:ti + 1]
        sb, tgt = core.make_batch(tile, core.n_from_coverage(cov), strategy, 64, False, g)
        truth = tgt[0, 0].cpu().numpy()
        tps = fns["tps"](sb, 64)[0, 0].cpu().numpy(); slm = fns["slm"](sb, 64)[0, 0].cpu().numpy()
        lim = np.percentile(np.abs(np.concatenate([(tps - truth).ravel(), (slm - truth).ravel()])), 98)
        ax = axs[r, 0]; ax.imshow(_shade(truth, truth.min(), truth.max()), extent=(0, 1, 1, 0)); p = sb.pos[0].cpu().numpy()
        ax.scatter(p[:, 0], p[:, 1], s=1.6, c=ps.ORANGE, lw=0)
        ax.set_ylabel(f"{split['meta'][ti]['cls']}\n{truth.min():.0f}–{truth.max():.0f} m", fontsize=6.3)
        for c, (arr, t) in enumerate([(tps, "TPS"), (slm, "SLM-Net")]):
            a = axs[r, c + 1]; im = a.imshow(arr - truth, cmap=DIV, vmin=-lim, vmax=lim, extent=(0, 1, 1, 0))
            rm = np.sqrt(((arr - truth) ** 2).mean()); a.text(0.03, 0.96, f"RMSE {rm:.0f} m", transform=a.transAxes, fontsize=6, va="top", bbox=dict(fc="white", ec="none", pad=1, alpha=0.8))
            if r == 0:
                a.set_title(f"{t} error", fontsize=7)
        if ens_fns:
            P = torch.stack([f(sb, 64) for f in ens_fns]); sig = P.std(0)[0, 0].cpu().numpy(); mean = P.mean(0)[0, 0].cpu().numpy()
            a = axs[r, 3]; a.imshow(mean - truth, cmap=DIV, vmin=-lim, vmax=lim, extent=(0, 1, 1, 0))
            a.text(0.03, 0.96, f"RMSE {np.sqrt(((mean-truth)**2).mean()):.0f} m", transform=a.transAxes, fontsize=6, va="top", bbox=dict(fc="white", ec="none", pad=1, alpha=0.8))
            a = axs[r, 4]; a.imshow(sig, cmap="magma_r", extent=(0, 1, 1, 0))
            if r == 0:
                axs[r, 3].set_title("Ensemble-mean error", fontsize=7); a.set_title("Ensemble spread $\\sigma$", fontsize=7)
        if r == 0:
            axs[r, 0].set_title("Truth + soundings", fontsize=7)
        for a in axs[r]:
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for s in a.spines.values():
                s.set_visible(True); s.set_color(ps.INK2); s.set_linewidth(0.5)
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    fig.savefig(out); plt.close(fig)


def pick_tiles(split, classes=("trench", "ridge", "margin", "seamount")):
    det = detail_index(split["tiles"]); idx = []
    for c in classes:
        cand = [i for i, m in enumerate(split["meta"]) if m["cls"] == c]
        if cand:
            idx.append(cand[int(np.argsort(det[cand])[-max(1, len(cand) // 3)])])      # a fairly detailed tile of that class
    return idx


if __name__ == "__main__":
    import sys
    runs = sys.argv[1:] or ["runs/main"]
    data = train.load_split("cuda"); test = data["test"]
    nets = load_nets(runs)["slm_net"]
    fns = {"tps": lambda sb, R: models.tps_grid(sb.pos, sb.vn, R) * sb.sd[:, :, None, None] + sb.mu[:, :, None, None], "slm": evalkit.tta_fn(evalkit.net_fn(nets[0][1]))}
    ens = [evalkit.net_fn(n) for _, n in nets] if len(nets) > 1 else None
    os.makedirs("outputs/figures", exist_ok=True)
    picks = pick_tiles(test)
    fig_examples("outputs/figures/fig_examples_tracks.pdf", fns, test, picks[:3], 0.02, "transect", ens_fns=ens)
    fig_examples("outputs/figures/fig_examples_random.pdf", fns, test, picks[:3], 0.05, "random", ens_fns=ens)
    print("ok", picks)
