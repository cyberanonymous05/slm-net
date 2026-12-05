import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from . import plotstyle as ps


def box(ax, x, y, w, h, text, fc, ec, fs=6.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.025", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=ps.INK, fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color=None, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=7, lw=0.9, color=color or ps.INK2, connectionstyle=f"arc3,rad={rad}"))


def fig_architecture(out):
    plt = ps.setup()
    fig, ax = plt.subplots(figsize=(ps.COL2, 2.55))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.6); ax.axis("off"); ax.grid(False)
    LB, LE = "#dbeafc", ps.BLUE            # learned modules
    FB, FE = "#fde5d6", ps.ORANGE          # fixed / classical operations
    DB, DE = "#efefef", ps.GREY            # data
    # data in (point cloud inset)
    rng = np.random.RandomState(4)
    ax.add_patch(FancyBboxPatch((0.05, 1.45), 1.25, 1.25, boxstyle="round,pad=0.01,rounding_size=0.025", fc="white", ec=DE, lw=0.8))
    p = rng.rand(26, 2); ax.scatter(0.15 + p[:, 0] * 1.05, 1.55 + p[:, 1] * 1.05, s=5, c=ps.ORANGE, lw=0, zorder=3)
    ax.text(0.68, 2.82, "Soundings\n$\\{(\\mathbf{p}_i,d_i)\\}_{i\\leq N}$", ha="center", va="bottom", fontsize=6.6)
    box(ax, 0.05, 0.75, 1.25, 0.5, "normalise with\nsounding $\\mu,\\sigma$", FB, FE, 6)
    arrow(ax, 0.68, 1.45, 0.68, 1.27)
    # encoder
    box(ax, 1.75, 1.55, 1.55, 1.2, "Graph-attention\nencoder\n$\\times3$, $k$-NN graph\nrel. geometry in\nspacing units", LB, LE, 6.4, False)
    arrow(ax, 1.3, 2.15, 1.75, 2.15)
    arrow(ax, 0.68, 0.75, 0.68, 0.45); ax.text(0.68, 0.3, "$\\tilde v_i=(d_i-\\mu)/\\sigma$", ha="center", fontsize=6.2)
    # scatter
    box(ax, 3.75, 1.55, 1.45, 1.2, "Scatter-to-grid\n$k_s=8$ nearest\nsoundings,\nlearned weights", LB, LE, 6.4)
    arrow(ax, 3.3, 2.15, 3.75, 2.15)
    ax.text(3.52, 2.28, "$\\mathbf{h}_i$", ha="center", fontsize=6.4)
    # query grid
    box(ax, 3.75, 0.55, 1.45, 0.65, "output grid $R\\times R$\n(any $R$)", DB, DE, 6.2)
    arrow(ax, 4.47, 1.2, 4.47, 1.55)
    # TPS base
    box(ax, 5.7, 0.55, 1.55, 0.65, "Thin-plate-spline\nbase surface $s$", FB, FE, 6.3)
    arrow(ax, 5.2, 0.87, 5.7, 0.87)
    arrow(ax, 0.68, 0.45, 0.68, 0.12, style="-"); arrow(ax, 0.68, 0.12, 5.55, 0.12, style="-"); arrow(ax, 5.55, 0.12, 5.55, 0.78)
    # concat + FNO
    box(ax, 5.7, 1.55, 1.55, 1.2, "Fourier neural\noperator\n$\\times4$, $16\\times16$ modes\nreflect padding", LB, LE, 6.4)
    arrow(ax, 5.2, 2.15, 5.7, 2.15)
    arrow(ax, 6.47, 1.2, 6.47, 1.55); ax.text(6.55, 1.38, "$[\\,s,\\ r_{nn},\\ x,\\ y\\,]$", fontsize=5.8, va="center")
    # residual
    ax.add_patch(plt.Circle((7.9, 2.15), 0.2, fc="white", ec=ps.INK2, lw=0.9)); ax.text(7.9, 2.15, "+", ha="center", va="center", fontsize=10)
    arrow(ax, 7.25, 2.15, 7.7, 2.15); ax.text(7.47, 2.28, "$r$", ha="center", fontsize=6.4)
    arrow(ax, 7.25, 0.87, 7.9, 0.87, style="-"); arrow(ax, 7.9, 0.87, 7.9, 1.95)
    # output surface
    x = np.linspace(0, 1, 40); X, Y = np.meshgrid(x, x)
    Z = np.sin(5 * X) * np.cos(4 * Y) + 0.4 * np.sin(11 * X + 3 * Y)
    ax.imshow(Z, extent=(8.55, 9.85, 1.5, 2.8), cmap="Blues_r", zorder=2, aspect="auto"); ax.set_xlim(0, 10); ax.set_ylim(0, 3.6)
    arrow(ax, 8.1, 2.15, 8.55, 2.15)
    ax.text(9.2, 2.9, "Depth map\n$\\hat d=\\mu+\\sigma\\,\\tilde u$", ha="center", va="bottom", fontsize=6.6)
    ax.text(9.2, 1.3, "same weights for\n$R=64,128,256$", ha="center", va="top", fontsize=6.2, color=ps.INK2)
    # legend
    for i, (fc, ec, t) in enumerate([(LB, LE, "learned"), (FB, FE, "fixed / classical"), (DB, DE, "data")]):
        ax.add_patch(FancyBboxPatch((0.1 + i * 1.9, 3.3), 0.28, 0.17, boxstyle="round,pad=0.005,rounding_size=0.02", fc=fc, ec=ec, lw=0.8)); ax.text(0.45 + i * 1.9, 3.385, t, va="center", fontsize=6.4)
    fig.savefig(out); plt.close(fig)


if __name__ == "__main__":
    fig_architecture("outputs/figures/fig_architecture.pdf")
