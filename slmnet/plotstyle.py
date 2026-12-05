"""Figure style: fixed colour per method across the whole paper (validated categorical palette, adjacent-pair CVD dE >= 11.8)."""
import matplotlib as mpl
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
INK, INK2, GRID, GREY = "#191919", "#666666", "#e6e6e6", "#8c8c8c"

# key -> (label, colour, marker, linestyle)
METHODS = {
    "slm_net": ("SLM-Net", BLUE, "o", "-"),
    "slm_net+tta": ("SLM-Net (+TTA)", BLUE, "o", "-"),
    "slm_net_ens": ("SLM-Net (ensemble)", BLUE, "o", "-"),
    "tps": ("TPS (local, SciPy)", GREY, "s", "--"),
    "tps_gpu": ("Thin-plate spline", ORANGE, "s", "--"),
    "ok": ("Ordinary kriging", AQUA, "^", "-."),
    "ok_aniso": ("Anisotropic kriging", AQUA, "v", ":"),
    "uk": ("Universal kriging", GREY, "<", "-."),
    "gmt": ("GMT surface (tension)", GREY, "P", "-."),
    "idw": ("IDW", YELLOW, "v", ":"),
    "linear": ("Linear (Delaunay)", GREY, "x", ":"),
    "nearest": ("Nearest neighbour", GREY, "+", ":"),
    "unet": ("U-Net", MAGENTA, "D", "-"),
    "anp": ("Attentive NP", GREEN, "P", "--"),
    "gnn_only": ("GNN-only", VIOLET, "X", "-"),
    "fno_only": ("FNO-only", RED, "*", "--"),
}


def label(k):
    return METHODS.get(k, (k,))[0]


def style(k):
    m = METHODS.get(k)
    return dict(color=m[1], marker=m[2], ls=m[3]) if m else dict(color=GREY, marker=".", ls="-")


def setup():
    mpl.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "axes.titleweight": "bold",
        "legend.fontsize": 6.8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 1.4, "lines.markersize": 4.2, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    return plt


COL1, COL2 = 3.5, 7.2    # inches (Elsevier single / double column)


def hillshade(z, dx=1.0, azim=315, alt=45, exag=3.0):
    import numpy as np
    gy, gx = np.gradient(-z * exag, dx)
    sl = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    asp = np.arctan2(-gx, gy)
    az, al = np.deg2rad(360 - azim + 90), np.deg2rad(alt)
    hs = np.sin(al) * np.sin(sl) + np.cos(al) * np.cos(sl) * np.cos(az - asp)
    return np.clip(hs, 0, 1)
