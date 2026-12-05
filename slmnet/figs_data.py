"""Figures that need only the data (study area, survey geometries).

    python -m slmnet.figs_data          # writes outputs/figures/fig_study_area.pdf and fig_geometries.pdf
Coastlines come from GMT's GSHHG database (``gmt coast``) when GMT is installed; without it the map is drawn without them.
"""
import os, shutil, subprocess
import numpy as np, torch
from . import core, plotstyle as ps
from .data_real import load, CACHE_EXTRA, CACHE_EXTRA2


def _coastlines():
    """List of (lon, lat) arrays of crude GSHHG shorelines, or [] if GMT is not available."""
    gmt = os.environ.get("SLM_GMT") or shutil.which("gmt")
    if not gmt:
        return []
    r = subprocess.run([gmt, "coast", "-R-180/180/-78/84", "-Dc", "-A20000", "-W", "-M"], capture_output=True, text=True)
    segs, cur = [], []
    for line in r.stdout.splitlines():
        if line.startswith(">"):
            if len(cur) > 1:
                segs.append(np.array(cur))
            cur = []
        else:
            x, y = line.split()[:2]; cur.append((float(x), float(y)))
    if len(cur) > 1:
        segs.append(np.array(cur))
    return segs


def _centres(meta, sel=lambda m: True):
    """Mean (lon, lat) of the tiles of each window / region."""
    acc = {}
    for m in meta:
        if sel(m):
            acc.setdefault(m["region"], []).append((m["lon"], m["lat"]))
    return np.array([np.mean(v, 0) for v in acc.values()]) if acc else np.zeros((0, 2))


def fig_study_area(out):
    plt = ps.setup()
    from . import data_confirm, data_gmrt
    _, m0 = load(); _, m1 = load(os.path.abspath(CACHE_EXTRA))
    e2 = np.load(os.path.abspath(CACHE_EXTRA2), allow_pickle=False); import json; m2 = json.loads(str(e2["meta"]))
    _, mc = data_confirm.loadc()
    _, _, mg = data_gmrt.load()
    groups = [
        ("Training", _centres(m0 + m1 + m2, lambda m: m["split"] == "train"), ps.GREY, "o", 5, 0.55),
        ("Validation", _centres(m0, lambda m: m["split"] == "val"), ps.GREEN, "s", 16, 0.95),
        ("Curated test", _centres(m0, lambda m: m["split"] == "test"), ps.BLUE, "^", 20, 0.95),
        ("Random-ocean test", _centres(mc), ps.ORANGE, "o", 13, 0.95),
        ("Multibeam test", _centres(mg), ps.VIOLET, "D", 13, 0.95),
    ]
    fig, ax = plt.subplots(figsize=(ps.COL2, 3.3))
    for s in _coastlines():
        ax.plot(s[:, 0], s[:, 1], color="#b3b3b3", lw=0.35, zorder=1)
    for lab, pts, c, mk, sz, al in groups:
        ax.scatter(pts[:, 0], pts[:, 1], s=sz, c=c, marker=mk, alpha=al, lw=0.3 if mk != "o" or sz > 6 else 0,
                   edgecolors="white", label=f"{lab} ({len(pts)} windows)", zorder=2 if lab == "Training" else 3)
    ax.set_xlim(-180, 180); ax.set_ylim(-75, 80); ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    ax.set_xticks(range(-180, 181, 60)); ax.set_yticks(range(-60, 81, 30))
    ax.set_aspect("equal"); ax.grid(True, lw=0.3)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.17), handletextpad=0.3, columnspacing=1.2)
    fig.savefig(out); plt.close(fig)


def fig_geometries(out, device="cpu"):
    plt = ps.setup()
    from . import data_footprints
    tiles, meta = load()
    idx = [i for i, m in enumerate(meta) if m["region"] == "mariana_trench"][4]
    z = torch.tensor(tiles[idx])[None, None].to(device)
    bank, _ = data_footprints.heldout_bank(("test", "confirm"))
    core.set_footprints(torch.tensor(bank, device=device))
    fig, axs = plt.subplots(1, 6, figsize=(ps.COL2, 1.55))
    names = {"random": "Random", "uniform": "Stratified", "clustered": "Clustered", "transect": "Ship tracks",
             "swath": "Swaths", "footprint": "Real footprint"}
    from matplotlib.colors import LightSource
    dep = tiles[idx].astype(float)
    hs = LightSource(azdeg=315, altdeg=40).shade(dep, cmap=plt.get_cmap("Blues_r"), blend_mode="soft", vert_exag=0.02,
                                                  vmin=np.percentile(dep, 1), vmax=np.percentile(dep, 99))
    for ax, s in zip(axs, core.STRATEGIES + ("footprint",)):
        g = torch.Generator(device=device); g.manual_seed(3)
        sb, _ = core.make_batch(z, core.n_from_coverage(0.05), s, 64, False, g)
        ax.imshow(hs, extent=(0, 1, 1, 0), interpolation="bilinear")
        p = sb.pos[0].cpu().numpy()
        ax.scatter(p[:, 0], p[:, 1], s=1.8, c=ps.ORANGE, lw=0)
        ax.set_title(names[s], fontsize=7); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(ps.INK2)
    fig.savefig(out); plt.close(fig)


if __name__ == "__main__":
    os.makedirs("outputs/figures", exist_ok=True)
    fig_study_area("outputs/figures/fig_study_area.pdf"); fig_geometries("outputs/figures/fig_geometries.pdf")
    print("ok")
