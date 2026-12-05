"""Turn result CSVs into paper figures / LaTeX tables / numeric macros.  python -m slmnet.make_assets"""
from __future__ import annotations
import glob, json, os
import numpy as np, pandas as pd
from . import analysis as A, plotstyle as ps

OUT_FIG, OUT_TAB = "outputs/figures", "outputs/tables"
MAIN_METHODS = ["slm_net", "tps_gpu", "ok", "idw", "unet", "anp"]
COVS = [0.005, 0.01, 0.02, 0.05, 0.10]
STRATS = ["random", "uniform", "clustered", "transect", "swath"]
STRAT_NAME = {"random": "Random", "uniform": "Stratified", "clustered": "Clustered", "transect": "Ship tracks", "swath": "Swaths",
              "footprint": "Real survey footprints"}


def load_eval(exp):
    fs = glob.glob(f"results/eval_*/{exp}.csv")
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    if "snr" not in df:
        df["snr"] = np.nan
    df["snr"] = df["snr"].replace([np.inf, -np.inf], np.nan)
    return df


def fmt(x, d=1):
    return f"{x:.{d}f}"


# ----------------------------------------------------------------------------- figures
def fig_main(df, out):
    plt = ps.setup()
    fig, axs = plt.subplots(1, 5, figsize=(ps.COL2, 2.0), sharey=False)
    S = A.summary(df[df.R == 64], "rmse", by=["cov", "strategy"])
    for ax, st in zip(axs, STRATS):
        for m in MAIN_METHODS:
            g = S[(S.method == m) & (S.strategy == st)].sort_values("cov")
            if g.empty:
                continue
            sty = ps.style(m)
            ax.plot(g["cov"] * 100, g["mean"], color=sty["color"], marker=sty["marker"], ls=sty["ls"], label=ps.label(m), zorder=3 if m == "slm_net" else 2)
            ax.fill_between(g["cov"] * 100, g["lo"], g["hi"], color=sty["color"], alpha=0.12, lw=0)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([0.5, 1, 2, 5, 10]); ax.set_xticklabels(["0.5", "1", "2", "5", "10"])
        ax.minorticks_off(); ax.set_title(STRAT_NAME[st], fontsize=7.5); ax.set_xlabel("Coverage (%)")
    axs[0].set_ylabel("RMSE (m, region mean)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.12))
    fig.subplots_adjust(wspace=0.32)
    fig.savefig(out); plt.close(fig)


def fig_gain(df, out, method="slm_net", ref="tps_gpu"):
    plt = ps.setup()
    P = A.paired_vs(df[df.R == 64], ref=ref, metric="rmse", by=["cov", "strategy"])
    P = P[P.method == method]
    M = np.full((len(STRATS), len(COVS)), np.nan); sig = np.zeros_like(M, bool)
    for i, s in enumerate(STRATS):
        for j, c in enumerate(COVS):
            r = P[(P.strategy == s) & (np.isclose(P["cov"], c))]
            if len(r):
                M[i, j] = r.rel_change_pct.iloc[0]; sig[i, j] = r.hi.iloc[0] < 0
    fig, ax = plt.subplots(figsize=(ps.COL1, 1.9))
    vmax = np.nanmax(np.abs(M))
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("div", [ps.BLUE, "#f2f2f2", ps.ORANGE])
    im = ax.imshow(M, cmap=cm, vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.0f}" + ("*" if sig[i, j] else ""), ha="center", va="center", fontsize=7, color=ps.INK)
    ax.set_xticks(range(len(COVS))); ax.set_xticklabels([f"{c*100:g}" for c in COVS]); ax.set_yticks(range(len(STRATS))); ax.set_yticklabels([STRAT_NAME[s] for s in STRATS])
    ax.set_xlabel("Sounding coverage (%)"); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label("RMSE change vs. TPS (%)", fontsize=7); cb.outline.set_visible(False)
    fig.savefig(out); plt.close(fig)


def fig_class(df, out, method="slm_net", ref="tps_gpu", conds=((0.05, "random"), (0.02, "clustered"), (0.05, "transect"))):
    plt = ps.setup()
    classes = ["margin", "ridge", "trench", "seamount", "abyssal", "fracture"]
    fig, ax = plt.subplots(figsize=(ps.COL1, 2.2))
    w = 0.26
    cols = [ps.BLUE, ps.GREEN, ps.VIOLET]
    for k, (c, s) in enumerate(conds):
        d = df[(df.R == 64) & np.isclose(df["cov"], c) & (df.strategy == s)]
        vals = []
        for cl in classes:
            sub = d[d.cls == cl]
            r = A.region_level(sub, "rmse", by=["cov", "strategy"])
            a = r[r.method == method].set_index("region").rmse; b = r[r.method == ref].set_index("region").rmse
            vals.append((a.mean() - b.mean()) / b.mean() * 100)
        ax.bar(np.arange(len(classes)) + (k - 1) * w, vals, w * 0.92, color=cols[k], label=f"{c*100:g}% {STRAT_NAME[s].lower()}")
    ax.axhline(0, color=ps.INK2, lw=0.6)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels([c.capitalize() for c in classes], rotation=30, ha="right")
    ax.set_ylabel("RMSE change vs. TPS (%)"); ax.legend(loc="lower right", fontsize=6.3)
    fig.savefig(out); plt.close(fig)


def fig_res(df, out):
    plt = ps.setup()
    fig, axs = plt.subplots(1, 2, figsize=(ps.COL2 * 0.7, 2.1))
    for ax, (c, s) in zip(axs, [(0.05, "random"), (0.05, "transect")]):
        d = df[np.isclose(df["cov"], c) & (df.strategy == s)]
        S = A.summary(d, "rmse", by=["R"])
        for m in ["slm_net", "tps_gpu", "ok", "idw", "unet", "anp"]:
            g = S[S.method == m].sort_values("R")
            if len(g) < 2:
                continue
            sty = ps.style(m)
            ax.plot(g.R, g["mean"], label=ps.label(m), color=sty["color"], marker=sty["marker"], ls=sty["ls"])
        ax.set_xscale("log", base=2); ax.set_xticks([64, 128, 256]); ax.set_xticklabels(["64", "128", "256"]); ax.minorticks_off()
        ax.set_xlabel("Output grid (cells per side)"); ax.set_title(f"{c*100:g}% {STRAT_NAME[s].lower()}", fontsize=7.5)
    axs[0].set_ylabel("RMSE (m)"); h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.1))
    fig.savefig(out); plt.close(fig)


def fig_noise(df, out):
    plt = ps.setup()
    fig, axs = plt.subplots(1, 2, figsize=(ps.COL2 * 0.7, 2.1), sharey=False)
    for ax, c in zip(axs, (0.02, 0.05)):
        d = df[np.isclose(df["cov"], c) & (df.strategy == "random") & (df.R == 64)].copy()
        d["snr"] = d["snr"].fillna(60.0)
        S = A.summary(d, "rmse", by=["snr"])
        for m in ["slm_net", "tps_gpu", "ok", "idw", "unet", "anp"]:
            g = S[S.method == m].sort_values("snr")
            if g.empty:
                continue
            sty = ps.style(m)
            ax.plot(g.snr, g["mean"], label=ps.label(m), color=sty["color"], marker=sty["marker"], ls=sty["ls"])
        ax.set_xticks([10, 20, 30, 60]); ax.set_xticklabels(["10", "20", "30", "no noise"]); ax.set_xlabel("Sounding SNR (dB)"); ax.set_title(f"{c*100:g}% random", fontsize=7.5)
    axs[0].set_ylabel("RMSE (m)"); h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.1))
    fig.savefig(out); plt.close(fig)


# ----------------------------------------------------------------------------- tables
def tex_table(df, path, cols, header, fmt_cols=None, caption=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines = ["\\begin{tabular}{" + "l" + "r" * (len(cols) - 1) + "}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(str(r[c]) for c in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


def _row_label(m):
    """Readable table label: 'slm_net_ens+tta' -> 'SLM-Net (ensemble + TTA)'."""
    base = m.replace("+tta", ""); ens = base.endswith("_ens"); base = base[:-4] if ens else base
    name = {"slm_net_fp": "SLM-Net-FP", "slm_net_fpt": "SLM-Net-FPT", "unet_wide": "U-Net (wide)"}.get(base, ps.label(base))
    suf = (["ensemble"] if ens else []) + (["TTA"] if m.endswith("+tta") else [])
    return name + (f" ({' + '.join(suf)})" if suf else "")


def table_main(df, out, conds=((0.05, "random"), (0.02, "clustered"), (0.05, "transect"))):
    rows = []
    order = ["slm_net_ens+tta", "slm_net_ens", "slm_net+tta", "slm_net", "slm_net_fp", "slm_net_fpt", "unet+tta", "unet", "unet_wide", "anp+tta", "anp", "gnn_only",
             "fno_only", "ok", "ok_aniso", "uk", "tps_gpu", "gmt", "tps", "idw", "linear", "nearest"]
    d = df[df.R == 64]
    for c, s in conds:
        sub = d[np.isclose(d["cov"], c) & (d.strategy == s)]
        S = A.summary(sub, "rmse", by=["cov", "strategy"]).set_index("method")
        sl = A.summary(sub, "slope_rmse", by=["cov", "strategy"]).set_index("method")
        mae = A.summary(sub, "mae", by=["cov", "strategy"]).set_index("method")
        ss = A.summary(sub, "ssim", by=["cov", "strategy"]).set_index("method")
        rows.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{c*100:g}\\% coverage, {STRAT_NAME[s].lower()}}}}} \\\\")
        best = min(S.loc[[m for m in order if m in S.index], "mean"])
        for m in order:
            if m not in S.index:
                continue
            bold = lambda v, b: f"\\textbf{{{v}}}" if b else v
            rows.append(" & ".join([_row_label(m),
                                    bold(f"{S.loc[m,'mean']:.1f}", S.loc[m, "mean"] == best), f"[{S.loc[m,'lo']:.1f}, {S.loc[m,'hi']:.1f}]",
                                    f"{mae.loc[m,'mean']:.1f}", f"{sl.loc[m,'mean']:.2f}", f"{ss.loc[m,'mean']:.3f}"]) + " \\\\")
        rows.append("\\midrule")
    body = "\n".join(rows[:-1])
    open(out, "w").write("\\begin{tabular}{lrrrrr}\n\\toprule\nMethod & RMSE (m) & 95\\% CI & MAE (m) & Slope RMSE ($^\\circ$) & SSIM \\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n")


def numbers(df, out):
    """Headline numbers as LaTeX macros. Gain = RMSE reduction (%) of SLM-Net vs. the reference; CI over test regions."""
    d = df[df.R == 64]
    nm = {}
    for tagref, ref in (("Best", "best_classical"), ("TPS", "tps_gpu")):
        P = A.paired_vs(d, ref=ref, metric="rmse", by=["cov", "strategy"])
        P = P[P.method == "slm_net"]
        for tag, (c, s) in {"RandFive": (0.05, "random"), "ClusTwo": (0.02, "clustered"), "TranFive": (0.05, "transect"), "RandTwo": (0.02, "random")}.items():
            r = P[np.isclose(P["cov"], c) & (P.strategy == s)]
            if len(r):
                r = r.iloc[0]
                nm[f"Gain{tagref}{tag}"] = f"{-r.rel_change_pct:.1f}"; nm[f"Gain{tagref}{tag}Lo"] = f"{-r.hi:.1f}"; nm[f"Gain{tagref}{tag}Hi"] = f"{-r.lo:.1f}"
        nm[f"Gain{tagref}Mean"] = f"{-P.rel_change_pct.mean():.1f}"
        nm[f"Gain{tagref}Min"] = f"{-P.rel_change_pct.max():.1f}"; nm[f"Gain{tagref}Max"] = f"{-P.rel_change_pct.min():.1f}"
        nm[f"Gain{tagref}NBetter"] = int((P.rel_change_pct < 0).sum()); nm[f"Gain{tagref}NSig"] = int((P.hi < 0).sum())
        nm[f"Gain{tagref}NWorse"] = int((P.lo > 0).sum()); nm[f"Gain{tagref}NCond"] = len(P)
    open(out, "w").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in nm.items()) + "\n")


# ----------------------------------------------------------------------------- more tables / figures
def table_data(out):
    """Data sets: windows and tiles by split and seafloor class, the two additional test sets, the real-survey
    cross-validation tiles and the banks of real multibeam footprints."""
    import json
    from .data_real import load, CACHE_EXTRA, CACHE_EXTRA2
    from . import data_confirm, data_gmrt, data_footprints
    _, m0 = load(); _, m1 = load(os.path.abspath(CACHE_EXTRA))
    e2 = np.load(os.path.abspath(CACHE_EXTRA2), allow_pickle=False); m2 = json.loads(str(e2["meta"]))
    meta = pd.DataFrame(m0 + m1 + m2)
    classes = ["margin", "ridge", "trench", "seamount", "abyssal", "fracture", "extra"]
    names = {"margin": "Margin", "ridge": "Ridge", "trench": "Trench", "seamount": "Seamount", "abyssal": "Abyssal",
             "fracture": "Fracture", "extra": "Random"}
    nc = len(classes)
    row = lambda lab, d: " & ".join([lab, str(d.region.nunique()), str(len(d))] + [str(int((d.cls == c).sum())) for c in classes]) + r" \\"
    rows = [row("Training", meta[meta.split == "train"]), row("Validation", meta[meta.split == "val"]),
            row("Curated test", meta[meta.split == "test"])]
    _, mc = data_confirm.loadc(); _, _, mg = data_gmrt.load()
    for lab, ms in (("Random-ocean test", mc), ("Multibeam test", mg)):
        d = pd.DataFrame(ms)
        last = str(len(d)) if lab.startswith("Random") else "--"          # multibeam windows were selected for coverage, not at random
        rows.append(" & ".join([lab, str(d.region.nunique()), str(len(d))] + ["--"] * (nc - 1) + [last]) + r" \\")
    fp = {}
    for sp in (("train",), ("val",), ("test", "confirm")):
        try:
            fp[sp] = len((data_footprints.load()[0]) if sp == ("train",) else data_footprints.heldout_bank(sp)[0])
        except Exception:
            fp[sp] = None
    note = (f"Real multibeam footprints (64-cell lattice): {fp[('train',)]} from training tiles, {fp[('val',)]} from validation "
            f"tiles, {fp[('test', 'confirm')]} from curated-test and random-ocean tiles.")
    open(out, "w").write("\\begin{tabular}{lrr" + "r" * nc + "}\n\\toprule\n & Windows & Tiles & " + " & ".join(names[c] for c in classes)
                         + r" \\" + "\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    open(out.replace(".tex", "_note.tex"), "w").write(note + "\n")


def ablation_stats(df, ref="slm_net_s0", covs=(0.01, 0.02, 0.05, 0.10), strategies=("random", "clustered", "transect")):
    """Each variant (trained once, seed 0) vs. the full model seed 0. The other full-model seeds are included as a noise floor."""
    d = df[(df.R == 64) & df["cov"].isin(covs) & df.strategy.isin(strategies)].copy()
    full = d.method == "slm_net"
    d.loc[full, "method"] = "slm_net_s" + d.loc[full, "seed"].astype(int).astype(str)
    d = d[full | (d.seed == 0)]
    r = A.region_level(d, "rmse", by=["cov", "strategy"])
    piv = r.pivot_table(index=["region", "cov", "strategy"], columns="method", values="rmse")
    out = []
    from scipy import stats
    for m in piv.columns:
        if m == ref or m.endswith(("+tta", "_ens")) or m in A.CLASSICAL or m == "best_classical":
            continue
        ratio = (piv[m] / piv[ref] - 1) * 100
        per_region = ratio.groupby(level="region").mean().dropna()
        mu, lo, hi = A.boot_ci(per_region.values)
        try:
            p = stats.wilcoxon(per_region.values).pvalue
        except Exception:
            p = np.nan
        out.append(dict(method=m, rel_change_pct=mu, lo=lo, hi=hi, p=p))
    return pd.DataFrame(out).sort_values("rel_change_pct")


ABL_NAME = {"slm_no_skip": "no residual base (predict depth directly)", "slm_idw": "IDW base instead of TPS", "slm_net-nograd": "no gradient loss", "slm_net@nograd": "no gradient loss",
            "slm_net-nospec": "no spectral loss", "slm_net@nospec": "no spectral loss", "slm_net-nophys": "MSE only (no gradient / spectral)", "slm_net@nophys": "MSE only (no gradient / spectral)",
            "slm_k4": "$k_s=4$ neighbours (vs. 8)", "slm_m8": "8 Fourier modes (vs. 16)", "slm_gnn1": "1 graph layer (vs. 3)",
            "gnn_only": "no FNO (GNN + pointwise head)", "fno_only": "no graph encoder (FNO only)"}


def abl_name(m):
    if m.startswith("slm_net_s") and m[9:].isdigit():
        return f"full model, seed {m[9:]} (noise floor)"
    return ABL_NAME.get(m, m)


def table_ablation(df, out):
    st = ablation_stats(df)
    rows = []
    for _, r in st.iterrows():
        pv = "$<0.001$" if r.p < 1e-3 else f"{r.p:.3f}"
        rows.append(f"{abl_name(r.method)} & {r.rel_change_pct:+.1f} & [{r.lo:+.1f}, {r.hi:+.1f}] & {pv} \\\\")
    open(out, "w").write("\\begin{tabular}{lrrr}\n\\toprule\nVariant (single seed) & RMSE change (\\%) & 95\\% CI & Wilcoxon $p$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return st


def fig_ablation(st, out):
    plt = ps.setup()
    fig, ax = plt.subplots(figsize=(ps.COL1 * 1.15, 0.28 * len(st) + 0.7))
    y = np.arange(len(st))[::-1]
    ax.hlines(y, st.lo, st.hi, color=ps.BLUE, lw=1.6)
    ax.plot(st.rel_change_pct, y, "o", color=ps.BLUE)
    ax.axvline(0, color=ps.INK2, lw=0.7)
    ax.set_yticks(y); ax.set_yticklabels([abl_name(m) for m in st.method], fontsize=6.5)
    ax.set_xlabel("RMSE change vs. full SLM-Net (%)"); ax.grid(axis="y", visible=False)
    fig.savefig(out); plt.close(fig)


def fig_uq(out):
    plt = ps.setup()
    cal = pd.read_csv("results/uq/calibration.csv"); sp = pd.read_csv("results/uq/sparsification.csv"); sd = pd.read_csv("results/uq/survey_design.csv")
    fig, axs = plt.subplots(1, 3, figsize=(ps.COL2, 2.1))
    ax = axs[0]
    ax.plot(sp.removed * 100, sp.uncertainty, color=ps.BLUE, marker="o", label="ordered by ensemble spread")
    ax.plot(sp.removed * 100, sp.oracle, color=ps.INK2, ls="--", marker="x", label="oracle (ordered by true error)")
    ax.set_xlabel("Most uncertain pixels removed (%)"); ax.set_ylabel("RMSE of remaining pixels (m)"); ax.set_title("Sparsification", fontsize=7.5); ax.legend(loc="upper right", fontsize=6.2)
    ax = axs[1]
    lab = [f"{r.cov*100:g}% {STRAT_NAME[r.strategy].lower()}" for r in cal.itertuples()]
    x = np.arange(len(cal)); w = 0.38
    ax.bar(x - w / 2, cal.cover90_raw * 100, w, color=ps.ORANGE, label="raw ($\\pm1.645\\sigma$)")
    ax.bar(x + w / 2, cal.cover90_calibrated * 100, w, color=ps.BLUE, label="conformal-scaled")
    ax.axhline(90, color=ps.INK, lw=0.8, ls=":"); ax.set_xticks(x); ax.set_xticklabels(lab, rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("Coverage of 90% interval (%)"); ax.set_title("Calibration", fontsize=7.5); ax.legend(fontsize=6.2, loc="lower right"); ax.set_ylim(0, 100)
    ax = axs[2]
    pol = [("none", "base network", ps.GREY), ("random", "random infill", ps.ORANGE), ("space_filling", "space-filling", ps.GREEN), ("uncertainty", "uncertainty-guided", ps.BLUE)]
    sts = list(sd.base_strategy.unique()); x = np.arange(len(sts)); w = 0.2
    for k, (p, name, c) in enumerate(pol):
        v = [sd[(sd.base_strategy == s) & (sd.policy == p)].rmse.iloc[0] for s in sts]
        ax.bar(x + (k - 1.5) * w, v, w * 0.92, color=c, label=name)
    ax.set_xticks(x); ax.set_xticklabels([STRAT_NAME[s] for s in sts]); ax.set_ylabel("RMSE (m) after adding 1% soundings"); ax.set_title("Survey design (2% base)", fontsize=7.5); ax.legend(fontsize=6, loc="upper left")
    fig.subplots_adjust(wspace=0.38)
    fig.savefig(out); plt.close(fig)


def fig_runtime(out):
    plt = ps.setup()
    r = pd.DataFrame(json.load(open("results/runtime.json")))
    fig, axs = plt.subplots(1, 2, figsize=(ps.COL2 * 0.78, 2.2), sharey=True)
    def key(name):
        for pre, k, lab in (("slm_net ensemble", "slm_net", "SLM-Net, 4-model ensemble"), ("slm_net (CPU", "slm_net", "SLM-Net on CPU"),
                            ("slm_net (GPU)", "slm_net", "SLM-Net"), ("tps_global", "tps_gpu", "Thin-plate spline"), ("idw", "idw", "IDW"),
                            ("kriging OK", "ok", "Ordinary kriging"), ("anisotropic kriging", "ok_aniso", "Anisotropic kriging"),
                            ("GMT surface", "gmt", "GMT surface"), ("tps_local", "tps", "Local TPS (CPU)"), ("linear", "linear", "Linear (CPU)")):
            if name.startswith(pre):
                return k, lab
        return None, None
    for ax, R in zip(axs, (64, 256)):
        for name in r.method.unique():
            k, lab = key(name)
            g = r[(r.method == name) & (r.R == R)].sort_values("n_sensors")
            if k is None or len(g) < 2:
                continue
            sty = ps.style(k)
            ls = ":" if "CPU" in lab and k == "slm_net" else ("--" if "ensemble" in lab else sty["ls"])
            ax.plot(g.n_sensors, g.seconds * 1000, color=sty["color"], marker=sty["marker"], ls=ls, label=lab)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Number of soundings $N$"); ax.set_title(f"{R}\u00d7{R} output grid", fontsize=7.5)
        from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
        xt = [t for t in (20, 50, 100, 200, 400) if r.n_sensors.min() * 0.8 <= t <= r.n_sensors.max() * 1.25]
        ax.xaxis.set_major_locator(FixedLocator(xt)); ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in xt]))
        ax.xaxis.set_minor_locator(NullLocator())
    axs[0].set_ylabel("Time per tile (ms)"); h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.16), fontsize=6.2)
    fig.savefig(out); plt.close(fig)


def table_pairs(df, out, ref="best_classical", method="slm_net"):
    d = df[df.R == 64]
    P = A.paired_vs(d, ref=ref, metric="rmse", by=["cov", "strategy"])
    P = P[P.method == method]
    rows = []
    for st in STRATS:
        cells = []
        for c in COVS:
            r = P[(P.strategy == st) & np.isclose(P["cov"], c)]
            if len(r):
                r = r.iloc[0]; star = "$^*$" if r.hi < 0 else ""
                cells.append(f"{r.rel_change_pct:+.1f}{star}")
            else:
                cells.append("--")
        rows.append(STRAT_NAME[st] + " & " + " & ".join(cells) + " \\\\")
    open(out, "w").write("\\begin{tabular}{l" + "r" * len(COVS) + "}\n\\toprule\nGeometry & " + " & ".join(f"{c*100:g}\\%" for c in COVS) + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")



def fig_detail(df, out, method="slm_net", ref="best_classical", conds=((0.05, "random"), (0.02, "clustered"), (0.05, "transect")), nbins=3):
    """Does the learned model help more on tiles with abundant fine-scale (surveyed) structure than on smooth,
    altimetry-dominated ones?  Tiles are binned by their detail index (terciles over the test tiles)."""
    plt = ps.setup()
    d0 = df[(df.R == 64) & df.method.isin([method, ref])]
    tt = d0.drop_duplicates("tile")[["region", "tile", "detail"]].copy()
    edges = np.quantile(tt.detail, np.linspace(0, 1, nbins + 1)); edges[-1] += 1e-9
    tt["bin"] = np.clip(np.searchsorted(edges, tt.detail, side="right") - 1, 0, nbins - 1)
    fig, ax = plt.subplots(figsize=(ps.COL1, 2.2))
    cols = [ps.BLUE, ps.GREEN, ps.VIOLET]; res = {}
    for k, (c, s) in enumerate(conds):
        d = d0[np.isclose(d0["cov"], c) & (d0.strategy == s)]
        t = d.groupby(["method", "region", "tile"])["rmse"].mean().reset_index().merge(tt[["tile", "bin"]], on="tile")
        mu, lo, hi = [], [], []
        for b in range(nbins):
            g = t[t.bin == b].groupby(["method", "region"])["rmse"].mean().unstack(0).dropna()
            ratio = ((g[method] - g[ref]) / g[ref] * 100).values
            m, l, h = A.boot_ci(ratio)
            mu.append(m); lo.append(l); hi.append(h)
        x = np.arange(nbins) + (k - 1) * 0.12
        ax.errorbar(x, mu, yerr=[np.array(mu) - np.array(lo), np.array(hi) - np.array(mu)], color=cols[k], marker="o", ls="-", capsize=2, label=f"{c*100:g}% {STRAT_NAME[s].lower()}")
        res[(c, s)] = mu
    ax.axhline(0, color=ps.INK2, lw=0.6)
    ax.set_xticks(range(nbins)); ax.set_xticklabels(["smooth\n(low detail)", "medium", "rough\n(high detail)"][:nbins])
    ax.set_ylabel(f"RMSE change vs. {'oracle' if ref == 'best_classical' else ps.label(ref)} (%)"); ax.set_xlabel("Tile detail index tercile"); ax.legend(loc="best", fontsize=6.3)
    fig.savefig(out); plt.close(fig)
    return res


def set_numbers(sets, out_tex):
    """Headline gain of single-model SLM-Net vs. the best classical method on each test set, plus a pooled analysis.
    Pooled = all regions of all sets together, condition by condition (regions are distinct across sets)."""
    nm = {}
    pooled_m, pooled_r = [], []
    for tag, d in sets.items():
        g = _gain_over_best(d[d.method == "slm_net"], d[d.method == "best_classical"])
        P = A.paired_vs(d[d.R == 64], ref="best_classical", metric="rmse", by=["cov", "strategy"]); P = P[P.method == "slm_net"]
        nm.update({f"Set{tag}Gain": f"{-g[0]:.1f}", f"Set{tag}GainLo": f"{-g[2]:.1f}", f"Set{tag}GainHi": f"{-g[1]:.1f}", f"Set{tag}Regions": g[3],
                   f"Set{tag}NBetter": int((P.rel_change_pct < 0).sum()), f"Set{tag}NSig": int((P.hi < 0).sum()), f"Set{tag}NWorse": int((P.lo > 0).sum())})
        pooled_m.append(d[d.method == "slm_net"]); pooled_r.append(d[d.method == "best_classical"])
    if len(sets) > 1:
        g = _gain_over_best(pd.concat(pooled_m), pd.concat(pooled_r))
        nm.update({"PooledGain": f"{-g[0]:.1f}", "PooledGainLo": f"{-g[2]:.1f}", "PooledGainHi": f"{-g[1]:.1f}", "PooledRegions": g[3]})
    open(out_tex, "a").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in nm.items()) + "\n")
    return nm


def gmrt_agreement(out_tex):
    """How closely does ETOPO 2022 reproduce multibeam-measured GMRT depths on the held-out multibeam tiles?"""
    from . import data_gmrt
    g, e, meta = data_gmrt.load()
    ok = np.isfinite(e).all(axis=(1, 2))
    rm = np.sqrt(((g[ok] - e[ok]) ** 2).mean(axis=(1, 2)))
    rel = rm / g[ok].std(axis=(1, 2))
    nm = {"GmrtTiles": len(g), "GmrtWindows": len({m["region"] for m in meta}), "GmrtAgreeTiles": int(ok.sum()),
          "GmrtEtopoRmseMedian": f"{np.median(rm):.1f}", "GmrtEtopoRmseMean": f"{rm.mean():.1f}", "GmrtEtopoRmseMax": f"{rm.max():.1f}",
          "GmrtEtopoNrmseMedian": f"{np.median(rel):.3f}"}
    open(out_tex, "a").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in nm.items()) + "\n")
    return nm



# ----------------------------------------------------------------------------- survey cost: "soundings saved"
def _eq_cov(covs, ref_curve, target):
    """Coverage at which the reference method reaches RMSE=target (log-log interpolation, linear extrapolation beyond the tested range)."""
    lx = np.log(covs)
    ly = np.log(np.minimum.accumulate(ref_curve)) - 1e-9 * np.arange(len(covs))          # strictly decreasing
    t = np.log(target)
    if ly[-1] <= t <= ly[0]:
        return float(np.exp(np.interp(t, ly[::-1], lx[::-1]))), False
    if t < ly[-1]:
        sl = (lx[-1] - lx[-2]) / (ly[-1] - ly[-2]); return float(np.exp(lx[-1] + sl * (t - ly[-1]))), True
    sl = (lx[1] - lx[0]) / (ly[1] - ly[0]); return float(np.exp(lx[0] + sl * (t - ly[0]))), True


def sounding_equivalents(df, method="slm_net", ref="best_classical", n_boot=2000, seed=0):
    """For every geometry and coverage c: factor f such that the best classical method needs f*c soundings to match `method` at c.
    Region-level means; bootstrap over regions. Returns a long DataFrame (strategy, cov, factor, lo, hi, extrapolated)."""
    d = df[(df.R == 64) & df.method.isin([method, ref]) & df.snr.isna()]
    r = A.region_level(d, "rmse", by=["cov", "strategy"])
    rng = np.random.RandomState(seed); rows = []
    for st in STRATS:
        piv = r[r.strategy == st].pivot_table(index="region", columns=["method", "cov"], values="rmse").dropna()
        covs = np.array(sorted(piv[method].columns)); M, Rf = piv[method][covs].values, piv[ref][covs].values
        idx = rng.randint(0, len(piv), (n_boot, len(piv)))
        for k, c in enumerate(covs):
            f0, ex = _eq_cov(covs, Rf.mean(0), M.mean(0)[k]); f0 /= c
            bs = [_eq_cov(covs, Rf[i].mean(0), M[i].mean(0)[k])[0] / c for i in idx]
            rows.append(dict(strategy=st, cov=float(c), factor=f0, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), extrapolated=ex))
    return pd.DataFrame(rows)


def table_savings(se, out, tag=""):
    rows = []
    for st in STRATS:
        cells = []
        for c in COVS:
            r = se[(se.strategy == st) & np.isclose(se["cov"], c)]
            if len(r):
                r = r.iloc[0]; hi = "$\\infty$" if not np.isfinite(r.hi) else f"{r.hi:.2f}"
                cells.append(f"{r.factor:.2f} [{r.lo:.2f}, {hi}]" + ("$^\\dagger$" if r.extrapolated else ""))
            else:
                cells.append("--")
        rows.append(STRAT_NAME[st] + " & " + " & ".join(cells) + " \\\\")
    open(out, "w").write("\\begin{tabular}{l" + "r" * len(COVS) + "}\n\\toprule\nGeometry & " + " & ".join(f"{c*100:g}\\%" for c in COVS) + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def savings_numbers(se, out_tex, tag):
    # medians, not means: where a classical error-vs-coverage curve is almost flat (ship tracks) the equivalent coverage is ill-conditioned
    f = se.factor.values; fi = se[~se.extrapolated].factor.values; med = se.groupby("strategy").factor.median()
    nm = {f"Savings{tag}MedianFactor": f"{np.median(f):.2f}", f"Savings{tag}MedianPctFewer": f"{(1 - 1 / np.median(f)) * 100:.0f}",
          f"Savings{tag}MedianFactorInterp": f"{np.median(fi):.2f}", f"Savings{tag}MinGeomMedian": f"{med.min():.2f}", f"Savings{tag}MaxGeomMedian": f"{med.max():.2f}",
          f"Savings{tag}NExtrap": int(se.extrapolated.sum()), f"Savings{tag}NCond": len(se)}
    open(out_tex, "a").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in nm.items()) + "\n")
    return nm


# ----------------------------------------------------------------------------- spatial-block hold-out and data scaling
def _gain_over_best(df_m, df_ref, tiles=None, n_boot=2000, seed=0):
    """Mean (over the 25 conditions) relative RMSE change of method vs reference on a set of test tiles; CI by region bootstrap."""
    def prep(d):
        d = d[(d.R == 64) & d.snr.isna()]
        if tiles is not None:
            d = d[d.tile.isin(tiles)]
        r = d.groupby(["region", "cov", "strategy", "tile"])["rmse"].mean().reset_index().groupby(["region", "cov", "strategy"])["rmse"].mean()
        return r.unstack(["cov", "strategy"])
    a, b = prep(df_m), prep(df_ref)
    idx = a.index.intersection(b.index); a, b = a.loc[idx].values, b.loc[idx].values
    rel = lambda A_, B_: float(np.mean((A_.mean(0) - B_.mean(0)) / B_.mean(0)) * 100)
    rng = np.random.RandomState(seed); bi = rng.randint(0, len(a), (n_boot, len(a)))
    bs = [rel(a[i], b[i]) for i in bi]
    return rel(a, b), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(a)


def table_block(df_main, out, folds_json="results/block_folds.json"):
    folds = json.load(open(folds_json)); rows = []; allm = []
    ref = df_main[df_main.method == "best_classical"]; slm = df_main[(df_main.method == "slm_net")]
    pooled = []
    for f, info in folds.items():
        p = f"results/block_f{f}/main.csv"
        if not os.path.exists(p):
            continue
        cf = pd.read_csv(p); cf["snr"] = cf.get("snr", np.nan); cf["snr"] = cf["snr"].replace([np.inf, -np.inf], np.nan); cf = cf[cf.method == "slm_net"]
        T = set(info["test_tiles"])
        g_f = _gain_over_best(cf, ref, T); g_m = _gain_over_best(slm, ref, T)
        rows.append(f"{int(f)+1} & {len(info['regions'])} & {len(T)} & {info['n_train']} & {g_f[0]:+.1f} [{g_f[1]:+.1f}, {g_f[2]:+.1f}] & {g_m[0]:+.1f} [{g_m[1]:+.1f}, {g_m[2]:+.1f}] \\\\")
        pooled.append((cf, T))
    if not rows:
        raise FileNotFoundError("no block results yet")
    pf = pd.concat([cf[cf.tile.isin(T)] for cf, T in pooled]); allT = set().union(*[T for _, T in pooled])
    g_f = _gain_over_best(pf, ref, allT); g_m = _gain_over_best(slm, ref, allT)
    rows.append("\\midrule\nAll & " + f"{g_f[3]} & {len(allT)} & -- & {g_f[0]:+.1f} [{g_f[1]:+.1f}, {g_f[2]:+.1f}] & {g_m[0]:+.1f} [{g_m[1]:+.1f}, {g_m[2]:+.1f}] \\\\")
    open(out, "w").write("\\begin{tabular}{lrrrrr}\n\\toprule\nFold & Regions & Tiles & Train tiles & Hold-out model & Main model \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return dict(fold_gain=g_f, main_gain=g_m)


def fig_scaling(df_main, out):
    plt = ps.setup()
    ref = df_main[df_main.method == "best_classical"]; pts = []
    n_full = json.load(open("results/block_folds.json"))["0"]["n_train_full"]
    pre = None
    for pct, path in ((25, "results/scaling_f25/main.csv"), (50, "results/scaling_f50/main.csv"), (25, "results/scaling_f25pre/main.csv")):
        if os.path.exists(path):
            d = pd.read_csv(path); d["snr"] = d.get("snr", np.nan); d["snr"] = d["snr"].replace([np.inf, -np.inf], np.nan)
            g = (int(round(n_full * pct / 100)),) + _gain_over_best(d[d.method == "slm_net"], ref)[:3]
            if "pre" in path:
                pre = g
            else:
                pts.append(g)
    pts.append((n_full,) + _gain_over_best(df_main[(df_main.method == "slm_net") & (df_main.seed == 0)], ref)[:3])
    p2 = "results/scaling_f100x2/main.csv"
    if os.path.exists(p2):
        d = pd.read_csv(p2); d["snr"] = d.get("snr", np.nan); d["snr"] = d["snr"].replace([np.inf, -np.inf], np.nan)
        n2 = n_full + len(json.loads(str(np.load("data/etopo/tiles_extra2.npz", allow_pickle=False)["meta"])))
        pts.append((n2,) + _gain_over_best(d[d.method == "slm_net"], ref)[:3])
    pts.sort()
    fig, ax = plt.subplots(figsize=(ps.COL1, 2.1))
    x = [p[0] for p in pts]; y = np.array([p[1] for p in pts]); lo = np.array([p[2] for p in pts]); hi = np.array([p[3] for p in pts])
    ax.errorbar(x, y, yerr=[y - lo, hi - y], color=ps.BLUE, marker="o", capsize=2, label="trained from scratch")
    if pre is not None:
        ax.errorbar([pre[0] * 1.04], [pre[1]], yerr=[[pre[1] - pre[2]], [pre[3] - pre[1]]], color=ps.ORANGE, marker="s", ls="none", capsize=2, label="synthetic pre-training + fine-tuning")
        ax.legend(fontsize=6.2, loc="best")
    ax.axhline(0, color=ps.INK2, lw=0.6); ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels([str(v) for v in x])
    ax.set_xlabel("Training tiles"); ax.set_ylabel("RMSE change vs. oracle (%)")
    fig.savefig(out); plt.close(fig)
    return pts + ([("pre",) + pre] if pre else [])


def table_s2r(df_main, out):
    """Synthetic-only training, zero-shot on real test regions, against the same model (same 8000-step recipe, seed 0) trained on
    real ETOPO tiles (results/abl/main.csv), both relative to the test-set oracle of the main evaluation."""
    ref = df_main[df_main.method == "best_classical"]
    rd = lambda f: (lambda d: d.assign(snr=d.get("snr", np.nan)).assign(snr=lambda x: x["snr"].replace([np.inf, -np.inf], np.nan)))(pd.read_csv(f))
    real = rd("results/abl/main.csv"); real = real[(real.method == "slm_net") & (real.seed == 0)]
    d = rd("results/s2r/main.csv"); d = d[d.method == "slm_net"]
    g_s, g_r = _gain_over_best(d, ref), _gain_over_best(real, ref)
    open(out, "w").write("\\begin{tabular}{lr}\n\\toprule\nTraining data & RMSE vs. oracle (\\%)\\\\\n\\midrule\n"
                         f"Procedural synthetic terrain (8000 steps) & {g_s[0]:+.1f} [{g_s[1]:+.1f}, {g_s[2]:+.1f}] \\\\\nReal ETOPO tiles (8000 steps) & {g_r[0]:+.1f} [{g_r[1]:+.1f}, {g_r[2]:+.1f}] \\\\\n\\bottomrule\n\\end{{tabular}}\n")
    return g_s, g_r



def table_survey(df_main, out):
    """Adaptive infill: RMSE change from adding 1% soundings placed at random / space-filling / where the ensemble is most uncertain
    (relative to the base 2% survey), plus uncertainty-guided vs random placement; region-clustered bootstrap CIs."""
    sd = pd.read_csv("results/uq/survey_design.csv"); pt = json.load(open("results/uq/survey_design_per_tile.json"))
    reg = df_main.drop_duplicates("tile").set_index("tile").region
    rows = []; stats_out = {}
    for st in [x for x in STRATS if x in set(sd.base_strategy)]:
        per = {pol: pd.Series(pt[f"{st}/{pol}"]) for pol in ("none", "random", "space_filling", "uncertainty", "dense_random")}
        R = {pol: v.groupby(reg.reindex(v.index).values).mean() for pol, v in per.items()}          # region-level mean RMSE
        cell = {}
        for pol in ("random", "space_filling", "uncertainty"):
            ratio = ((R[pol] - R["none"]) / R["none"] * 100).values; m, lo, hi = A.boot_ci(ratio); cell[pol] = f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"
        ru = ((R["uncertainty"] - R["random"]) / R["random"] * 100).values; m, lo, hi = A.boot_ci(ru)
        stats_out[st] = (m, lo, hi)
        rows.append(f"{STRAT_NAME[st]} & {cell['random']} & {cell['space_filling']} & {cell['uncertainty']} & {m:+.1f} [{lo:+.1f}, {hi:+.1f}] \\\\")
    open(out, "w").write("\\begin{tabular}{lrrrr}\n\\toprule\nBase geometry (2\\%) & Random & Space-filling & Uncertainty-guided & Guided vs.\\ random \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return stats_out


if __name__ == "__main__":
    os.makedirs(OUT_FIG, exist_ok=True); os.makedirs(OUT_TAB, exist_ok=True)

    def attempt(name, fn, *a):
        try:
            return fn(*a)
        except Exception as e:      # keep going: partial results are still useful while experiments run
            import traceback; print(f"[skip {name}] {type(e).__name__}: {e}"); traceback.print_exc(limit=2)

    df = A.add_best_classical(load_eval("main"))
    attempt("data table", table_data, f"{OUT_TAB}/data.tex")
    attempt("fig_main", fig_main, df, f"{OUT_FIG}/fig_main.pdf")
    attempt("fig_gain", fig_gain, df, f"{OUT_FIG}/fig_gain.pdf")
    attempt("fig_class", fig_class, df, f"{OUT_FIG}/fig_class.pdf")
    attempt("table_main", table_main, df, f"{OUT_TAB}/main.tex")
    from . import assets_v3 as V
    attempt("table_metrics", V.table_metrics, df, f"{OUT_TAB}/metrics.tex")            # supplement: all metrics
    attempt("table_class", V.table_class, df, f"{OUT_TAB}/class.tex")                  # supplement: by seafloor type
    attempt("table_pairs", table_pairs, df, f"{OUT_TAB}/pairs.tex")
    attempt("numbers", numbers, df, "outputs/numbers.tex")
    cdf = gdf = None
    attempt("fig_detail", fig_detail, df, f"{OUT_FIG}/fig_detail.pdf")
    for tag, m in (("", "slm_net"), ("Ens", "slm_net_ens+tta")):
        if (df.method == m).any():
            se = attempt("savings " + m, sounding_equivalents, df, m)
            if se is not None:
                se.to_csv(f"results/savings{tag}.csv", index=False)
                attempt("table_savings", table_savings, se, f"{OUT_TAB}/savings{tag}.tex")
                attempt("savings_numbers", savings_numbers, se, "outputs/numbers.tex", tag)
    # spatial-block hold-out and data scaling (slmnet/run_extra.py) were not run for the paper: generalisation to new places is
    # tested by the pre-registered random-ocean confirmation set, and the recipe probe (results/probe_recipe.json) already shows
    # the return from more data and steps (table_block / fig_scaling are kept for anyone who runs scripts/extras.sh)
    if os.path.exists("results/block_folds.json"):
        attempt("table_block", table_block, df, f"{OUT_TAB}/block.tex")
        attempt("fig_scaling", fig_scaling, df, f"{OUT_FIG}/fig_scaling.pdf")
    attempt("table_s2r", table_s2r, df, f"{OUT_TAB}/s2r.tex")
    try:
        cdf = A.add_best_classical(load_eval("confirm"))
        attempt("fig_confirm", fig_main, cdf, f"{OUT_FIG}/fig_confirm.pdf")
        attempt("table_confirm", table_main, cdf, f"{OUT_TAB}/main_confirm.tex")
        attempt("pairs_confirm", table_pairs, cdf, f"{OUT_TAB}/pairs_confirm.tex")
    except Exception as e:
        cdf = None; print("skip confirm assets:", e)
    try:
        gdf = A.add_best_classical(load_eval("gmrt"))
        attempt("fig_gmrt", fig_main, gdf, f"{OUT_FIG}/fig_gmrt.pdf")
        attempt("table_gmrt", table_main, gdf, f"{OUT_TAB}/main_gmrt.tex")
        attempt("pairs_gmrt", table_pairs, gdf, f"{OUT_TAB}/pairs_gmrt.tex")
        attempt("gmrt_agreement", gmrt_agreement, "outputs/numbers.tex")
    except Exception as e:
        gdf = None; print("skip gmrt assets:", e)
    sets = {"Main": df}
    if cdf is not None:
        sets["Confirm"] = cdf
    if gdf is not None:
        sets["Gmrt"] = gdf
    attempt("set_numbers", set_numbers, sets, "outputs/numbers.tex")
    for exp, fn, name in (("res", fig_res, "fig_res"), ("noise", fig_noise, "fig_noise")):
        attempt(name, lambda e=exp, f=fn, n=name: f(load_eval(e), f"{OUT_FIG}/{n}.pdf"))
    try:
        dab = pd.read_csv("results/abl/main.csv"); dab["snr"] = dab.get("snr", np.nan); dab["snr"] = dab["snr"].replace([np.inf, -np.inf], np.nan)
        st = attempt("table_ablation", table_ablation, dab, f"{OUT_TAB}/ablation.tex")
        if st is not None:
            attempt("fig_ablation", fig_ablation, st, f"{OUT_FIG}/fig_ablation.pdf")
    except Exception as e:
        print("skip ablation", e)
    attempt("fig_uq", fig_uq, f"{OUT_FIG}/fig_uq.pdf")
    attempt("table_survey", table_survey, df, f"{OUT_TAB}/survey.tex")
    attempt("fig_runtime", fig_runtime, f"{OUT_FIG}/fig_runtime.pdf")

    # ---- revision-3 robustness assets: validation-selected classical reference, anisotropic kriging, random-ocean confirmation,
    #      real-survey cross-validation and the uncertainty comparison with the kriging standard deviation
    from . import assets_v3 as V
    nums3 = {}
    try:
        vdf = load_eval("val")
        sets3 = {"Curated test (15 regions)": load_eval("main")}
        if cdf is not None:
            sets3["Random-ocean confirmation"] = load_eval("confirm")
        if gdf is not None:
            sets3["Multibeam held-out"] = load_eval("gmrt")
        attempt("table_sets", V.table_sets, sets3, vdf, f"{OUT_TAB}/sets.tex", nums3)
    except Exception as e:
        print("skip table_sets:", e)
    # real-survey cross-validation: the final models, and the pre-specified run of the main-benchmark models (rscv_protocol.md)
    rs_all = sorted(glob.glob("results/rscv/rscv*.csv"))
    final, pre = [f for f in rs_all if "interim" not in f], [f for f in rs_all if "interim" in f]
    if final or pre:
        attempt("rscv", V.rscv_tables, (final or pre)[-1], f"{OUT_TAB}/rscv.tex", nums3)
    if pre:
        attempt("rscv_prespecified", V.rscv_tables, pre[-1], f"{OUT_TAB}/rscv_prespecified.tex", nums3, 4000, "RscvPre")
    for d in ("results/uq_cmp", "results/interim_uq_cmp"):
        if os.path.exists(f"{d}/calibration_per_tile.csv"):
            attempt("uq_cmp", V.uq_tables, f"{d}/calibration_per_tile.csv", f"{d}/survey_design_per_tile.csv",
                    f"{OUT_TAB}/uq_cmp.tex", f"{OUT_TAB}/survey_cmp.tex", nums3)
            break
    # ---- real survey footprints (sixth geometry; footprints of held-out tiles), the footprint-trained variant, error by distance
    try:
        vfp = load_eval("val_fp")
        fps = {"Curated test": load_eval("main_fp"), "Random-ocean confirmation": load_eval("confirm_fp"), "Multibeam held-out": load_eval("gmrt_fp")}
        attempt("table_sets_fp", V.table_sets, fps, vfp, f"{OUT_TAB}/sets_fp.tex", nums3, "slm_net", ["MainFp", "ConfirmFp", "GmrtFp"])
        for vm, vp in (("slm_net_fp", "Fpv"), ("slm_net_fpt", "Fpt")):
            if any((x.method == vm).any() for x in fps.values()):
                attempt(f"table_sets_fp_{vm}", V.table_sets, fps, vfp, f"{OUT_TAB}/sets_fp_{vm}.tex", nums3, vm,
                        ["MainFp", "ConfirmFp", "GmrtFp"], vp)
        fconds = ((0.005, "footprint"), (0.02, "footprint"), (0.05, "footprint"))
        attempt("table_main_fp", table_main, A.add_best_classical(fps["Curated test"]), f"{OUT_TAB}/main_fp.tex", fconds)
        if "sets3" in locals():
            attempt("table_models", V.table_models, sets3, vdf, fps, vfp, f"{OUT_TAB}/models.tex", nums3)
    except Exception as e:
        print("skip footprint assets:", e)
    try:
        vdf = load_eval("val")
        ideal = {"Curated test (15 regions)": load_eval("main"), "Random-ocean confirmation": load_eval("confirm"), "Multibeam held-out": load_eval("gmrt")}
        for vm, vp in (("slm_net_fp", "Fpv"), ("slm_net_fpt", "Fpt")):
            if any((x.method == vm).any() for x in ideal.values()):
                attempt(f"table_sets_{vm}", V.table_sets, ideal, vdf, f"{OUT_TAB}/sets_{vm}.tex", nums3, vm, None, vp)
    except Exception as e:
        print("skip variant assets:", e)
    for d in ("results/spectra", "results/spectra_interim"):
        if os.path.exists(f"{d}/band_power_per_tile.csv"):
            attempt("spectra", V.spectra_assets, f"{d}/band_power_per_tile.csv", f"{OUT_FIG}/fig_spectra.pdf", nums3)
            break
    for d in ("results/distance", "results/interim_distance"):
        if os.path.exists(f"{d}/distance_per_tile.csv"):
            attempt("distance", V.distance_assets, f"{d}/distance_per_tile.csv", f"{OUT_FIG}/fig_distance.pdf", f"{OUT_TAB}/distance.tex", nums3)
            break
    # ---- practitioner's decision map (pooled test sets), uncertainty and line planning on real layouts, regional demonstration
    try:
        fpm = "slm_net_fp"
        if os.path.exists("results/fp_choice.json"):
            fpm = json.load(open("results/fp_choice.json")).get("recommended") or fpm
        ideal = {"main": load_eval("main"), "confirm": load_eval("confirm"), "gmrt": load_eval("gmrt")}
        fpsets = {"main": load_eval("main_fp"), "confirm": load_eval("confirm_fp"), "gmrt": load_eval("gmrt_fp")}
        attempt("decision", V.decision_assets, ideal, load_eval("val"), fpsets, load_eval("val_fp"), f"{OUT_FIG}/fig_decision.pdf",
                "results/decision_map.csv", nums3, fpm)
    except Exception as e:
        print("skip decision map:", e)
    for d in ("results/uq_fp", "results/interim_uq_fp"):
        if os.path.exists(f"{d}/calibration_per_tile.csv"):
            attempt("uq_fp", V.uq_fp_tables, f"{d}/calibration_per_tile.csv", f"{d}/line_planning_per_tile.csv",
                    f"{OUT_TAB}/uq_fp.tex", f"{OUT_TAB}/line_planning.tex", nums3)
            break
    for f in sorted(glob.glob("results/regional/*.json")):
        attempt("regional", V.regional_assets, f, f"{OUT_FIG}/fig_regional.pdf", nums3)
        break
    attempt("numbers_v3", V.write_numbers, nums3, "outputs/numbers_v3.tex")
    attempt("typeset_signs", V.typeset_signs, [f"{OUT_TAB}/*.tex", "outputs/numbers.tex", "outputs/numbers_v3.tex"])
