"""Tables and numbers for the robustness experiments added in revision 3:
random-ocean confirmation set, validation-selected classical reference, anisotropic kriging, real-survey cross-validation
(RSCV) and the uncertainty comparison against the kriging standard deviation. Every number in the paper that comes from these
experiments is written to outputs/numbers_v3.tex by this module."""
from __future__ import annotations
import os
import numpy as np, pandas as pd
from . import analysis as A

CL = [c for c in A.CLASSICAL]
NICE = {"slm_net": "SLM-Net", "slm_net_ens": "SLM-Net (ensemble)", "valsel_classical": "Best classical (selected on validation)",
        "best_classical": "Best classical (oracle, selected on test)", "ok": "Ordinary kriging", "ok_aniso": "Anisotropic kriging",
        "gmt": "GMT surface", "tps_gpu": "Thin-plate spline", "idw": "IDW", "uk": "Universal kriging", "tps": "Local TPS",
        "linear": "Linear", "nearest": "Nearest", "unet": "U-Net", "anp": "Attentive NP", "fno_only": "FNO-only", "gnn_only": "GNN-only",
        "slm_ens": "SLM-Net ensemble", "slm_ok": "SLM-Net mean + kriging s.d.", "slm_oka": "SLM-Net mean + anisotropic kriging s.d.",
        "slm_uq": "SLM-Net, heteroscedastic head", "slm_net_fp": "SLM-Net-FP (real footprints)", "unet_wide": "U-Net (wide)",
        "slm_net_fpt": "SLM-Net-FPT (tapered base, real footprints)"}


def _region_cond(d, metric="rmse"):
    d = d[(d.R == 64) & d.snr.isna()] if "R" in d else d
    return d.groupby(["region", "cov", "strategy", "tile"])[metric].mean().reset_index().groupby(["region", "cov", "strategy"])[metric].mean().unstack(["cov", "strategy"])


def gain(df, m, ref, n_boot=4000, seed=0):
    """Mean over conditions of the relative RMSE change of method m vs ref (%), region-bootstrap 95 % CI, n regions."""
    a, b = _region_cond(df[df.method == m]), _region_cond(df[df.method == ref])
    idx = a.index.intersection(b.index); cols = a.columns.intersection(b.columns)
    a, b = a.loc[idx, cols].values, b.loc[idx, cols].values
    rel = lambda A_, B_: float(np.mean((A_.mean(0) - B_.mean(0)) / B_.mean(0)) * 100)
    bi = np.random.RandomState(seed).randint(0, len(a), (n_boot, len(a)))
    bs = np.array([rel(a[i], b[i]) for i in bi])
    return rel(a, b), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(a)


def per_condition(df, m, ref, alpha=0.05):
    """Conditions better / significantly better (bootstrap CI) / significantly worse / total, and better / worse after the
    Holm correction of the Wilcoxon p-values over all conditions (family-wise error rate alpha)."""
    P = A.paired_vs(df[(df.R == 64) & df.snr.isna()], ref=ref, metric="rmse", by=["cov", "strategy"])
    P = P[P.method == m]
    hb = int(((P.p_holm < alpha) & (P.rel_change_pct < 0)).sum()); hw = int(((P.p_holm < alpha) & (P.rel_change_pct > 0)).sum())
    return int((P.rel_change_pct < 0).sum()), int((P.hi < 0).sum()), int((P.lo > 0).sum()), len(P), hb, hw


def with_refs(df, val_df):
    df = A.add_best_classical(df)
    return A.add_valsel_classical(df, val_df)


def table_sets(sets: dict, val_df, out_tex, nums: dict, method="slm_net", tags=None, prefix=""):
    """sets: {'Curated test': df, 'Random-ocean confirmation': df, 'Multibeam held-out': df}; numbers are written as
    \\<prefix><tag>Gain<Ref> etc. (tags default: Main, Confirm, Gmrt)."""
    tags = tags or ["Main", "Confirm", "Gmrt"]
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Test set & Regions & vs.\ best classical$^{a}$ & vs.\ oracle$^{b}$ & vs.\ OK & vs.\ anisotropic OK & vs.\ GMT \\",
             r"\midrule"]
    for k, (name, d) in enumerate(sets.items()):
        if not (d.method == method).any():          # this model was not evaluated on this set: no row, no numbers
            continue
        d = with_refs(d, val_df)
        cells = []
        for ref in ("valsel_classical", "best_classical", "ok", "ok_aniso", "gmt"):
            if not (d.method == ref).any():
                cells.append("--"); continue
            g, lo, hi, n = gain(d, method, ref)
            cells.append(f"{g:+.1f} [{lo:+.1f}, {hi:+.1f}]")
            tag = prefix + (tags[k] if k < len(tags) else f"Set{k}")
            refn = {"valsel_classical": "Valsel", "best_classical": "Oracle", "ok": "Ok", "ok_aniso": "Aniso", "gmt": "Gmt"}[ref]
            nums[f"{tag}Gain{refn}"] = f"{-g:.1f}"; nums[f"{tag}Gain{refn}Lo"] = f"{-hi:.1f}"; nums[f"{tag}Gain{refn}Hi"] = f"{-lo:.1f}"
            if ref == "valsel_classical":
                b, sw, sl, nc, hb, hw = per_condition(d, method, ref)
                nums[f"{tag}NBetter"], nums[f"{tag}NSig"], nums[f"{tag}NWorse"], nums[f"{tag}NCond"] = b, sw, sl, nc
                nums[f"{tag}NHolmBetter"], nums[f"{tag}NHolmWorse"] = hb, hw
                nums[f"{tag}Regions"] = n
        lines.append(f"{name} & {n} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(out_tex, "w").write("\n".join(lines) + "\n")


def rscv_tables(rscv_csv, out_tex, nums, n_boot=4000, prefix="Rscv"):
    """Primary endpoint (results/rscv_protocol.md): relative change of the MEAN TILE RMSE of single-model SLM-Net (averaged over
    seeds) vs. the classical method with the lowest mean tile RMSE on the validation-tile RSCV; 95 % CI from a bootstrap that
    resamples test + confirmation regions (all tiles of a drawn region)."""
    raw = pd.read_csv(rscv_csv)
    d = raw.groupby(["set", "region", "tile", "method"]).rmse.mean().reset_index()       # mean over seeds
    val, ev = d[d.set == "val"], d[d.set.isin(["test", "confirm"])].copy()
    ev["reg"] = ev.set + ":" + ev.region
    cl = [c for c in CL if c in set(d.method)]
    pick = val[val.method.isin(cl)].groupby("method").rmse.mean().idxmin() if len(val) else None
    oracle = ev[ev.method.isin(cl)].groupby("method").rmse.mean().idxmin()
    W = ev.pivot_table(index=["reg", "tile"], columns="method", values="rmse")
    W = W.dropna(axis=1, how="any")                                    # methods evaluated on every tile
    regs = W.index.get_level_values(0)
    S = W.groupby(regs).sum(); N = W.groupby(regs).size()                # per-region sums of tile RMSE, tile counts
    rel = lambda m, r, ix: float((S.loc[ix, m].sum() / S.loc[ix, r].sum() - 1) * 100)   # same tiles: ratio of tile means
    rs = np.random.RandomState(0); bi = rs.randint(0, len(S), (n_boot, len(S)))
    out = {}
    for m in [x for x in ("slm_net", "slm_net_ens", "slm_net_fp", "slm_net_fpt", "unet", "unet_wide", "fno_only", "gnn_only", "anp",
                          "ok_aniso", "ok", "gmt", "tps_gpu") if x in W.columns]:
        for tag, ref in (("Valsel", pick), ("Oracle", oracle)):
            if ref is None or m == ref or ref not in W.columns:
                continue
            g = rel(m, ref, S.index); bs = [rel(m, ref, S.index[i]) for i in bi]
            out[(m, tag)] = (g, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    P = prefix
    per_tile_better = int((W["slm_net"] < W[pick]).sum()) if pick in W and "slm_net" in W else None
    nums.update({f"{P}Tiles": int(len(W)), f"{P}Regions": int(len(S)), f"{P}TestTiles": int((ev.drop_duplicates("tile").set == "test").sum()),
                 f"{P}ConfirmTiles": int((ev.drop_duplicates("tile").set == "confirm").sum()), f"{P}ValTiles": int(val.tile.nunique()),
                 f"{P}Pick": NICE.get(pick, pick), f"{P}Oracle": NICE.get(oracle, oracle),
                 f"{P}MedFrac": f"{100 * raw.groupby('tile').frac.first().median():.1f}"})
    if per_tile_better is not None:
        nums[f"{P}TilesBetter"] = per_tile_better
    for tag, key in (("Valsel", f"{P}Gain"), ("Oracle", f"{P}GainOracle")):
        if ("slm_net", tag) in out:
            g, lo, hi = out[("slm_net", tag)]
            nums.update({key: f"{-g:.1f}", key + "Lo": f"{-hi:.1f}", key + "Hi": f"{-lo:.1f}"})
    for m, short in (("slm_net_ens", "Ens"), ("slm_net_fp", "Fp"), ("slm_net_fpt", "Fpt")):   # secondary models, vs the same pick
        if (m, "Valsel") in out:
            g, lo, hi = out[(m, "Valsel")]
            nums.update({f"{P}{short}Gain": f"{-g:.1f}", f"{P}{short}GainLo": f"{-hi:.1f}", f"{P}{short}GainHi": f"{-lo:.1f}"})
            nums[f"{P}{short}TilesBetter"] = int((W[m] < W[pick]).sum())
    mean_r = W.mean(0).sort_values()
    lines = [r"\begin{tabular}{lrr}", r"\toprule", r"Method & Mean tile RMSE (m) & vs.\ best classical$^{a}$ (\%) \\", r"\midrule"]
    for m, v in mean_r.items():
        if m not in NICE:
            continue
        if m.endswith("_ens") and m != "slm_net_ens":
            continue
        o = out.get((m, "Valsel"))
        lines.append(f"{NICE[m]} & {v:.1f} & " + (f"{o[0]:+.1f} [{o[1]:+.1f}, {o[2]:+.1f}]" if o else "--") + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(out_tex, "w").write("\n".join(lines) + "\n")
    return out, mean_r


def uq_tables(cal_csv, sd_csv, out_cal_tex, out_sd_tex, nums, n_boot=4000):
    c = pd.read_csv(cal_csv)
    agg = c.groupby("predictor")[["cover90_raw", "cover90_cal", "width90", "crps", "rank_corr", "rmse"]].mean()
    R = c.groupby(["region", "predictor"]).crps.mean().unstack()
    rs = np.random.RandomState(0); bi = rs.randint(0, len(R), (n_boot, len(R)))
    rel = lambda a, b, idx: float((R.loc[idx, a].mean() / R.loc[idx, b].mean() - 1) * 100)
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Predictor & Raw 90\,\% cover & Calibrated cover & Mean width (m) & CRPS (m) & Rank corr. \\", r"\midrule"]
    for p in [x for x in ("slm_ens", "slm_uq", "ok", "ok_aniso", "slm_ok", "slm_oka") if x in agg.index]:
        r = agg.loc[p]
        lines.append(f"{NICE[p]} & {r.cover90_raw:.2f} & {r.cover90_cal:.2f} & {r.width90:.0f} & {r.crps:.1f} & {r.rank_corr:.2f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(out_cal_tex, "w").write("\n".join(lines) + "\n")
    for m, mt in (("slm_ens", ""), ("slm_ok", "Hyb"), ("slm_oka", "HybA")):
        for ref, tag in (("ok", "Ok"), ("ok_aniso", "Aniso")):
            if ref in R.columns and m in R.columns:
                g = rel(m, ref, R.index); bs = [rel(m, ref, R.index[i]) for i in bi]
                nums.update({f"UqCrps{mt}Vs{tag}": f"{-g:.1f}", f"UqCrps{mt}Vs{tag}Lo": f"{-np.percentile(bs, 97.5):.1f}",
                             f"UqCrps{mt}Vs{tag}Hi": f"{-np.percentile(bs, 2.5):.1f}"})
    for p, tag in (("slm_ens", "Slm"), ("ok", "Ok"), ("ok_aniso", "Aniso"), ("slm_ok", "Hyb"), ("slm_oka", "HybA")):
        if p in agg.index:
            nums[f"UqCover{tag}Raw"] = f"{agg.loc[p].cover90_raw:.2f}"; nums[f"UqCover{tag}Cal"] = f"{agg.loc[p].cover90_cal:.2f}"
            nums[f"UqWidth{tag}"] = f"{agg.loc[p].width90:.0f}"; nums[f"UqRank{tag}"] = f"{agg.loc[p].rank_corr:.2f}"
    if sd_csv and os.path.exists(sd_csv):
        s = pd.read_csv(sd_csv)
        T = s.groupby(["base_strategy", "predictor", "policy"]).rmse.mean().unstack("policy")
        cols = [x for x in ("none", "random", "space_filling", "kriging_std", "ensemble_spread") if x in T.columns]
        lines = [r"\begin{tabular}{ll" + "r" * len(cols) + "}", r"\toprule",
                 r"Base geometry & Gridded by & " + " & ".join({"none": "No infill", "random": "Random", "space_filling": "Space-filling",
                                                                 "kriging_std": "Kriging s.d.", "ensemble_spread": "Ensemble spread"}[x] for x in cols) + r" \\",
                 r"\midrule"]
        for (st, pr), row in T.iterrows():
            lines.append(f"{st} & {NICE.get(pr, pr)} & " + " & ".join(f"{row[x]:.1f}" for x in cols) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        open(out_sd_tex, "w").write("\n".join(lines) + "\n")
        # workflow comparison: SLM-Net + its own uncertainty vs kriging + kriging s.d.
        a = s[(s.predictor == "slm_ens") & (s.policy == "ensemble_spread")].groupby("region").rmse.mean()
        b = s[(s.predictor == "ok") & (s.policy == "kriging_std")].groupby("region").rmse.mean()
        idx = a.index.intersection(b.index)
        g = float((a[idx].mean() / b[idx].mean() - 1) * 100)
        bi2 = rs.randint(0, len(idx), (n_boot, len(idx)))
        bs = [float((a[idx[i]].mean() / b[idx[i]].mean() - 1) * 100) for i in bi2]
        nums.update({"SurveyWorkflowGain": f"{-g:.1f}", "SurveyWorkflowGainLo": f"{-np.percentile(bs, 97.5):.1f}", "SurveyWorkflowGainHi": f"{-np.percentile(bs, 2.5):.1f}"})


def write_numbers(nums, path="outputs/numbers_v3.tex"):
    """LaTeX macros; digits in a name (not allowed in TeX control words) are spelled out: SpecRatioBand0 -> SpecRatioBandZero."""
    words = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]))
    with open(path, "w") as f:
        for k, v in sorted(nums.items()):
            k = "".join(words.get(ch, ch) for ch in k)
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


def _km_axis(ax, ticks):
    """Log x axis with plain-number ticks in km (no scientific notation, no minor labels)."""
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())


def spectra_assets(csv, out_pdf, nums, ref="ok", method="slm_net", others=("gmt", "tps_gpu", "unet"), n_boot=4000):
    """Error power per wavelength band, ratio to `ref`, and the share of the MSE reduction carried by each band.
    Region-bootstrap 95 % CIs. Averages: tiles -> regions -> regions (equal weight), per condition, then over conditions."""
    from . import plotstyle as PS
    from .run_spectra import EDGES_KM
    plt = PS.setup()
    d = pd.read_csv(csv)
    bcols = [c for c in d.columns if c.startswith("b") and c[1:].isdigit()]
    nb = len(bcols)
    d = d.groupby(["method", "cov", "strategy", "region", "tile"])[bcols].mean().reset_index()            # mean over seeds
    R = d.groupby(["method", "cov", "strategy", "region"])[bcols].mean()                                   # region means
    conds = sorted({(c, s) for c, s in zip(d["cov"], d.strategy)})
    regions = sorted(set(d.region))
    def cube(m):        # (cond, region, band)
        return np.stack([R.loc[(m, c, s)].reindex(regions)[bcols].values for c, s in conds])
    rs = np.random.RandomState(0); bi = rs.randint(0, len(regions), (n_boot, len(regions)))
    mids = np.sqrt(EDGES_KM[:-1] * EDGES_KM[1:])
    fig, ax = plt.subplots(1, 2, figsize=(PS.COL2, 2.5))
    Cref = cube(ref)
    for m in (method,) + tuple(o for o in others if o in set(d.method)):
        Cm = cube(m)
        ratio = lambda ix: np.nanmean(Cm[:, ix].mean(1) / Cref[:, ix].mean(1), axis=0)
        r0 = ratio(np.arange(len(regions))); bs = np.array([ratio(i) for i in bi])
        st = PS.style(m)
        ax[0].plot(mids, r0, label=PS.label(m), color=st["color"], marker=st["marker"], ls=st["ls"])
        if m == method:
            ax[0].fill_between(mids, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0), color=st["color"], alpha=0.15, lw=0)
    ax[0].axhline(1, color=PS.GREY, lw=0.8)
    _km_axis(ax[0], [5, 10, 20, 40, 80]); ax[0].set_xlabel("Wavelength (km)"); ax[0].set_ylabel(f"Error power / {PS.label(ref).lower()}")
    ax[0].set_title("a  Error power relative to kriging", loc="left"); ax[0].legend(loc="best")
    # share of the MSE reduction (vs ref) carried by each band, per condition
    Cm = cube(method)
    red = (Cref.mean(1) - Cm.mean(1))                     # (cond, band) m^2 reduction
    share = red / red.sum(1, keepdims=True)
    for k, (c, s) in enumerate(conds):
        ax[1].plot(mids, 100 * share[k], marker="o", label=f"{s}, {c * 100:g} %", color=[PS.BLUE, PS.ORANGE, PS.AQUA, PS.MAGENTA, PS.VIOLET][k % 5])
    ax[1].axhline(0, color=PS.GREY, lw=0.8)
    _km_axis(ax[1], [5, 10, 20, 40, 80]); ax[1].set_xlabel("Wavelength (km)"); ax[1].set_ylabel("Share of MSE reduction (%)")
    ax[1].set_title("b  Where SLM-Net's gain comes from", loc="left"); ax[1].legend(loc="best")
    fig.tight_layout(); fig.savefig(out_pdf); plt.close(fig)
    # numbers: share of the reduction at wavelengths below 16 km (bands whose upper edge <= 16 km), mean over conditions
    short = EDGES_KM[1:] <= 16.0 + 1e-9
    sh = 100 * share[:, short].sum(1)
    nums.update({"SpecShareShort": f"{sh.mean():.0f}", "SpecShareShortMin": f"{sh.min():.0f}", "SpecShareShortMax": f"{sh.max():.0f}",
                 "SpecShortKm": "16"})
    r_all = (Cm.mean(1) / Cref.mean(1)).mean(0)
    nums.update({f"SpecRatioBand{j}": f"{r_all[j]:.2f}" for j in range(nb)})
    return share


def distance_assets(csv, out_pdf, out_tex, nums, methods=("slm_net", "slm_net_fp", "slm_net_fpt", "ok", "ok_aniso", "gmt", "tps_gpu", "unet")):
    """RMSE as a function of the distance to the nearest sounding (interpolation vs. extrapolation), idealised vs. real footprints."""
    from . import plotstyle as PS
    plt = PS.setup()
    d = pd.read_csv(csv)
    d["geom"] = np.where(d.strategy == "footprint", "real", "ideal")
    g = d.groupby(["geom", "method", "bin", "lo_km", "hi_km"]).agg(sse=("sse", "sum"), n=("n", "sum")).reset_index()
    g["rmse"] = np.sqrt(g.sse / g.n)
    ref_m = "ok" if (d.method == "ok").any() else d.method.iloc[0]      # cell counts are identical for every method
    share = d[(d.method == ref_m) & (d.seed == d[d.method == ref_m].seed.min())].groupby(["geom", "bin"]).n.sum()
    share = share / share.groupby(level=0).transform("sum") * 100
    fig, ax = plt.subplots(1, 2, figsize=(PS.COL2, 2.4), sharey=True)
    for k, (geom, title) in enumerate((("ideal", "a  Idealised geometries"), ("real", "b  Real survey footprints"))):
        for m in [x for x in methods if x in set(g.method)]:
            r = g[(g.geom == geom) & (g.method == m)].sort_values("bin")
            if not len(r):
                continue
            mid = np.where(np.isfinite(r.hi_km) & (r.hi_km < 1e8), (r.lo_km + r.hi_km) / 2, r.lo_km * 1.5)
            var = {"slm_net_fp": ("SLM-Net-FP", "--"), "slm_net_fpt": ("SLM-Net-FPT", ":")}
            st = PS.style(m if m not in var else "slm_net")
            ax[k].plot(mid, r.rmse, label=var[m][0] if m in var else PS.label(m), color=st["color"], marker=st["marker"],
                       ls=(var[m][1] if m in var else st["ls"]))
        _km_axis(ax[k], [1, 2, 5, 10, 20, 50]); ax[k].set_yscale("log"); ax[k].set_xlabel("Distance to the nearest sounding (km)"); ax[k].set_title(title, loc="left")
    ax[0].set_ylabel("RMSE (m)"); ax[1].legend(loc="best")
    fig.tight_layout(); fig.savefig(out_pdf); plt.close(fig)
    T = g.pivot_table(index=["geom", "lo_km", "hi_km"], columns="method", values="rmse")
    cols = [m for m in methods if m in T.columns]
    lines = [r"\begin{tabular}{ll" + "r" * (len(cols) + 1) + "}", r"\toprule",
             r"Layout & Distance (km) & Cells (\%) & " + " & ".join({"slm_net_fp": "SLM-Net-FP", "slm_net_fpt": "SLM-Net-FPT"}.get(c, NICE.get(c, c)) for c in cols) + r" \\", r"\midrule"]
    for (geom, lo, hi), row in T.iterrows():
        b = int(d[(d.geom == geom) & (d.lo_km == lo)].bin.iloc[0])
        rng = f"{lo:g}--{hi:g}" if hi < 1e8 else f"$>${lo:g}"
        lines.append(f"{'Idealised' if geom == 'ideal' else 'Real footprints'} & {rng} & {share.loc[(geom, b)]:.0f} & " + " & ".join(f"{row[c]:.0f}" for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(out_tex, "w").write("\n".join(lines) + "\n")
    # numbers: share of cells farther than 10 km from any sounding; RMSE ratios SLM-Net / OK near (<5 km) and far (>20 km)
    for geom, tag in (("ideal", "Ideal"), ("real", "Real")):
        far = share.loc[geom][[b for b in share.loc[geom].index if d[(d.geom == geom) & (d.bin == b)].lo_km.iloc[0] >= 10]].sum()
        nums[f"Dist{tag}FarPct"] = f"{far:.0f}"
        for zone, sel in (("Near", lambda r: r.hi_km <= 5), ("Far", lambda r: r.lo_km >= 20)):
            a = g[(g.geom == geom) & sel(g)]
            ref = "ok" if "ok" in set(a.method) else None
            if "slm_net" in set(a.method) and ref:
                s_ = a[a.method == "slm_net"]; o_ = a[a.method == ref]
                rs = np.sqrt(s_.sse.sum() / s_.n.sum()); ro = np.sqrt(o_.sse.sum() / o_.n.sum())
                nums[f"Dist{tag}{zone}VsOk"] = f"{(rs / ro - 1) * 100:+.1f}"


# ---------------------------------------------------------------------------------------------------------------- revision 3b
GEOMS = ["random", "uniform", "clustered", "transect", "swath", "footprint"]
GNAME = {"random": "Random", "uniform": "Stratified", "clustered": "Clustered", "transect": "Ship tracks", "swath": "Swaths",
         "footprint": "Real survey footprints"}
ABBR = {"ok": "OK", "ok_aniso": "aOK", "gmt": "GMT", "tps_gpu": "TPS", "tps": "lTPS", "idw": "IDW", "uk": "UK",
        "linear": "Lin", "nearest": "NN"}


def valsel_pick(val_df, cands=A.CLASSICAL, metric="rmse", by=("cov", "strategy")):
    """The classical method chosen on validation tiles in every condition (as in analysis.add_valsel_classical)."""
    by = list(by)
    v = val_df[val_df.method.isin(cands)]
    r = A.region_level(v, metric, by)
    mm = r.groupby(["method"] + by, dropna=False)[metric].mean().reset_index()
    return mm.loc[mm.groupby(by, dropna=False)[metric].idxmin()].set_index(by)["method"]


def _pooled(sets, val_df):
    """The test sets pooled region by region (a region of each set is one cluster), with the validation-selected reference."""
    out = []
    for k, d in sets.items():
        d = with_refs(d, val_df).copy()
        d["region"] = k + ":" + d["region"].astype(str)
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    return d[(d.R == 64) & d.snr.isna()] if "R" in d else d


def decision_assets(sets, vdf, fp_sets, vfp, out_pdf, out_csv, nums, fp_model="slm_net_fp", alpha=0.05):
    """Practitioner's decision map: for every sounding geometry x coverage, the RMSE change of the learned model against the
    classical method a practitioner would pick on validation tiles, pooled over the three test sets (95 % region-bootstrap CI;
    Wilcoxon signed-rank p over regions, Holm-corrected over every cell of the map). Idealised geometries: SLM-Net; real
    survey footprints: the footprint-aware model (SLM-Net shown for comparison)."""
    from . import plotstyle as PS
    rows = []
    P = A.paired_vs(_pooled(sets, vdf), ref="valsel_classical", metric="rmse", by=["cov", "strategy"])
    pick = valsel_pick(vdf)
    for _, r in P[P.method == "slm_net"].iterrows():
        rows.append(dict(row=r.strategy, model="slm_net", cov=r["cov"], gain=r.rel_change_pct, lo=r.lo, hi=r.hi,
                         p=r.wilcoxon_p, n=r.n, ref=pick.get((r["cov"], r.strategy))))
    if fp_sets:
        Pf = A.paired_vs(_pooled(fp_sets, vfp), ref="valsel_classical", metric="rmse", by=["cov", "strategy"])
        pickf = valsel_pick(vfp)
        for m, row in ((fp_model, "footprint"), ("slm_net", "footprint_main")):
            for _, r in Pf[Pf.method == m].iterrows():
                rows.append(dict(row=row, model=m, cov=r["cov"], gain=r.rel_change_pct, lo=r.lo, hi=r.hi, p=r.wilcoxon_p, n=r.n,
                                 ref=pickf.get((r["cov"], r.strategy))))
    D = pd.DataFrame(rows)
    D["p_holm"] = A.holm(D.p.values)
    D["verdict"] = np.where((D.p_holm < alpha) & (D.gain < 0), "learned", np.where((D.p_holm < alpha) & (D.gain > 0), "classical", "tie"))
    D.to_csv(out_csv, index=False)
    order = [g for g in GEOMS if g in set(D.row)] + (["footprint_main"] if "footprint_main" in set(D.row) else [])
    covs = sorted(set(D["cov"]))
    names = {**GNAME, "footprint": f"Real footprints ({NICE.get(fp_model, fp_model).split(' (')[0]})",
             "footprint_main": "Real footprints (SLM-Net)"}
    plt = PS.setup()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list("div", ["#1b5fae", "#e8e8e8", "#c0561a"])     # learned better | tie | classical better
    lim = max(5.0, float(np.ceil(np.nanmax(np.abs(D.gain)))))
    M = np.full((len(order), len(covs)), np.nan)
    fig, ax = plt.subplots(figsize=(PS.COL2 * 0.72, 0.42 * len(order) + 0.9))
    for i, g in enumerate(order):
        for j, c in enumerate(covs):
            r = D[(D.row == g) & np.isclose(D["cov"], c)]
            if not len(r):
                continue
            r = r.iloc[0]; M[i, j] = r.gain
            sig = r.verdict != "tie"
            dark = abs(r.gain) / lim > 0.55                      # light text on the saturated ends of the scale
            ax.text(j, i - 0.12, f"{r.gain:+.1f}" + ("*" if sig else ""), ha="center", va="center", fontsize=7.5,
                    fontweight="bold" if sig else "normal", color="white" if dark else PS.INK)
            ax.text(j, i + 0.25, f"vs {ABBR.get(r.ref, r.ref)}", ha="center", va="center", fontsize=5.5,
                    color="white" if dark else PS.INK2)
    im = ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(len(covs)), [f"{c * 100:g} %" for c in covs]); ax.set_yticks(range(len(order)), [names[g] for g in order])
    ax.set_xlabel("Coverage (share of the 1.8-km lattice with a sounding)")
    ax.tick_params(length=0); ax.grid(False)
    n_ideal = sum(g in GEOMS[:5] for g in order)
    if 0 < n_ideal < len(order):
        ax.axhline(n_ideal - 0.5, color="white", lw=2.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("RMSE change vs validation-selected classical (%)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    fig.tight_layout(); fig.savefig(out_pdf); plt.close(fig)
    main = D[D.row.isin([g for g in GEOMS])]
    nums.update({"DecisionNCells": len(main), "DecisionNLearned": int((main.verdict == "learned").sum()),
                 "DecisionNTie": int((main.verdict == "tie").sum()), "DecisionNClassical": int((main.verdict == "classical").sum()),
                 "DecisionMaxGain": f"{-main.gain.min():.1f}", "DecisionMinRegions": int(main.n.min()), "DecisionMaxRegions": int(main.n.max())})
    for g in order:
        r = D[D.row == g]
        tag = {"random": "Rand", "uniform": "Unif", "clustered": "Clus", "transect": "Ship", "swath": "Swath", "footprint": "Fp",
               "footprint_main": "FpMain"}[g]
        nums[f"Decision{tag}Learned"] = int((r.verdict == "learned").sum()); nums[f"Decision{tag}Classical"] = int((r.verdict == "classical").sum())
    return D


def _rel_regions(s, sel_a, sel_b, n_boot=4000, seed=0, col="rmse"):
    """Relative change (%) of the mean of region means, rows sel_a vs rows sel_b (same tiles); 95 % region-bootstrap CI."""
    a = s[sel_a].groupby("region")[col].mean(); b = s[sel_b].groupby("region")[col].mean()
    idx = a.index.intersection(b.index); a, b = a[idx].values, b[idx].values
    bi = np.random.RandomState(seed).randint(0, len(a), (n_boot, len(a)))
    bs = (a[bi].mean(1) / b[bi].mean(1) - 1) * 100
    return float((a.mean() / b.mean() - 1) * 100), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(a)


def uq_fp_tables(cal_csv, lp_csv, out_cal_tex, out_lp_tex, nums, ref="ok_aniso", n_boot=4000):
    """Uncertainty and line planning on real survey layouts (results/uq_fp_protocol.md; reference kriging fixed there)."""
    nice = {"fp_ens": "SLM-Net-FP ensemble", "slm_ens": "SLM-Net ensemble", "ok": "Ordinary kriging", "ok_aniso": "Anisotropic kriging",
            "fp_ok": "SLM-Net-FP mean + kriging s.d.", "fp_oka": "SLM-Net-FP mean + anisotropic kriging s.d."}
    c = pd.read_csv(cal_csv)
    agg = c.groupby("predictor")[["cover90_raw", "cover90_cal", "width90", "crps", "rank_corr", "rmse"]].mean()
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Predictor & Raw 90\,\% cover & Calibrated cover & Mean width (m) & CRPS (m) & Rank corr. \\", r"\midrule"]
    for p in [x for x in ("fp_ens", "slm_ens", "ok", "ok_aniso", "fp_ok", "fp_oka") if x in agg.index]:
        r = agg.loc[p]
        lines.append(f"{nice[p]} & {r.cover90_raw:.2f} & {r.cover90_cal:.2f} & {r.width90:.0f} & {r.crps:.1f} & {r.rank_corr:.2f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(out_cal_tex, "w").write("\n".join(lines) + "\n")
    for m, tag in (("fp_ens", "Ens"), ("fp_oka" if ref == "ok_aniso" else "fp_ok", "Hyb"), ("slm_ens", "Main")):
        if m in agg.index and ref in agg.index:
            g, lo, hi, n = _rel_regions(c, c.predictor == m, c.predictor == ref, n_boot, col="crps")
            nums.update({f"UqFpCrps{tag}": f"{-g:.1f}", f"UqFpCrps{tag}Lo": f"{-hi:.1f}", f"UqFpCrps{tag}Hi": f"{-lo:.1f}"})
    for p, tag in (("fp_ens", "Ens"), ("ok", "Ok"), ("ok_aniso", "Aniso"), ("fp_ok", "Hyb"), ("fp_oka", "HybA")):
        if p in agg.index:
            nums[f"UqFpCover{tag}Raw"] = f"{agg.loc[p].cover90_raw:.2f}"; nums[f"UqFpCover{tag}Cal"] = f"{agg.loc[p].cover90_cal:.2f}"
            nums[f"UqFpWidth{tag}"] = f"{agg.loc[p].width90:.0f}"; nums[f"UqFpRank{tag}"] = f"{agg.loc[p].rank_corr:.2f}"
    if not (lp_csv and os.path.exists(lp_csv)):
        return
    s = pd.read_csv(lp_csv)
    pols = [x for x in ("none", "random", "space_filling", "kriging_std", "kriging_aniso_std", "ensemble_spread", "oracle_best") if x in set(s.policy)]
    pname = {"none": "No new line", "random": "Random", "space_filling": "Space-filling", "kriging_std": "OK s.d.",
             "kriging_aniso_std": "aOK s.d.", "ensemble_spread": "Ensemble spread", "oracle_best": "Oracle$^{a}$"}
    T = s.groupby(["base_cov", "predictor", "policy", "region"]).rmse.mean().groupby(["base_cov", "predictor", "policy"]).mean().unstack("policy")
    lines = [r"\begin{tabular}{ll" + "r" * len(pols) + "}", r"\toprule",
             r"Existing survey & Gridded by & " + " & ".join(pname[x] for x in pols) + r" \\", r"\midrule"]
    for (bc, pr), row in T.iterrows():
        lines.append(f"{bc * 100:g}\\,\\% footprint & {nice.get(pr, NICE.get(pr, pr)).replace(' ensemble', '')} & " +
                     " & ".join(f"{row[x]:.1f}" for x in pols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(out_lp_tex, "w").write("\n".join(lines) + "\n")
    sel = lambda pr, po: (s.predictor == pr) & (s.policy == po)
    refpol = "kriging_aniso_std" if ref == "ok_aniso" else "kriging_std"
    for tag, a_, b_ in (("LineSpreadVsRandom", sel("fp_ens", "ensemble_spread"), sel("fp_ens", "random")),
                        ("LineWorkflow", sel("fp_ens", "ensemble_spread"), sel(ref, refpol)),
                        ("LineWorkflowOk", sel("fp_ens", "ensemble_spread"), sel("ok", "kriging_std")),
                        ("LineSpreadVsKrig", sel("fp_ens", "ensemble_spread"), sel("fp_ens", refpol)),
                        ("LineSpreadVsSpace", sel("fp_ens", "ensemble_spread"), sel("fp_ens", "space_filling")),
                        ("LineKrigVsRandom", sel(ref, refpol), sel(ref, "random"))):
        if a_.any() and b_.any():
            g, lo, hi, n = _rel_regions(s, a_, b_, n_boot)
            nums.update({tag: f"{-g:.1f}", tag + "Lo": f"{-hi:.1f}", tag + "Hi": f"{-lo:.1f}"})
    R = s[s.predictor == "fp_ens"].groupby(["policy", "region"]).rmse.mean().groupby("policy").mean()
    if {"random", "oracle_best"} <= set(R.index) and R["random"] > R["oracle_best"]:
        for po, tag in (("ensemble_spread", "Spread"), (refpol, "Krig"), ("space_filling", "Space")):
            if po in R.index:
                nums[f"LineOracleShare{tag}"] = f"{(R['random'] - R[po]) / (R['random'] - R['oracle_best']) * 100:.0f}"


def regional_assets(json_path, out_pdf, nums, fp_model="slm_net_fp", ref="ok_aniso"):
    """Figure and numbers of the 4 x 4 degree regional demonstration (slmnet/run_regional.py)."""
    import json
    from . import plotstyle as PS
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    res = json.load(open(json_path)); d = os.path.dirname(json_path); reg = res["region"]
    M = res["methods"]
    truth = np.load(f"{d}/{reg}_truth.npy"); snd = np.load(f"{d}/{reg}_soundings.npz")
    have = [m for m in (fp_model, ref, "gmt") if m in M]
    grids = {m: np.load(f"{d}/{reg}_{m}.npy") for m in have}
    spread_f = f"{d}/{reg}_{fp_model}_spread.npy"
    plt = PS.setup()
    import copy
    fig, ax = plt.subplots(2, 4, figsize=(PS.COL2, 3.6), constrained_layout=True)
    vmin, vmax = np.nanpercentile(truth, 1), np.nanpercentile(truth, 99)
    elim = float(np.nanpercentile(np.abs(np.concatenate([(g - truth).ravel() for g in grids.values()])), 99))
    seq = copy.copy(plt.get_cmap("Blues")); seq.set_bad("#bdbdbd")                       # grey: cells no usable window covered
    div = LinearSegmentedColormap.from_list("div", ["#1b5fae", "#e8e8e8", "#c0561a"]); div.set_bad("#bdbdbd")
    pur = copy.copy(plt.get_cmap("Purples")); pur.set_bad("#bdbdbd")
    short = {fp_model: "SLM-Net-FP", "slm_net": "SLM-Net", "ok": "Ordinary kriging", "ok_aniso": "Aniso. kriging", "gmt": "GMT surface"}
    def show(a, z, title, cmap, norm=None, **kw):
        im = a.imshow(z, cmap=cmap, norm=norm, interpolation="nearest", **kw)
        a.set_title(title, fontsize=6.5, loc="left"); a.set_xticks([]); a.set_yticks([])
        return im
    im0 = show(ax[0, 0], truth, "(a) ETOPO 2022 + soundings", seq, vmin=vmin, vmax=vmax)
    ax[0, 0].plot(snd["cx"] - 0.5, snd["cy"] - 0.5, ",", color=PS.INK, alpha=0.7)
    ax[0, 0].set_xlim(-0.5, truth.shape[1] - 0.5); ax[0, 0].set_ylim(truth.shape[0] - 0.5, -0.5)
    ime = None
    for k, m in enumerate(have):
        show(ax[0, k + 1], grids[m], f"({'bcd'[k]}) {short.get(m, m)}, {M[m]['rmse']:.0f} m", seq, vmin=vmin, vmax=vmax)
        ime = show(ax[1, k + 1], grids[m] - truth, f"({'fgh'[k]}) error of ({'bcd'[k]})", div, norm=TwoSlopeNorm(0, -elim, elim))
    for k in range(len(have) + 1, 4):
        ax[0, k].axis("off"); ax[1, k].axis("off")
    if os.path.exists(spread_f):
        ims = show(ax[1, 0], np.load(spread_f), "(e) SLM-Net-FP ensemble spread", pur)
        cb = fig.colorbar(ims, ax=ax[1, 0], shrink=0.8, pad=0.02); cb.ax.tick_params(labelsize=5.5); cb.set_label("m", fontsize=6)
    else:
        ax[1, 0].axis("off")
    cb = fig.colorbar(im0, ax=ax[0, 3], shrink=0.8, pad=0.02); cb.ax.tick_params(labelsize=5.5); cb.set_label("depth (m)", fontsize=6)
    if ime is not None:
        cb = fig.colorbar(ime, ax=ax[1, 3], shrink=0.8, pad=0.02); cb.ax.tick_params(labelsize=5.5); cb.set_label("error (m)", fontsize=6)
    fig.savefig(out_pdf); plt.close(fig)
    nums.update({"RegionalNSound": res["n_soundings"], "RegionalSurveyedPct": f"{res['surveyed_frac'] * 100:.0f}",
                 "RegionalCovPct": f"{res['cov'] * 100:g}", "RegionalFarPct": f"{res['share_far'] * 100:.0f}",
                 "RegionalCommonPct": f"{res.get('common_frac', 1) * 100:.1f}"})
    for m, tag in ((fp_model, "Fp"), ("slm_net", "Slm"), ("ok", "Ok"), ("ok_aniso", "Aniso"), ("gmt", "Gmt")):
        if m in M:
            nums[f"RegionalRmse{tag}"] = f"{M[m]['rmse']:.0f}"; nums[f"RegionalSec{tag}"] = f"{M[m]['seconds']:.0f}"
            nums[f"RegionalRmseFar{tag}"] = f"{M[m]['rmse_far']:.0f}"
    for m, tag in ((ref, "Aniso"), ("ok", "Ok"), ("gmt", "Gmt")):
        if fp_model in M and m in M:
            nums[f"RegionalGainFpVs{tag}"] = f"{(1 - M[fp_model]['rmse'] / M[m]['rmse']) * 100:.1f}"


MODEL_ROWS = (("slm_net", "SLM-Net", "16.9 M"), ("slm_net_ens", "SLM-Net, 4-model ensemble", "4 $\\times$ 16.9 M"),
              ("slm_net_fp", "SLM-Net-FP (real-footprint training)", "16.9 M"), ("fno_only", "FNO-only (no graph layers)", "16.8 M"),
              ("gnn_only", "GNN-only (no Fourier operator)", "0.13 M"), ("unet", "U-Net", "4.4 M"),
              ("unet_wide", "U-Net, wide (capacity control)", "17.5 M"), ("anp", "Attentive neural process", "0.12 M"),
              ("ok_aniso", "Anisotropic kriging", "--"), ("ok", "Ordinary kriging", "--"), ("gmt", "GMT surface", "--"),
              ("tps_gpu", "Thin-plate spline (SLM-Net's base)", "--"))


def table_models(sets: dict, val_df, fp_sets: dict, val_fp, out_tex, nums, rows=MODEL_ROWS):
    """Every model against the classical method selected on validation (per condition): mean relative RMSE change (%) with a
    region-bootstrap 95 % CI on each idealised test set, and on the three real-footprint sets pooled (73 regions)."""
    S = {k: with_refs(v, val_df) for k, v in sets.items()}
    F = _pooled(fp_sets, val_fp) if fp_sets else None
    tag = lambda c: "Main" if c.startswith("Curated") else ("Confirm" if c.startswith("Random") else "Gmrt")
    cols = list(S)
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Model & Parameters & " + " & ".join(c.split(" (")[0] for c in cols) + r" & Real footprints, pooled \\", r"\midrule"]
    fmt = lambda g: f"{g[0]:+.1f} [{g[1]:+.1f}, {g[2]:+.1f}]"
    for m, name, npar in rows:
        cells = []
        for c in cols:
            d = S[c]
            if (d.method == m).any():
                g = gain(d, m, "valsel_classical"); cells.append(fmt(g))
                nums[f"Model{m.replace('_', '').title()}{tag(c)}"] = f"{-g[0]:.1f}"
            else:
                cells.append("--")
        if F is not None and (F.method == m).any():
            g = gain(F, m, "valsel_classical"); cells.append(fmt(g))
            nums[f"Model{m.replace('_', '').title()}FpPooled"] = f"{-g[0]:.1f}"
        else:
            cells.append("--")
        lines.append(f"{name} & {npar} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(out_tex, "w").write("\n".join(lines) + "\n")


def typeset_signs(paths):
    """Typographic minus/plus signs in generated LaTeX: '-3.8' -> '$-$3.8' in tables and '\\ensuremath{-}3.8' in number macros.
    A hyphen counts as a sign only if a digit follows and no letter, digit, backslash or hyphen precedes it (so 'SLM-Net' and the
    ranges '0--2' are left alone). Idempotent."""
    import re, glob as _g
    sign = re.compile(r"(?<![-A-Za-z\\\d$}])([-+])(?=\d)")
    # a rounded value of zero carries no sign: '-0.0', '$-$0.0' and '\ensuremath{-}0.0' -> '0.0'
    zero = re.compile(r"(?:\$[-+]\$|\\ensuremath\{[-+]\}|(?<![-A-Za-z\\\d$}])[-+])(0\.0+)(?![\d])")
    for p in paths:
        for f in sorted(_g.glob(p)):
            s = open(f).read()
            s0 = s
            s = zero.sub(lambda m: m.group(1), s)
            if f.endswith(("numbers.tex", "numbers_v3.tex")):
                t = re.sub(r"(\\newcommand\{\\[A-Za-z]+\}\{)([-+])(?=\d)", lambda m: m.group(1) + r"\ensuremath{" + m.group(2) + "}", s)
            else:
                t = sign.sub(lambda m: "$" + m.group(1) + "$", s)
            if t != s0:
                open(f, "w").write(t)


SUPP_METHODS = [("slm_net", "SLM-Net"), ("slm_net_ens", "SLM-Net, ensemble"), ("slm_net_fp", "SLM-Net-FP"), ("fno_only", "FNO-only"),
                ("gnn_only", "GNN-only"), ("unet", "U-Net"), ("unet_wide", "U-Net, wide"), ("anp", "Attentive NP"),
                ("ok_aniso", "Anisotropic kriging"), ("ok", "Ordinary kriging"), ("uk", "Universal kriging"),
                ("gmt", "GMT surface"), ("tps_gpu", "Thin-plate spline (global)"), ("tps", "Thin-plate spline (local)"),
                ("idw", "IDW"), ("linear", "Linear (Delaunay)"), ("nearest", "Nearest neighbour")]


def table_metrics(df, out_tex, methods=SUPP_METHODS):
    """Supplement: all metrics, mean over the 25 idealised conditions of region-mean values (single models averaged over seeds).
    Bias is reported as the mean absolute tile bias."""
    d = df[(df.R == 64) & df.snr.isna()].copy(); d["abs_bias"] = d["bias"].abs()
    cols = [("rmse", "RMSE (m)", "{:.1f}"), ("mae", "MAE (m)", "{:.1f}"), ("abs_bias", "$|$Bias$|$ (m)", "{:.1f}"),
            ("slope_rmse", "Slope RMSE ($^\\circ$)", "{:.2f}"), ("lap_rmse", "Curvature RMSE", "{:.1f}"),
            ("ssim", "SSIM", "{:.3f}"), ("moran_err", "Moran's $I$ of error", "{:.3f}")]
    rows = []
    for m, lab in methods:
        g = d[d.method == m]
        if not len(g):
            continue
        r = g.groupby(["cov", "strategy", "region", "tile"])[[c for c, _, _ in cols]].mean().groupby(["cov", "strategy", "region"]).mean()
        v = r.groupby(["cov", "strategy"]).mean().mean()
        rows.append(" & ".join([lab] + [f.format(v[c]) for c, _, f in cols]) + r" \\")
    open(out_tex, "w").write("\\begin{tabular}{l" + "r" * len(cols) + "}\n\\toprule\nMethod & " + " & ".join(h for _, h, _ in cols)
                             + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def table_class(df, out_tex, conds=((0.05, "random"), (0.02, "clustered"), (0.05, "transect"))):
    """Supplement: SLM-Net by seafloor type (curated test set): relative RMSE change vs its spline base, anisotropic kriging and the
    test-set oracle, with the number of regions. Few regions per type: descriptive only."""
    import numpy as _np
    d = df[(df.R == 64) & df.snr.isna()]
    names = {"random": "random", "clustered": "clustered", "transect": "ship tracks"}
    rows = []
    for c, s in conds:
        rows.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{c * 100:g}\\% coverage, {names[s]}}}}} \\\\")
        for cl in ["margin", "ridge", "trench", "seamount", "abyssal", "fracture"]:
            sub = d[_np.isclose(d["cov"], c) & (d.strategy == s) & (d.cls == cl)]
            r = A.region_level(sub, "rmse", by=["cov", "strategy"]).groupby("method").rmse.mean()
            f = lambda ref: f"{(r['slm_net'] / r[ref] - 1) * 100:+.1f}"
            rows.append(" & ".join([cl.capitalize(), str(sub.region.nunique()), f("tps_gpu"), f("ok_aniso"), f("best_classical")]) + r" \\")
    open(out_tex, "w").write("\\begin{tabular}{lrrrr}\n\\toprule\nSeafloor type & Regions & vs.\\ spline base & vs.\\ anisotropic kriging & vs.\\ oracle \\\\\n"
                             "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
