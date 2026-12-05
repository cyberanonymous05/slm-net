"""Aggregation with region-clustered statistics (tiles in the same region are spatially correlated)."""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy import stats

KEYS = ["cov", "strategy", "R", "snr"]


def tile_level(df: pd.DataFrame, metric: str, by=KEYS) -> pd.DataFrame:
    """Average over seeds within (method, tile, condition) -> one value per tile."""
    g = df.groupby(["method", "region", "cls", "tile", "detail"] + by, dropna=False)[metric].mean().reset_index()
    return g


def region_level(df: pd.DataFrame, metric: str, by=KEYS) -> pd.DataFrame:
    t = tile_level(df, metric, by)
    return t.groupby(["method", "region", "cls"] + by, dropna=False)[metric].mean().reset_index()


def boot_ci(values: np.ndarray, n=4000, seed=0, fn=np.mean):
    rng = np.random.RandomState(seed)
    v = np.asarray(values)
    idx = rng.randint(0, len(v), (n, len(v)))
    b = fn(v[idx], axis=1)
    return float(fn(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def summary(df, metric="rmse", by=KEYS) -> pd.DataFrame:
    r = region_level(df, metric, by)
    rows = []
    for key, g in r.groupby(["method"] + by, dropna=False):
        m, lo, hi = boot_ci(g[metric].values)
        rows.append(dict(zip(["method"] + by, key), mean=m, lo=lo, hi=hi, n_regions=len(g)))
    return pd.DataFrame(rows)


def holm(p):
    """Holm-Bonferroni adjusted p-values over the given family (NaN entries are left out and kept as NaN)."""
    p = np.asarray(p, float); out = np.full(p.shape, np.nan); ok = ~np.isnan(p)
    q = p[ok]; m = len(q)
    if m:
        order = np.argsort(q)
        adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * q[order]))
        res = np.empty(m); res[order] = adj; out[ok] = res
    return out


def paired_vs(df, ref="tps", metric="rmse", by=KEYS) -> pd.DataFrame:
    """Relative change of the region-mean metric versus `ref` (negative = better), bootstrap CI over regions,
    Wilcoxon signed-rank p on region differences, and the Holm-adjusted p over all conditions of the same method."""
    r = region_level(df, metric, by)
    piv = r.pivot_table(index=["region"] + by, columns="method", values=metric, dropna=False)
    rows = []
    for key, g in piv.groupby(level=list(range(1, 1 + len(by)))):
        for m in piv.columns:
            if m == ref or g[m].isna().all() or g[ref].isna().all():
                continue
            a, b = g[m].values, g[ref].values
            ok = ~np.isnan(a) & ~np.isnan(b)
            a, b = a[ok], b[ok]
            rel = (a.mean() - b.mean()) / b.mean() * 100
            rng = np.random.RandomState(0); idx = rng.randint(0, len(a), (4000, len(a)))
            bs = (a[idx].mean(1) - b[idx].mean(1)) / b[idx].mean(1) * 100
            try:
                p = stats.wilcoxon(a, b).pvalue
            except ValueError:
                p = np.nan
            rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,)), method=m, rel_change_pct=rel,
                             lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), wilcoxon_p=p, regions_better=int((a < b).sum()), n=len(a)))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = out.groupby("method").wilcoxon_p.transform(lambda s: holm(s.values))
    return out


CLASSICAL = ("tps_gpu", "ok", "uk", "idw", "linear", "tps", "nearest", "gmt", "ok_aniso")


def add_valsel_classical(df: pd.DataFrame, val_df: pd.DataFrame, cands=CLASSICAL, metric="rmse", by=("cov", "strategy"),
                         name="valsel_classical") -> pd.DataFrame:
    """Append rows for the classical method a practitioner would pick WITHOUT seeing the test data: in every condition,
    the classical method with the lowest region-mean metric on the VALIDATION tiles."""
    by = list(by)
    v = val_df[val_df.method.isin(cands)]
    r = region_level(v, metric, by)
    mm = r.groupby(["method"] + by, dropna=False)[metric].mean().reset_index()
    pick = mm.loc[mm.groupby(by, dropna=False)[metric].idxmin()][by + ["method"]].rename(columns={"method": "_pick"})
    sub = df[df.method.isin(cands)]
    m = sub.merge(pick, on=by, how="inner")
    sel = m[m.method == m["_pick"]].drop(columns="_pick").copy()
    sel["method"] = name
    return pd.concat([df, sel], ignore_index=True)


def add_best_classical(df: pd.DataFrame, cands=CLASSICAL, metric="rmse", by=KEYS, name="best_classical") -> pd.DataFrame:
    """Append rows for an *oracle* classical competitor: in every condition, the classical method with the lowest
    region-mean metric on the test set (selection on test makes this reference optimistic for the baselines)."""
    sub = df[df.method.isin(cands)]
    r = region_level(sub, metric, by)
    mm = r.groupby(["method"] + by, dropna=False)[metric].mean().reset_index()
    pick = mm.loc[mm.groupby(by, dropna=False)[metric].idxmin()][by + ["method"]].rename(columns={"method": "_pick"})
    m = sub.merge(pick, on=by, how="inner")
    best = m[m.method == m["_pick"]].drop(columns="_pick").copy()
    best["method"] = name
    return pd.concat([df, best], ignore_index=True)
