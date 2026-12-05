"""Uncertainty: SLM-Net deep ensemble vs. the kriging standard deviation (ordinary and anisotropic kriging).

Every predictor gives a mean and a standard deviation; each is conformally calibrated on VALIDATION tiles (one scale per
coverage x geometry, the 90th percentile of |error| / sigma), then scored on test tiles with
  * coverage of the calibrated 90 % interval, its mean width,
  * the continuous ranked probability score (CRPS, Gaussian predictive distribution, metres; a proper score: lower is better),
  * Spearman correlation between |error| and sigma inside each tile.
Survey design: 1 % extra soundings placed where (a) the ensemble spread or (b) the kriging standard deviation is largest,
(c) at random or (d) space-filling; each resulting sounding set is then gridded both by the SLM-Net ensemble and by kriging.

    SLM_KRIGE_CPU=1 python -m slmnet.run_uq_cmp --runs runs/main --out results/uq_cmp
"""
from __future__ import annotations
import argparse, math, os
import numpy as np, pandas as pd, torch
from . import core, models, train, evalkit, classical as C
from .run_eval import load_nets
from .run_uq import ens_predict, _infill_cells, _rank

Z90 = 1.6448536


def crps_gauss(m, s, y):
    z = (y - m) / s
    pdf = torch.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
    return s * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi))


class _Memo:
    """Compute each base predictor once per sounding batch (the hybrid predictors reuse it). Each entry keeps a reference to
    its batch, so the batch's id and storage cannot be reused by another batch while the entry lives."""
    def __init__(self, fn, size=96):
        self.fn, self.size, self.cache = fn, size, {}

    def __call__(self, sb):
        k = (id(sb), sb.pos.data_ptr(), tuple(sb.pos.shape))
        hit = self.cache.get(k)
        if hit is None:
            if len(self.cache) >= self.size:
                self.cache.pop(next(iter(self.cache)))
            hit = self.cache[k] = (sb, self.fn(sb))
        return hit[1]


def predictors(fns, uq_nets=()):
    """slm_ens: deep-ensemble mean and spread. ok / ok_aniso: kriging mean and kriging standard deviation.
    slm_ok / slm_oka: hybrid - SLM-Net ensemble mean with the (anisotropic) kriging standard deviation as the uncertainty.
    slm_uq: heteroscedastic SLM-Net (beta-NLL head), mixture of its members: mean of means, total std (aleatoric + spread)."""
    ok, oka = C.Classical("ok"), C.Classical("ok_aniso")
    e = _Memo(lambda sb: ens_predict(fns, sb, 64)); k = _Memo(lambda sb: ok.mean_std(sb, 64)); ka = _Memo(lambda sb: oka.mean_std(sb, 64))
    P = {"slm_ens": e, "ok": k, "ok_aniso": ka,
         "slm_ok": lambda sb: (e(sb)[0], k(sb)[1]), "slm_oka": lambda sb: (e(sb)[0], ka(sb)[1])}
    if uq_nets:
        def uq(sb):
            ms, vs = [], []
            for net in uq_nets:
                mn, lv = net(sb, 64, with_var=True)
                sd = sb.sd[:, :, None, None]
                ms.append(mn.float() * sd + sb.mu[:, :, None, None]); vs.append(torch.exp(lv.float()) * sd ** 2)
            M, V = torch.stack(ms), torch.stack(vs)
            return M.mean(0), (V.mean(0) + M.var(0, unbiased=False)).sqrt()
        P["slm_uq"] = uq
    return P


@torch.no_grad()
def calibration(P, split_val, split_test, covs=(0.02, 0.05), strategies=("random", "clustered", "transect", "swath"),
                on_val=None, on_test=None):
    """on_val / on_test: called before sounding sets are drawn on the validation / test tiles (the real-footprint geometry uses
    a different footprint bank for each)."""
    evv, evt = evalkit.Evaluator(split_val), evalkit.Evaluator(split_test)
    on_val, on_test = on_val or (lambda: None), on_test or (lambda: None)
    rows = []
    for cov in covs:
        for st in strategies:
            for name, f in P.items():
                r = []
                on_val()
                for sb, tgt, lat in evv.chunks(cov, st, 64):
                    m, s = f(sb)
                    r.append(((m - tgt).abs() / s.clamp_min(1e-3)).flatten())
                r = torch.cat(r)
                scale = torch.quantile(r[torch.randperm(len(r), device=r.device)[:5_000_000]], 0.9).item()
                a = 0
                on_test()
                for sb, tgt, lat in evt.chunks(cov, st, 64):
                    m, s = f(sb)
                    s = s.clamp_min(1e-3); err = (m - tgt).abs()
                    sc = s * scale / Z90
                    for i in range(len(tgt)):
                        e_i, s_i = err[i].flatten(), s[i].flatten()
                        rows.append(dict(cov=cov, strategy=st, predictor=name, tile=a + i, region=split_test["meta"][a + i]["region"],
                                         conformal_scale=scale, rmse=((m[i] - tgt[i]) ** 2).mean().sqrt().item(),
                                         cover90_raw=(e_i <= Z90 * s_i).float().mean().item(), cover90_cal=(e_i <= scale * s_i).float().mean().item(),
                                         width90=(2 * scale * s_i).mean().item(), crps=crps_gauss(m[i], sc[i], tgt[i]).mean().item(),
                                         rank_corr=torch.corrcoef(torch.stack([_rank(e_i), _rank(s_i)]))[0, 1].item()))
                    a += len(tgt)
                print(f"[uq_cmp] calibration {cov} {st} {name} scale {scale:.2f}", flush=True)
    return pd.DataFrame(rows)


@torch.no_grad()
def survey_design(P, split_test, base_cov=0.02, extra_cov=0.01, strategies=("random", "clustered", "transect", "swath"), seed=11):
    ev = evalkit.Evaluator(split_test)
    n_extra = core.n_from_coverage(extra_cov)
    rows = []
    for st in strategies:
        for ci, (sb, tgt, lat) in enumerate(ev.chunks(base_cov, st, 64)):
            a = ci * ev.bs
            tiles = split_test["tiles"][a:a + len(tgt)]
            theta = core.make_theta(len(tgt), tiles.device, False)
            B, G = len(tgt), core.G
            ms, ss = P["slm_ens"](sb)
            mk, sk = P["ok"](sb)
            g = models.grid_coords(G, tiles.device)[None].expand(B, -1, -1)
            dist, _ = models.knn(g, sb.pos, 1)
            gen = torch.Generator(device=tiles.device); gen.manual_seed(seed + ci)
            options = {"none": None,
                       "ensemble_spread": _infill_cells(ss.flatten(1), n_extra),
                       "kriging_std": _infill_cells(sk.flatten(1), n_extra),
                       "space_filling": _infill_cells(dist[..., 0], n_extra),
                       "random": core.sample_cells(B, n_extra, "random", tiles.device, gen)}
            for pol, cells in options.items():
                if cells is None:
                    sb2 = sb
                else:
                    pts = core.cells_to_points(cells, gen, jitter=True)
                    sb2 = core.SensorBatch(torch.cat([sb.pos, pts], 1), torch.cat([sb.val, core.point_values(tiles, theta, pts)], 1))
                for pred in ("slm_ens", "ok"):
                    m2 = P[pred](sb2)[0]
                    r = ((m2 - tgt) ** 2).flatten(1).mean(1).sqrt().cpu().numpy()
                    for i in range(B):
                        rows.append(dict(base_strategy=st, policy=pol, predictor=pred, tile=a + i, region=split_test["meta"][a + i]["region"], rmse=float(r[i])))
        print(f"[uq_cmp] survey design {st} done", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs/main"]); ap.add_argument("--name", default="slm_net")
    ap.add_argument("--out", default="results/uq_cmp"); ap.add_argument("--skip_survey", action="store_true")
    ap.add_argument("--uq_runs", nargs="*", default=[], help="folders with heteroscedastic slm_net_uq checkpoints (optional)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.environ.get("SLM_MEM_FRAC"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["SLM_MEM_FRAC"]))
    data = train.load_split("cuda", train_device="cpu")
    nets = load_nets(a.runs)[a.name]
    fns = [evalkit.net_fn(n) for _, n in nets]
    print(f"[uq_cmp] {len(fns)} ensemble members", flush=True)
    uq_nets = [n for _, n in load_nets(a.uq_runs).get("slm_net_uq", [])] if a.uq_runs else []
    P = predictors(fns, uq_nets)
    print(f"[uq_cmp] predictors {list(P)}", flush=True)
    cal = calibration(P, data["val"], data["test"])
    cal.to_csv(f"{a.out}/calibration_per_tile.csv", index=False)
    print(cal.groupby(["cov", "strategy", "predictor"])[["rmse", "cover90_raw", "cover90_cal", "width90", "crps", "rank_corr"]].mean().round(3).to_string(), flush=True)
    if not a.skip_survey:
        sd = survey_design(P, data["test"])
        sd.to_csv(f"{a.out}/survey_design_per_tile.csv", index=False)
        print(sd.groupby(["base_strategy", "policy", "predictor"]).rmse.mean().unstack(["predictor"]).round(1).to_string(), flush=True)
