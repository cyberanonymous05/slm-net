"""Uncertainty (deep-ensemble) + survey-design experiments.

(1) calibration of ensemble spread: raw vs conformally rescaled 90 % intervals, error-spread rank correlation,
    sparsification curves;  (2) adaptive survey design: add extra soundings where the ensemble is most uncertain
    versus random / space-filling infill.
"""
from __future__ import annotations
import argparse, os, json
import numpy as np, pandas as pd, torch
from . import core, models, train, evalkit
from .run_eval import load_nets


def ens_predict(fns, sb, R):
    P = torch.stack([f(sb, R) for f in fns])                     # S,B,1,R,R
    return P.mean(0), P.std(0, unbiased=True)


def _rank(x):
    return x.argsort(-1).argsort(-1).float()


@torch.no_grad()
def calibration(fns, split_val, split_test, covs=(0.02, 0.05), strategies=("random", "clustered", "transect"), z90=1.645):
    evv, evt = evalkit.Evaluator(split_val), evalkit.Evaluator(split_test)
    rows, spars = [], []
    for cov in covs:
        for st in strategies:
            # conformal scale on validation tiles: 90th percentile of |err|/sigma over pixels (pooled)
            ratios = []
            for sb, tgt, lat in evv.chunks(cov, st, 64):
                m, s = ens_predict(fns, sb, 64)
                ratios.append(((m - tgt).abs() / s.clamp_min(1e-3)).flatten())
            ratios = torch.cat(ratios)
            scale = torch.quantile(ratios[torch.randperm(len(ratios), device=ratios.device)[:5_000_000]], 0.9).item()
            cov_raw, cov_cal, width_cal, rho, rm = [], [], [], [], []
            for sb, tgt, lat in evt.chunks(cov, st, 64):
                m, s = ens_predict(fns, sb, 64)
                err = (m - tgt).abs()
                cov_raw.append((err <= z90 * s).float().flatten(1).mean(1)); cov_cal.append((err <= scale * s).float().flatten(1).mean(1))
                width_cal.append((2 * scale * s).flatten(1).mean(1))
                rho.append(torch.corrcoef(torch.stack([_rank(err.flatten(1)[i]) for i in range(len(err))] + [_rank(s.flatten(1)[i]) for i in range(len(err))]))[torch.arange(len(err)), torch.arange(len(err)) + len(err)])
                rm.append(((m - tgt) ** 2).flatten(1).mean(1).sqrt())
                if cov == 0.05 and st == "random":                      # sparsification curve (pooled over the chunk)
                    order = s.flatten(1).argsort(-1)                      # ascending uncertainty
                    e2 = (m - tgt).flatten(1).pow(2).gather(1, order)
                    o2 = (m - tgt).flatten(1).pow(2).sort(-1).values
                    n = e2.shape[1]
                    for q in np.linspace(0, 0.5, 11):
                        keep = int(n * (1 - q))
                        spars.append(dict(removed=q, uncertainty=e2[:, :keep].mean(1).sqrt().mean().item(), oracle=o2[:, :keep].mean(1).sqrt().mean().item()))
            cat = lambda v: torch.cat(v).mean().item()
            rows.append(dict(cov=cov, strategy=st, conformal_scale=scale, cover90_raw=cat(cov_raw), cover90_calibrated=cat(cov_cal),
                             mean_width90_m=cat(width_cal), rank_corr=cat(rho), ens_rmse=cat(rm)))
    return pd.DataFrame(rows), pd.DataFrame(spars).groupby("removed").mean().reset_index() if spars else pd.DataFrame()


def _infill_cells(score, n_extra, radius_cells=3, G=64):
    """Greedy max-score picks with non-maximum suppression. score (B,G*G) -> cells (B,n_extra)."""
    B = score.shape[0]
    score = score.clone()
    ys, xs = torch.meshgrid(torch.arange(G, device=score.device), torch.arange(G, device=score.device), indexing="ij")
    ys, xs = ys.flatten(), xs.flatten()
    picks = []
    for _ in range(n_extra):
        i = score.argmax(1)
        picks.append(i)
        d2 = (ys[None] - ys[i][:, None]) ** 2 + (xs[None] - xs[i][:, None]) ** 2
        score = score.masked_fill(d2 <= radius_cells ** 2, -1e9)
    return torch.stack(picks, 1)


@torch.no_grad()
def survey_design(fns, split_test, base_cov=0.02, extra_cov=0.01, strategies=("random", "clustered", "transect"), seed=11):
    ev = evalkit.Evaluator(split_test)
    n_extra = core.n_from_coverage(extra_cov)
    rows = []
    for st in strategies:
        res = {k: [] for k in ("none", "random", "space_filling", "uncertainty", "dense_random")}
        for ci, (sb, tgt, lat) in enumerate(ev.chunks(base_cov, st, 64)):
            a = ci * ev.bs
            tiles = split_test["tiles"][a:a + len(tgt)]
            theta = core.make_theta(len(tgt), tiles.device, False)
            m, s = ens_predict(fns, sb, 64)
            B = len(tgt); G = core.G
            # candidate scores on the 64x64 lattice
            g = models.grid_coords(G, tiles.device)[None].expand(B, -1, -1)
            dist, _ = models.knn(g, sb.pos, 1)
            gen = torch.Generator(device=tiles.device); gen.manual_seed(seed + ci)
            options = {
                "uncertainty": _infill_cells(s.flatten(1), n_extra),
                "space_filling": _infill_cells(dist[..., 0], n_extra),
                "random": core.sample_cells(B, n_extra, "random", tiles.device, gen),
            }
            res["none"].append(((m - tgt) ** 2).flatten(1).mean(1).sqrt())
            for k, cells in options.items():
                pts = core.cells_to_points(cells, gen, jitter=True)
                val = core.point_values(tiles, theta, pts)
                sb2 = core.SensorBatch(torch.cat([sb.pos, pts], 1), torch.cat([sb.val, val], 1))
                m2, _ = ens_predict(fns, sb2, 64)
                res[k].append(((m2 - tgt) ** 2).flatten(1).mean(1).sqrt())
            # reference: same total budget, all randomly placed from scratch
            sbd, tgd = core.make_batch(tiles, core.n_from_coverage(base_cov + extra_cov), st, 64, False, gen)
            md, _ = ens_predict(fns, sbd, 64)
            res["dense_random"].append(((md - tgd) ** 2).flatten(1).mean(1).sqrt())
        for k, v in res.items():
            r = torch.cat(v).cpu().numpy()
            rows.append(dict(base_strategy=st, base_cov=base_cov, extra_cov=extra_cov, policy=k, rmse=r.mean(), per_tile=r.tolist()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs/main"]); ap.add_argument("--name", default="slm_net")
    ap.add_argument("--out", default="results/uq")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = train.load_split("cuda")
    nets = load_nets(a.runs)[a.name]
    fns = [evalkit.net_fn(n) for _, n in nets]
    print(f"{len(fns)} ensemble members")
    cal, sp = calibration(fns, data["val"], data["test"])
    cal.to_csv(f"{a.out}/calibration.csv", index=False); sp.to_csv(f"{a.out}/sparsification.csv", index=False)
    print(cal.round(3).to_string())
    sd = survey_design(fns, data["test"])
    sd.drop(columns="per_tile").to_csv(f"{a.out}/survey_design.csv", index=False)
    json.dump({f"{r.base_strategy}/{r.policy}": r.per_tile for r in sd.itertuples()}, open(f"{a.out}/survey_design_per_tile.json", "w"))
    print(sd.drop(columns="per_tile").round(2).to_string())
