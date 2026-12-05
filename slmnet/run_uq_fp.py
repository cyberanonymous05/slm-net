"""Uncertainty and survey-line planning on REAL survey layouts (the real-footprint geometry: multibeam footprints of held-out
tiles). Pre-specified in results/uq_fp_protocol.md.

Two questions once an area has been partly surveyed:
  1. Is the uncertainty of the grid trustworthy away from the soundings?  (calibration, as in run_uq_cmp)
  2. Where should the next survey line go?  (line planning)

Predictors (mean and standard deviation in metres on the 64 x 64 lattice):
  fp_ens          deep ensemble of the footprint-aware model (SLM-Net-FP): ensemble mean and spread
  slm_ens         deep ensemble of the main model (for comparison)
  ok, ok_aniso    ordinary / anisotropic kriging with the kriging standard deviation
  fp_ok, fp_oka   hybrid: SLM-Net-FP ensemble mean with the (anisotropic) kriging standard deviation
Calibration: the conformal scale is fitted on VALIDATION tiles with VALIDATION footprints and applied on the curated test tiles
with the held-out test + confirmation footprints (the footprint banks of the accuracy tables).

Line planning (curated test tiles): the existing survey is a real footprint at 1 % or 2 % coverage. Twenty-four candidate
straight survey lines per tile (random direction, passing within 30 % of the tile width of the centre) each carry the same
number of new soundings (1 % of the lattice). A policy picks one candidate: the largest summed SLM-Net-FP ensemble spread, the
largest summed kriging standard deviation (each kriging variant), the largest summed distance to the existing soundings
(space-filling), or a random candidate; an oracle that re-grids the area with every candidate and keeps the line that gives
the lowest SLM-Net-FP error (it needs the truth) bounds what any policy could achieve among these candidates for that gridder.
The chosen line is added and the area is re-gridded by SLM-Net-FP and by both krigings. All policies choose among the same
candidates, and the soundings along a given line are identical whichever policy chose it.

    SLM_POOL=3 python -m slmnet.run_uq_fp --runs runs/main_v3 --out results/uq_fp
"""
from __future__ import annotations
import argparse, json, math, os
import pandas as pd, torch
from . import core, models, train, evalkit, data_footprints, classical as C
from .run_eval import load_nets
from .run_uq import ens_predict
from .run_uq_cmp import _Memo, calibration

COVS = (0.005, 0.01, 0.02, 0.05)          # coverages for calibration (real layouts matter most when sparse)
BASE_COVS = (0.01, 0.02)                   # existing survey before the new line
POLICIES = ("random", "space_filling", "kriging_std", "kriging_aniso_std", "ensemble_spread", "oracle_best")


def predictors(fns_fp, fns_main=()):
    ok, oka = C.Classical("ok"), C.Classical("ok_aniso")
    e = _Memo(lambda sb: ens_predict(fns_fp, sb, 64))
    k = _Memo(lambda sb: ok.mean_std(sb, 64)); ka = _Memo(lambda sb: oka.mean_std(sb, 64))
    P = {"fp_ens": e, "ok": k, "ok_aniso": ka, "fp_ok": lambda sb: (e(sb)[0], k(sb)[1]), "fp_oka": lambda sb: (e(sb)[0], ka(sb)[1])}
    if fns_main:
        P["slm_ens"] = _Memo(lambda sb: ens_predict(fns_main, sb, 64))
    return P


def candidate_lines(B, K, n_add, device, gen, max_off=0.3, half=0.8 / core.G):
    """K straight lines per tile (direction uniform, offset of the line from the tile centre uniform in +-max_off of the tile
    width) -> lattice cells (B, K, n_add): n_add soundings drawn along each line, as in the 'transect' geometry."""
    G = core.G
    ys, xs = torch.meshgrid(torch.arange(G, device=device), torch.arange(G, device=device), indexing="ij")
    px = ((xs.flatten() + 0.5) / G)[None, None]; py = ((ys.flatten() + 0.5) / G)[None, None]
    ang = torch.rand(B, K, 1, device=device, generator=gen) * math.pi
    off = (2 * torch.rand(B, K, 1, device=device, generator=gen) - 1) * max_off
    cx, cy = 0.5 - off * torch.sin(ang), 0.5 + off * torch.cos(ang)
    d = ((px - cx) * -torch.sin(ang) + (py - cy) * torch.cos(ang)).abs()
    w = torch.exp(-(d / half) ** 2 / 2) + 1e-5
    return core._gumbel_topk(w.reshape(B * K, -1), n_add, gen).reshape(B, K, n_add)


@torch.no_grad()
def line_planning(P, split, base_covs=BASE_COVS, add_cov=0.01, K=24, seed=17, on_test=None):
    ev = evalkit.Evaluator(split)
    n_add = core.n_from_coverage(add_cov)
    rows = []
    for bc in base_covs:
        if on_test:
            on_test()
        for ci, (sb, tgt, lat) in enumerate(ev.chunks(bc, "footprint", 64)):
            a = ci * ev.bs; B = len(tgt); dev = tgt.device
            tiles = split["tiles"][a:a + B]
            theta = core.make_theta(B, dev, False)
            gen = torch.Generator(device=dev); gen.manual_seed(seed * 1009 + ci * 31 + int(bc * 1e4))
            cand = candidate_lines(B, K, n_add, dev, gen)                                    # B,K,n
            gj = torch.Generator(device=dev); gj.manual_seed(seed * 7 + ci)
            jit_all = (torch.rand(B, K, n_add, 2, device=dev, generator=gj) - 0.5) * 0.98      # each candidate's own jitter
            ar = torch.arange(B, device=dev)

            def with_line(k):                                                                  # k (B,) candidate per tile
                cells, jit = cand[ar, k], jit_all[ar, k]
                iy, ix = cells // core.G, cells % core.G
                pts = (torch.stack([ix, iy], -1).float() + 0.5 + jit) / core.G
                return core.SensorBatch(torch.cat([sb.pos, pts], 1), torch.cat([sb.val, core.point_values(tiles, theta, pts)], 1))
            mf, sf = P["fp_ens"](sb)
            g = models.grid_coords(core.G, dev)[None].expand(B, -1, -1)
            maps = {"space_filling": models.knn(g, sb.pos, 1)[0][..., 0],                     # distance to the nearest sounding
                    "kriging_std": P["ok"](sb)[1].flatten(1), "kriging_aniso_std": P["ok_aniso"](sb)[1].flatten(1),
                    "ensemble_spread": sf.flatten(1)}
            choice = {"random": torch.zeros(B, dtype=torch.long, device=dev)}
            for pol, mp in maps.items():
                choice[pol] = torch.gather(mp[:, None, :].expand(-1, K, -1), 2, cand).sum(-1).argmax(1)
            fp_raw = P["fp_ens"].fn                                                            # not memoised: K throw-away batches
            err = torch.stack([((fp_raw(with_line(torch.full((B,), k, device=dev)))[0] - tgt) ** 2).flatten(1).mean(1)
                               for k in range(K)], 1)                                          # B,K
            choice["oracle_best"] = err.argmin(1)
            for pol in ("none",) + POLICIES:
                sb2 = sb if pol == "none" else with_line(choice[pol])
                for pred in ("fp_ens", "ok", "ok_aniso"):
                    m2 = P[pred](sb2)[0]
                    r = ((m2 - tgt) ** 2).flatten(1).mean(1).sqrt().cpu().numpy()
                    for i in range(B):
                        rows.append(dict(base_cov=bc, policy=pol, predictor=pred, tile=a + i, region=split["meta"][a + i]["region"],
                                         line=int(choice[pol][i]) if pol != "none" else -1, rmse=float(r[i])))
            print(f"[uq_fp] line planning base {bc} chunk {ci}", flush=True)
    return pd.DataFrame(rows)


def _head(split, n):
    """First n tiles of a split (smoke tests only)."""
    L = len(split["tiles"])
    return {k: (v[:n] if hasattr(v, "__len__") and not isinstance(v, (str, dict)) and len(v) == L else v) for k, v in split.items()}


def _fns(paths):
    out = []
    for p in paths:
        ck = torch.load(p, map_location="cuda"); net = models.build(ck["name"]).cuda()
        net.load_state_dict(ck["ema"]); out.append(evalkit.net_fn(net))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs/main_v3"]); ap.add_argument("--out", default="results/uq_fp")
    ap.add_argument("--fp_ckpts", nargs="*", default=None, help="checkpoints instead of --runs (smoke tests)")
    ap.add_argument("--main_ckpts", nargs="*", default=None)
    ap.add_argument("--max_tiles", type=int, default=0, help="smoke tests only")
    ap.add_argument("--covs", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.environ.get("SLM_MEM_FRAC"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["SLM_MEM_FRAC"]))
    data = train.load_split("cuda", train_device="cpu")
    val, test = data["val"], data["test"]
    if a.max_tiles:
        val, test = _head(val, a.max_tiles), _head(test, a.max_tiles)
    if a.fp_ckpts:
        fns_fp, fns_main, name = _fns(a.fp_ckpts), _fns(a.main_ckpts or []), "checkpoints"
    else:
        nets = load_nets(a.runs)
        name = "slm_net_fp"
        if nets.get("slm_net_fpt") and os.path.exists("results/fp_choice.json"):      # the validation-chosen footprint-aware model
            name = json.load(open("results/fp_choice.json"))["recommended"] or name
        fns_fp = [evalkit.net_fn(n) for _, n in nets[name]]
        fns_main = [evalkit.net_fn(n) for _, n in nets.get("slm_net", [])]
    print(f"[uq_fp] footprint-aware model {name}: {len(fns_fp)} members; main model {len(fns_main)} members", flush=True)
    vb, _ = data_footprints.heldout_bank(("val",)); tb, _ = data_footprints.heldout_bank(("test", "confirm"))
    vb, tb = torch.tensor(vb, device="cuda"), torch.tensor(tb, device="cuda")
    on_val, on_test = (lambda: core.set_footprints(vb)), (lambda: core.set_footprints(tb))
    print(f"[uq_fp] footprints: {len(vb)} validation, {len(tb)} test + confirmation", flush=True)
    P = predictors(fns_fp, fns_main)
    covs = tuple(float(c) for c in a.covs.split(",")) if a.covs else COVS
    cal = calibration(P, val, test, covs=covs, strategies=("footprint",), on_val=on_val, on_test=on_test)
    cal.to_csv(f"{a.out}/calibration_per_tile.csv", index=False)
    print(cal.groupby(["cov", "predictor"])[["rmse", "cover90_raw", "cover90_cal", "width90", "crps", "rank_corr"]].mean().round(3).to_string(), flush=True)
    lp = line_planning(P, test, on_test=on_test)
    lp.to_csv(f"{a.out}/line_planning_per_tile.csv", index=False)
    print(lp.groupby(["base_cov", "predictor", "policy"]).rmse.mean().unstack("policy").round(1).to_string(), flush=True)
