"""Step 1 of results/taper_protocol.md: choose the tapered base (far predictor F, taper length L) WITHOUT training, on
VALIDATION tiles, from the base surfaces alone (in metres), on identical sounding sets for every candidate.

Groups: the 25 idealised validation conditions; the real-footprint geometry on validation tiles (validation footprints,
5 coverages x 3 sounding draws). Rule: among candidates whose idealised mean relative RMSE change vs the spline is <= +0.5 %,
the lowest real-footprint mean change; candidates within 0.1 percentage points of it -> the largest L."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from slmnet import train, evalkit, models, core, data_footprints

COVS = (0.005, 0.01, 0.02, 0.05, 0.10)
IDEAL = [(c, s) for s in core.STRATEGIES for c in COVS]
DRAWS = (0, 1, 2)
CANDS = [("taper_idw", L) for L in (1, 2, 4, 8)] + [("taper_mean", L) for L in (1, 2, 4, 8)]


def fn_of(base, L=2.0):
    def f(sb, R):
        s, _ = models.base_surface(sb, R, base, L)
        return s * sb.sd[:, :, None, None] + sb.mu[:, :, None, None]
    return f


if __name__ == "__main__":
    if os.environ.get("SLM_MEM_FRAC"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["SLM_MEM_FRAC"]))
    d = train.load_split("cuda", train_device="cpu"); ev = evalkit.Evaluator(d["val"])
    bank, _ = data_footprints.heldout_bank(("val",))
    core.set_footprints(torch.tensor(bank, device="cuda"))
    fns = {"tps": fn_of("tps"), "idw": fn_of("idw"), **{f"{b}_L{L}": fn_of(b, float(L)) for b, L in CANDS}}
    with torch.no_grad():
        ideal = {k: np.array([ev.run(f, c, s, 64)["rmse"].mean() for c, s in IDEAL]) for k, f in fns.items()}
        fp = {k: np.array([np.mean([ev.run(f, c, "footprint", 64, seed=s)["rmse"].mean() for s in DRAWS]) for c in COVS]) for k, f in fns.items()}
    res = {}
    print(f"{len(bank)} validation footprints; mean RMSE (m) of the base surfaces; change vs the spline (%)")
    print(f"{'candidate':16s} {'ideal %':>8s} {'fp %':>8s}   real-footprint RMSE per coverage (m)")
    for k in fns:
        ci = float(np.mean((ideal[k] / ideal["tps"] - 1) * 100)); cf = float(np.mean((fp[k] / fp["tps"] - 1) * 100))
        res[k] = dict(ideal_change_pct=ci, fp_change_pct=cf, fp_rmse=fp[k].tolist(), ideal_rmse_mean=float(ideal[k].mean()))
        print(f"{k:16s} {ci:+8.2f} {cf:+8.2f}   " + " ".join(f"{x:7.1f}" for x in fp[k]))
    ok = {f"{b}_L{L}": res[f"{b}_L{L}"] for b, L in CANDS if res[f"{b}_L{L}"]["ideal_change_pct"] <= 0.5}
    if not ok:
        choice = None
        print("DECISION: no candidate keeps the idealised change <= +0.5 % -> stop (report)")
    else:
        best = min(v["fp_change_pct"] for v in ok.values())
        near = [k for k, v in ok.items() if v["fp_change_pct"] <= best + 0.1]
        choice = max(near, key=lambda k: (int(k.split("_L")[1]), k))
        print(f"DECISION: {choice} (real-footprint change {res[choice]['fp_change_pct']:+.2f} %, idealised {res[choice]['ideal_change_pct']:+.2f} %)")
    json.dump(dict(results=res, qualifying=sorted(ok), choice=choice), open("results/probe_taper_base.json", "w"), indent=1)
