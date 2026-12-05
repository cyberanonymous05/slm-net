"""Probe A of results/probe_protocol.md: compare training recipes on VALIDATION tiles only (20 conditions, RMSE in metres).
R0 = runs/main/slm_net_s0.pt (current recipe), R1 = runs/probe_recipe/r1 (24k steps, pools 1+2), R2 = runs/probe_recipe/r2 (width 64).
For context only (not part of the rule) the best classical method on the same validation sensor sets is printed if available."""
import sys, os, glob, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd, torch
from slmnet import train, evalkit, models

CONDS = [(c, s) for s in ("random", "uniform", "clustered", "transect", "swath") for c in (0.01, 0.02, 0.05, 0.10)]


def load(p):
    ck = torch.load(p, map_location="cuda"); net = models.build(ck["name"]).cuda(); net.load_state_dict(ck["ema"]); net.eval()
    return evalkit.net_fn(net)


if __name__ == "__main__":
    if os.environ.get("SLM_MEM_FRAC"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["SLM_MEM_FRAC"]))
    d = train.load_split("cuda", train_device="cpu"); ev = evalkit.Evaluator(d["val"])
    arms = {"R0": "runs/main/slm_net_s0.pt", "R1": "runs/probe_recipe/r1/slm_net_s0.pt", "R2": "runs/probe_recipe/r2/slm_w64_s0.pt"}
    arms = {k: v for k, v in arms.items() if os.path.exists(v)}
    res = {k: np.array([ev.run(load(p), c, s, 64)["rmse"].mean() for c, s in CONDS]) for k, p in arms.items()}
    cl = None
    vf = [f for f in glob.glob("results/eval_*/val.csv")]
    if vf:
        v = pd.concat([pd.read_csv(f) for f in vf]); v = v[v.R == 64]
        g = v.groupby(["method", "cov", "strategy"]).rmse.mean()
        cl = np.array([g.xs((c, s), level=["cov", "strategy"]).min() if (c, s) in set(zip(v["cov"], v.strategy)) else np.nan for c, s in CONDS])
    print(f"{'condition':16s}" + "".join(f"{k:>9s}" for k in res) + ("  best-classical" if cl is not None else ""))
    for i, (c, s) in enumerate(CONDS):
        print(f"{s:10s} {c*100:4.1f}% " + "".join(f"{res[k][i]:9.1f}" for k in res) + (f"  {cl[i]:9.1f}" if cl is not None else ""))
    out = {}
    for k in res:
        ch = (res[k] / res["R0"] - 1) * 100
        out[k] = dict(mean_rmse=float(res[k].mean()), mean_change_vs_R0_pct=float(ch.mean()), better_in=int((ch < 0).sum()))
        print(f"{k}: mean RMSE {res[k].mean():.2f} m, mean change vs R0 {ch.mean():+.2f} %, better in {(ch < 0).sum()}/20")
    best = min((k for k in res if k != "R0"), key=lambda k: out[k]["mean_change_vs_R0_pct"], default=None)
    adopt = best is not None and out[best]["mean_change_vs_R0_pct"] <= -1.0
    print(f"DECISION (rule: best of R1/R2 >= 1.0 % lower than R0): adopt {best if adopt else 'R0 (no change)'}")
    json.dump(dict(arms=out, adopt=best if adopt else None), open("results/probe_recipe.json", "w"), indent=1)
