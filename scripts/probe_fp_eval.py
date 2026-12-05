"""Probe F of results/footprint_protocol.md: does training on real survey footprints help?  VALIDATION tiles only.

F0 = runs/main/slm_net_s0.pt (idealised geometries only), F1 = runs/probe_fp/slm_net_s0.pt (25 % real-footprint batches).
Primary: real-footprint geometry on the validation tiles (footprints of validation tiles; 5 coverages x 3 sounding draws).
Guard:   the 25 idealised validation conditions.        Reported only: real-survey cross-validation on the validation tiles.
Ordinary kriging on the same sounding sets is printed for context (not part of the rule)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from slmnet import train, evalkit, models, core, data_footprints, data_rscv, run_rscv, classical as C

COVS = (0.005, 0.01, 0.02, 0.05, 0.10)
IDEAL = [(c, s) for s in core.STRATEGIES for c in COVS]
DRAWS = (0, 1, 2)


def load(p):
    ck = torch.load(p, map_location="cuda"); net = models.build(ck["name"]).cuda(); net.load_state_dict(ck["ema"]); net.eval()
    return evalkit.net_fn(net)


def rscv_val(fn):
    mask, depth, meta = data_rscv.load()
    tk = [t for t in run_rscv.tasks(mask, depth, meta) if meta[t["t"]]["set"] == "val"]
    acc = run_rscv.run([("m", 0, fn)], tk)
    return np.mean([np.sqrt(se / n) for (t, _, _), (se, ae, n) in acc.items()])


if __name__ == "__main__":
    if os.environ.get("SLM_MEM_FRAC"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["SLM_MEM_FRAC"]))
    d = train.load_split("cuda", train_device="cpu"); ev = evalkit.Evaluator(d["val"])
    bank, _ = data_footprints.heldout_bank(("val",))
    core.set_footprints(torch.tensor(bank, device="cuda"))
    arms = {"F0": load("runs/main/slm_net_s0.pt"), "F1": load("runs/probe_fp/slm_net_s0.pt")}
    ok = C.Classical("ok")
    fp = {k: np.array([np.mean([ev.run(f, c, "footprint", 64, seed=s)["rmse"].mean() for s in DRAWS]) for c in COVS]) for k, f in {**arms, "ok": ok}.items()}
    ideal = {k: np.array([ev.run(f, c, s, 64)["rmse"].mean() for c, s in IDEAL]) for k, f in arms.items()}
    rs = {k: rscv_val(f) for k, f in arms.items()}
    print(f"{len(bank)} validation footprints")
    print("real-footprint geometry, validation tiles (mean RMSE, m):")
    for i, c in enumerate(COVS):
        print(f"  {c * 100:4.1f}%  F0 {fp['F0'][i]:7.1f}  F1 {fp['F1'][i]:7.1f}  ({(fp['F1'][i] / fp['F0'][i] - 1) * 100:+.1f} %)   OK {fp['ok'][i]:7.1f}")
    ch_fp = (fp["F1"] / fp["F0"] - 1) * 100
    ch_id = (ideal["F1"] / ideal["F0"] - 1) * 100
    print(f"primary: mean change {ch_fp.mean():+.2f} % (better in {(ch_fp < 0).sum()}/5); F0 vs OK {np.mean((fp['F0'] / fp['ok'] - 1) * 100):+.2f} %, "
          f"F1 vs OK {np.mean((fp['F1'] / fp['ok'] - 1) * 100):+.2f} %")
    print(f"guard: idealised geometries mean change {ch_id.mean():+.2f} % (better in {(ch_id < 0).sum()}/25)")
    print(f"reported only: RSCV validation tiles mean tile RMSE F0 {rs['F0']:.1f} m, F1 {rs['F1']:.1f} m ({(rs['F1'] / rs['F0'] - 1) * 100:+.1f} %)")
    adopt = bool(ch_fp.mean() <= -1.0 and ch_id.mean() <= 0.5)
    print(f"DECISION (primary <= -1.0 % and guard <= +0.5 %): {'ADOPT footprint training' if adopt else 'do not adopt'}")
    json.dump(dict(primary_change_pct=float(ch_fp.mean()), primary_per_cov=ch_fp.tolist(), guard_change_pct=float(ch_id.mean()),
                   guard_better=int((ch_id < 0).sum()), rscv_val=rs, fp_rmse={k: v.tolist() for k, v in fp.items()}, adopt=adopt),
              open("results/probe_fp.json", "w"), indent=1)
