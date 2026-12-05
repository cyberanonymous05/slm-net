"""Step 2 of results/taper_protocol.md (probe G): tapered base vs the spline base, both trained with the same 636 real
footprints (25 % of batches) and the 8k-step recipe. VALIDATION tiles only.

F0 = runs/main/slm_net_s0.pt (spline base, idealised geometries), F1 = runs/probe_fp/slm_net_s0.pt (spline base + footprints),
G = runs/probe_taper/<chosen>_s0.pt (tapered base + footprints; the base chosen in step 1, results/probe_taper_base.json).
Primary: real-footprint geometry on validation tiles (validation footprints, 5 coverages x 3 draws), mean change of G vs F1.
Guard: the 25 idealised validation conditions, mean change of G vs F1. Rule: adopt if primary <= -1.0 % and guard <= +0.5 %.
Reported only: G vs F0, ordinary kriging, RSCV on validation tiles."""
import sys, os, json, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from slmnet import train, evalkit, core, data_footprints, classical as C
from probe_fp_eval import load, rscv_val, COVS, IDEAL, DRAWS

if __name__ == "__main__":
    if os.environ.get("SLM_MEM_FRAC"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["SLM_MEM_FRAC"]))
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/probe_taper"); ap.add_argument("--out", default="results/probe_taper.json")
    a = ap.parse_args()
    choice = json.load(open("results/probe_taper_base.json"))["choice"]
    gck = sorted(glob.glob(f"{a.dir}/slm_t*_s0.pt"))
    assert len(gck) == 1, gck
    choice = f"{choice} (step 1)" if a.dir == "runs/probe_taper" else f"{os.path.basename(gck[0])} (amendment 1)"
    d = train.load_split("cuda", train_device="cpu"); ev = evalkit.Evaluator(d["val"])
    bank, _ = data_footprints.heldout_bank(("val",))
    core.set_footprints(torch.tensor(bank, device="cuda"))
    arms = {"F0": load("runs/main/slm_net_s0.pt"), "F1": load("runs/probe_fp/slm_net_s0.pt"), "G": load(gck[0])}
    ok = C.Classical("ok")
    fp = {k: np.array([np.mean([ev.run(f, c, "footprint", 64, seed=s)["rmse"].mean() for s in DRAWS]) for c in COVS])
          for k, f in {**arms, "ok": ok}.items()}
    ideal = {k: np.array([ev.run(f, c, s, 64)["rmse"].mean() for c, s in IDEAL]) for k, f in arms.items()}
    rs = {k: rscv_val(f) for k, f in arms.items()}
    print(f"base chosen in step 1: {choice}; G checkpoint {gck[0]}; {len(bank)} validation footprints")
    print("real-footprint geometry, validation tiles (mean RMSE, m):")
    for i, c in enumerate(COVS):
        print(f"  {c * 100:4.1f}%  F0 {fp['F0'][i]:7.1f}  F1 {fp['F1'][i]:7.1f}  G {fp['G'][i]:7.1f}  "
              f"(G vs F1 {(fp['G'][i] / fp['F1'][i] - 1) * 100:+.1f} %)   OK {fp['ok'][i]:7.1f}")
    ch_fp = (fp["G"] / fp["F1"] - 1) * 100
    ch_id = (ideal["G"] / ideal["F1"] - 1) * 100
    print(f"primary: G vs F1 mean change {ch_fp.mean():+.2f} % (better in {(ch_fp < 0).sum()}/5)")
    print(f"guard: idealised geometries G vs F1 mean change {ch_id.mean():+.2f} % (better in {(ch_id < 0).sum()}/25)")
    print(f"reported only: G vs F0 real-footprint {np.mean((fp['G'] / fp['F0'] - 1) * 100):+.2f} %, idealised "
          f"{np.mean((ideal['G'] / ideal['F0'] - 1) * 100):+.2f} %; vs OK real-footprint {np.mean((fp['G'] / fp['ok'] - 1) * 100):+.2f} % "
          f"(F1 vs OK {np.mean((fp['F1'] / fp['ok'] - 1) * 100):+.2f} %)")
    print(f"reported only: RSCV validation tiles mean tile RMSE F0 {rs['F0']:.1f}, F1 {rs['F1']:.1f}, G {rs['G']:.1f} m")
    adopt = bool(ch_fp.mean() <= -1.0 and ch_id.mean() <= 0.5)
    print(f"DECISION (primary <= -1.0 % and guard <= +0.5 %): {'ADOPT the tapered base for the footprint-aware model' if adopt else 'do not adopt'}")
    json.dump(dict(choice=choice, primary_change_pct=float(ch_fp.mean()), primary_per_cov=ch_fp.tolist(), guard_change_pct=float(ch_id.mean()),
                   guard_better=int((ch_id < 0).sum()), rscv_val=rs, fp_rmse={k: v.tolist() for k, v in fp.items()},
                   ideal_mean={k: float(v.mean()) for k, v in ideal.items()}, adopt=adopt),
              open(a.out, "w"), indent=1)
