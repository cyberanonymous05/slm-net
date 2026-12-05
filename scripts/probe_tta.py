"""Probe B of results/probe_protocol.md: test-time adaptation. Configs are tuned on validation regions 1-4 (sorted names),
the adopt / reject decision is made on validation regions 5-8. Validation tiles only."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from slmnet import train, evalkit, models, tta_train

CONFIGS = [("all", 1e-4, 20), ("all", 3e-5, 20), ("dec", 3e-4, 20), ("dec", 1e-4, 20)]
TUNE_CONDS = [(c, s) for s in ("random", "uniform", "clustered", "transect", "swath") for c in (0.02, 0.05)]
DECIDE_CONDS = [(c, s) for s in ("random", "uniform", "clustered", "transect", "swath") for c in (0.01, 0.02, 0.05, 0.10)]


def subset(sp, regions):
    idx = [i for i, m in enumerate(sp["meta"]) if m["region"] in regions]
    ix = torch.tensor(idx, device=sp["tiles"].device)
    return dict(tiles=sp["tiles"][ix], meta=[sp["meta"][i] for i in idx], lat=sp["lat"][ix])


def score(fn, split, conds):
    ev = evalkit.Evaluator(split)
    return np.array([ev.run(fn, c, s, 64)["rmse"].mean() for c, s in conds])


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.12)
    d = train.load_split("cuda", train_device="cpu")
    regs = sorted({m["region"] for m in d["val"]["meta"]})
    tune, decide = subset(d["val"], set(regs[:4])), subset(d["val"], set(regs[4:]))
    print("tune regions", regs[:4], len(tune["meta"]), "tiles | decide regions", regs[4:], len(decide["meta"]), "tiles", flush=True)
    ck = torch.load("runs/main/slm_net_s0.pt"); net = models.build(ck["name"]).cuda(); net.load_state_dict(ck["ema"]); net.eval()
    base = evalkit.net_fn(net)
    b0 = score(base, tune, TUNE_CONDS); print(f"tune: no adaptation {b0.mean():.2f}", flush=True)
    best = None
    for part, lr, k in CONFIGS:
        r = score(tta_train.adapt_fn(net, k, lr, 0.2, part), tune, TUNE_CONDS)
        ch = (r / b0 - 1) * 100
        print(f"tune: {part} lr {lr:g} steps {k}: {r.mean():.2f}  mean change {ch.mean():+.2f}%  better in {(ch < 0).sum()}/{len(ch)}", flush=True)
        if best is None or ch.mean() < best[0]:
            best = (ch.mean(), part, lr, k)
    _, part, lr, k = best
    d0 = score(base, decide, DECIDE_CONDS); d1 = score(tta_train.adapt_fn(net, k, lr, 0.2, part), decide, DECIDE_CONDS)
    ch = (d1 / d0 - 1) * 100
    adopt = bool(ch.mean() <= -1.5 and (ch < 0).sum() >= 15)
    print(f"DECIDE ({part}, lr {lr:g}, {k} steps): mean change {ch.mean():+.2f}%  better in {(ch < 0).sum()}/20  -> adopt={adopt}", flush=True)
    json.dump(dict(config=[part, lr, k], decide_change_pct=ch.tolist(), mean=float(ch.mean()), adopt=adopt), open("results/probe_tta.json", "w"), indent=1)
