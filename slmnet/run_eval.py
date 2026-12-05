"""Evaluate classical + trained models on the held-out test regions. Writes tidy per-tile CSVs to results/.

    python -m slmnet.run_eval --runs runs/main --exps main,res,noise --out results/eval
"""
from __future__ import annotations
import argparse, glob, os, re, time, json
import numpy as np, pandas as pd, torch
from . import train, models, evalkit, classical as C


def detail_index(tiles):
    """Fraction of ground-truth variance at wavelengths < 8 px: a proxy for how much fine-scale (surveyed) structure a tile has."""
    t = tiles[:, 0].float(); t = t - t.mean((1, 2), keepdim=True)
    P = torch.fft.fft2(t).abs() ** 2
    f = torch.fft.fftfreq(t.shape[-1], device=t.device)
    k = torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
    return ((P * (k > 0.125)).sum((1, 2)) / P.sum((1, 2)).clamp_min(1e-9)).cpu().numpy()


# revision-3 models are reported under the names used throughout the paper (results/probe_protocol.md: recipe R2 adopted)
ALIAS = {"slm_w64": "slm_net", "fno_w64": "fno_only", "gnn_w64": "gnn_only", "slm_w64fp": "slm_net_fp", "unet_w96": "unet_wide"}


def alias(name):
    """Report name of a checkpoint's architecture (final models of revision 3; tapered-base footprint model, taper_protocol.md)."""
    if re.fullmatch(r"slm_w64_t[im]\d+", name):
        return "slm_net_fpt"
    return ALIAS.get(name, name)


def load_nets(run_dirs, device="cuda"):
    nets = {}
    for rd in run_dirs:
        for pt in sorted(glob.glob(f"{rd}/*.pt")):
            ck = torch.load(pt, map_location=device)
            net = models.build(ck["name"]).to(device)
            net.load_state_dict(ck["ema"]); net.eval()
            nets.setdefault(alias(ck["name"]), []).append((ck["seed"], net))
    return nets


def methods_for(nets, which, ens=True, tta=True, classical_set=("nearest", "linear", "idw", "tps", "ok", "uk", "tps_gpu")):
    """Return list of (label, seed, fn)."""
    out = []
    for c in classical_set:
        if c == "tps_gpu":
            out.append(("tps_gpu", 0, lambda sb, R: models.tps_grid(sb.pos, sb.vn, R) * sb.sd[:, :, None, None] + sb.mu[:, :, None, None]))
        elif c == "idw":
            out.append(("idw", 0, C.Classical("idw", k=32, p=4.0)))
        elif c.startswith("gmt_t"):           # GMT surface with another tension, e.g. gmt_t75 = -T0.75 (results/gmt_fp_protocol.md)
            out.append((c, 0, C.Classical("gmt", T=int(c[5:]) / 100)))
        else:
            out.append((c, 0, C.Classical(c)))
    for name, lst in nets.items():
        if which and name not in which:
            continue
        for seed, net in lst:
            out.append((name, seed, evalkit.net_fn(net)))
            if tta:
                out.append((name + "+tta", seed, evalkit.tta_fn(evalkit.net_fn(net))))
        if ens and len(lst) > 1:
            fns = [evalkit.net_fn(n) for _, n in lst]
            out.append((name + "_ens", -1, (lambda fns: (lambda sb, R: torch.stack([f(sb, R) for f in fns]).mean(0)))(fns)))
            if tta:
                out.append((name + "_ens+tta", -1, evalkit.tta_fn((lambda fns: (lambda sb, R: torch.stack([f(sb, R) for f in fns]).mean(0)))(fns))))
    return out


def conditions(exp):
    if exp in ("main_fp", "confirm_fp", "gmrt_fp", "val_fp"):    # real survey footprints of held-out tiles (sixth geometry)
        return [dict(cov=c, strategy="footprint", R=64) for c in (0.005, 0.01, 0.02, 0.05, 0.10)]
    if exp in ("main", "gmrt", "confirm", "val"):   # same conditions on the multibeam / random-ocean held-out regions / validation tiles
        return [dict(cov=c, strategy=s, R=64) for c in (0.005, 0.01, 0.02, 0.05, 0.10) for s in ("random", "uniform", "clustered", "transect", "swath")]
    if exp == "res":
        return [dict(cov=c, strategy=s, R=R) for (c, s) in ((0.02, "random"), (0.05, "random"), (0.05, "transect")) for R in (64, 128, 256)]
    if exp == "noise":
        return [dict(cov=c, strategy="random", R=64, snr=s) for c in (0.02, 0.05) for s in (None, 30.0, 20.0, 10.0)]
    raise ValueError(exp)


HEAVY = {"nearest", "linear", "tps", "uk"}     # CPU-bound: skipped at high resolution


def evaluate(split, meta_df, methods, exp, out_csv, device="cuda"):
    ev = evalkit.Evaluator(split)
    rows = []
    t0 = time.time()
    covs = [float(c) for c in os.environ.get("SLM_COVS", "").split(",") if c]
    for cond in conditions(exp):
        if covs and not any(np.isclose(cond["cov"], c) for c in covs):
            continue
        for label, seed, fn in methods:
            if cond["R"] > 64 and label in HEAVY:
                continue
            r = ev.run(fn, **cond)
            df = pd.DataFrame({k: v for k, v in r.items() if not k.startswith("_")})
            df = pd.concat([meta_df.reset_index(drop=True), df], axis=1)
            df["method"], df["seed"] = label, seed
            for k, v in cond.items():
                df[k] = v if v is not None else np.inf
            rows.append(df)
        print(f"[{exp}] {cond} done ({time.time()-t0:.0f}s)", flush=True)
        pd.concat(rows).to_csv(out_csv, index=False)
    return pd.concat(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs/main"]); ap.add_argument("--exps", default="main,res,noise")
    ap.add_argument("--out", default="results/eval"); ap.add_argument("--which", default="")
    ap.add_argument("--classical", default="nearest,linear,idw,tps,ok,uk,tps_gpu"); ap.add_argument("--no_classical", action="store_true"); ap.add_argument("--only_classical", action="store_true")
    ap.add_argument("--no_tta", action="store_true"); ap.add_argument("--no_ens", action="store_true")
    ap.add_argument("--covs", default="", help="only these coverages, e.g. 0.1 (to complete an interrupted run)")
    a = ap.parse_args()
    if a.covs:
        os.environ["SLM_COVS"] = a.covs
    os.makedirs(a.out, exist_ok=True)
    if os.environ.get("SLM_MEM_FRAC"):            # several jobs share one GPU
        torch.cuda.set_per_process_memory_fraction(float(os.environ["SLM_MEM_FRAC"]))
    data = train.load_split("cuda", train_device="cpu"); test = data["test"]
    meta = pd.DataFrame(test["meta"]); meta["tile"] = np.arange(len(meta)); meta["detail"] = detail_index(test["tiles"])
    exps = a.exps.split(",")
    if any(e.endswith("_fp") for e in exps):     # held-out footprint bank: validation footprints for decisions, test+confirmation otherwise
        from . import data_footprints, core as _core
        if any(e.endswith("_fp") and e != "val_fp" for e in exps) and "val_fp" in exps:
            raise SystemExit("run val_fp separately from the test-set footprint experiments (different footprint banks)")
        bank, bmeta = data_footprints.heldout_bank(("val",) if "val_fp" in exps else ("test", "confirm"))
        _core.set_footprints(torch.tensor(bank, device="cuda"))
        print(f"[eval] real-footprint geometry: {len(bank)} held-out footprints", flush=True)
    cf = None
    if any(e in ("confirm", "confirm_fp") for e in a.exps.split(",")):
        from . import data_confirm
        ct, cmeta = data_confirm.loadc()
        cf = dict(tiles=torch.tensor(ct, dtype=torch.float32)[:, None].to("cuda"), meta=cmeta, lat=torch.tensor([m["lat"] for m in cmeta], device="cuda"))
        cmeta_df = pd.DataFrame(cmeta); cmeta_df["tile"] = np.arange(len(cmeta_df)); cmeta_df["detail"] = detail_index(cf["tiles"])
    gm = None
    if any(e in ("gmrt", "gmrt_fp") for e in a.exps.split(",")):
        from . import data_gmrt
        gt, _, gmeta = data_gmrt.load()
        gm = dict(tiles=torch.tensor(gt, dtype=torch.float32)[:, None].to("cuda"), meta=gmeta, lat=torch.tensor([m["lat"] for m in gmeta], device="cuda"))
        gmeta_df = pd.DataFrame(gmeta); gmeta_df["tile"] = np.arange(len(gmeta_df)); gmeta_df["detail"] = detail_index(gm["tiles"])
    nets = {} if a.only_classical else load_nets(a.runs)
    which = [w for w in a.which.split(",") if w]
    ms = methods_for(nets, which, ens=not a.no_ens, tta=not a.no_tta, classical_set=() if a.no_classical else tuple(a.classical.split(",")))
    for exp in a.exps.split(","):
        if exp in ("gmrt", "gmrt_fp"):
            evaluate(gm, gmeta_df, ms, exp, f"{a.out}/{exp}.csv")
        elif exp in ("confirm", "confirm_fp"):
            evaluate(cf, cmeta_df, ms, exp, f"{a.out}/{exp}.csv")
        elif exp in ("val", "val_fp"):            # validation tiles: used only to SELECT methods / calibrate / decide, never to report accuracy
            vmeta = pd.DataFrame(data["val"]["meta"]); vmeta["tile"] = np.arange(len(vmeta)); vmeta["detail"] = detail_index(data["val"]["tiles"])
            evaluate(data["val"], vmeta, ms, exp, f"{a.out}/{exp}.csv")
        else:
            evaluate(test, meta, ms, exp, f"{a.out}/{exp}.csv")
