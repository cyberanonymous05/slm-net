"""Train one model. One *universal* model per method handles all coverages (0.5-12 %) and survey geometries.

    python -m slmnet.train --name slm_net --seed 0 --steps 6000 --out runs/main
Loss ablations are selected through a name suffix: slm_net@nograd, @nospec, @nophys.
"""
from __future__ import annotations
import argparse, json, math, os, time, copy
import numpy as np
import torch
import torch.nn.functional as F
from . import core, models, synth
from .data_real import load


# --------------------------------------------------------------------------- data
def load_split(device, tiles_path=None, use_extra=True, train_device=None):
    tiles, meta = load(tiles_path)
    from .data_real import CACHE_EXTRA
    ex = os.path.abspath(CACHE_EXTRA)
    if use_extra and os.path.exists(ex):
        et, em = load(ex)
        tiles = np.concatenate([tiles, et]); meta = meta + em
    if os.environ.get("SLM_EXTRA2") == "1":                 # data-scaling experiment: add the second pool of training windows
        from .data_real import CACHE_EXTRA2
        e2 = np.load(os.path.abspath(CACHE_EXTRA2), allow_pickle=False)
        tiles = np.concatenate([tiles, e2["tiles"]]); meta = meta + json.loads(str(e2["meta"]))
    t = torch.tensor(tiles, dtype=torch.float32)[:, None]
    out = {}
    for sp in ("train", "val", "test"):
        idx = [i for i, m in enumerate(meta) if m["split"] == sp]
        dv = (train_device or device) if sp == "train" else device       # evaluation jobs keep the training pool off the GPU
        out[sp] = dict(tiles=t[idx].to(dv), meta=[meta[i] for i in idx],
                       lat=torch.tensor([meta[i]["lat"] for i in idx], device=dv))
    return out


# --------------------------------------------------------------------------- loss
def composite_loss(pred, tgt, lam_grad=0.1, lam_spec=0.05, w=None):
    """MSE + gradient (slope) consistency + log-spectral consistency, all in sensor-normalised units.
    Optional per-sample weights `w` (mean 1) on the MSE term, e.g. sounding variance, to align training with an RMSE-in-metres metric."""
    mse = F.mse_loss(pred, tgt) if w is None else (((pred - tgt) ** 2).mean((1, 2, 3)) * w).mean()
    l = mse
    parts = {"mse": mse.detach()}
    if lam_grad > 0:
        gx = lambda a: a[..., :, 1:] - a[..., :, :-1]
        gy = lambda a: a[..., 1:, :] - a[..., :-1, :]
        lg = (gx(pred) - gx(tgt)).abs().mean() + (gy(pred) - gy(tgt)).abs().mean()
        l = l + lam_grad * lg * pred.shape[-1] / 64.0       # finite differences scale with 1/R
        parts["grad"] = lg.detach()
    if lam_spec > 0:
        with torch.autocast("cuda", enabled=False):
            fp = torch.fft.rfft2(pred.float(), norm="ortho").abs(); ft = torch.fft.rfft2(tgt.float(), norm="ortho").abs()
            ls = (torch.log1p(fp * 10) - torch.log1p(ft * 10)).abs().mean()
        l = l + lam_spec * ls
        parts["spec"] = ls.detach()
    return l, parts


def loss_flags(name: str):
    suf = name.split("@")[1] if "@" in name else ""
    return dict(lam_grad=0.0 if suf in ("nograd", "nophys") else 0.1, lam_spec=0.0 if suf in ("nospec", "nophys") else 0.05)


def uses_mw(name: str) -> bool:
    """Name suffix '@mw': weight each sample's MSE by its sounding variance (clamped), i.e. optimise RMSE in metres."""
    return "@" in name and "mw" in name.split("@")[1]


def metre_weights(sd):
    w = (sd.reshape(-1) ** 2)
    w = (w / w.mean()).clamp(0.1, 10.0)
    return w / w.mean()


# --------------------------------------------------------------------------- helpers
STRAT_P = dict(random=0.35, uniform=0.15, clustered=0.2, transect=0.15, swath=0.15)


def footprint_p() -> float:
    """SLM_FP=<p>: with probability p a training batch takes its sounding positions from REAL multibeam footprints of training
    tiles (slmnet.data_footprints); the five idealised geometries share the remaining 1 - p in their usual proportions."""
    return float(os.environ.get("SLM_FP", "0") or 0)


def strat_probs():
    p = footprint_p()
    if p <= 0:
        return STRAT_P
    out = {k: v * (1 - p) for k, v in STRAT_P.items()}
    out["footprint"] = p
    return out


def sample_cfg(rng: np.random.RandomState):
    cov = float(np.exp(rng.uniform(np.log(0.005), np.log(0.12))))
    P = strat_probs()
    s = rng.choice(list(P), p=list(P.values()))
    return cov, s


class EMA:
    def __init__(self, model, decay=0.999):
        self.m = copy.deepcopy(model).eval(); self.d = decay
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.m.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(self.d).add_(p.detach(), alpha=1 - self.d)
            else:
                e.copy_(p)


@torch.no_grad()
def validate(model, val, device, seed=123):
    model.eval()
    return validate_fn(lambda sb, R: model(sb, R), val, device, seed)


@torch.no_grad()
def validate_fn(fwd, val, device, seed=123):
    scores = []
    for cov in (0.01, 0.02, 0.05, 0.10):
        for s in ("random", "clustered", "transect"):
            g = torch.Generator(device=device); g.manual_seed(seed + int(cov * 1000))
            nrm = []
            for a in range(0, len(val["tiles"]), 32):
                sb, tgt = core.make_batch(val["tiles"][a:a + 32], core.n_from_coverage(cov), s, 64, False, g)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = fwd(sb, 64)
                pm = p.float() * sb.sd[:, :, None, None] + sb.mu[:, :, None, None]
                nrm.append(core.all_metrics(pm, tgt)["nrmse"])
            scores.append(torch.cat(nrm).mean().item())
    return float(np.mean(scores))


def train(name, seed, steps, out, lr=2e-3, bs=32, data_mode="real", init=None, val_every=500, device="cuda", quiet=False):
    torch.manual_seed(seed); np.random.seed(seed)
    if torch.cuda.is_available():     # several jobs share one GPU: cap the caching allocator
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("SLM_MEM_FRAC", "0.3")))
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    data = load_split(device)
    if os.environ.get("SLM_TILES_CPU") == "1":            # keep the (large) training pool in pinned CPU memory; same random batches
        data["train"]["tiles"] = data["train"]["tiles"].cpu().pin_memory(); torch.cuda.empty_cache()
    if footprint_p() > 0:
        from .data_footprints import load as load_fp
        fpm, _ = load_fp(os.environ.get("SLM_FP_BANK") or None)     # a fixed bank (probe A/B), else the complete one
        core.set_footprints(torch.tensor(fpm, device=device))
        if not quiet:
            print(f"[{name}] real-footprint batches p={footprint_p()} ({len(fpm)} training footprints)", flush=True)
    model = models.build(name).to(device)
    if init:
        model.load_state_dict(torch.load(init, map_location=device)["ema"])
    ema = EMA(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warm = min(200, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    lf = loss_flags(name); mw = uses_mw(name)
    rng = np.random.RandomState(seed)
    gen = torch.Generator(device=device); gen.manual_seed(seed)
    tr = data["train"]["tiles"]
    os.makedirs(out, exist_ok=True)
    tag = f"{name.replace('@', '-')}_s{seed}"
    best, hist, t0 = 1e9, [], time.time()
    ref = validate_fn(lambda sb, R: models.base_surface(sb, R, "tps")[0], data["val"], device)
    if not quiet:
        print(f"[{tag}] train tiles {len(tr)}  val tiles {len(data['val']['tiles'])}  TPS-base val_nrmse {ref:.4f}", flush=True)
    for step in range(1, steps + 1):
        model.train()
        cov, strat = sample_cfg(rng)
        if data_mode == "synth":
            tiles = synth.generate(bs, 256, device)[:, None]
        else:
            idx = torch.randint(0, len(tr), (bs,), device=device, generator=gen)
            tiles = tr[idx] if tr.is_cuda else tr[idx.cpu()].to(device, non_blocking=True)
        sb, tgt = core.make_batch(tiles, core.n_from_coverage(cov), strat, 64, True, gen, noise_aug=True)
        tn = (tgt - sb.mu[:, :, None, None]) / sb.sd[:, :, None, None]
        if getattr(model, "uq", False):          # heteroscedastic head: beta-NLL (Seitzer et al. 2022), beta = 0.5
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, lv = model(sb, 64, with_var=True)
            pred, lv = pred.float(), lv.float()
            w = torch.exp(lv).detach() ** 0.5
            loss = (w * 0.5 * (lv + (pred - tn) ** 2 * torch.exp(-lv))).mean()
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(sb, 64)
            loss, parts = composite_loss(pred.float(), tn, w=metre_weights(sb.sd) if mw else None, **lf)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); ema.update(model)
        if step % val_every == 0 or step == steps:
            v = validate(ema.m, data["val"], device)
            hist.append(dict(step=step, loss=float(loss), val_nrmse=v, t=time.time() - t0))
            if v < best:
                best = v
                torch.save(dict(ema=ema.m.state_dict(), name=name, seed=seed, step=step, val_nrmse=v), f"{out}/{tag}.pt")
            if not quiet:
                print(f"[{tag}] step {step} loss {float(loss):.4f} val_nrmse {v:.4f} best {best:.4f} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(dict(name=name, seed=seed, steps=steps, tps_val_nrmse=ref, lr=lr, bs=bs, best_val_nrmse=best, train_s=time.time() - t0,
                   params=models.n_params(model), data_mode=data_mode, footprint_p=footprint_p(),
                   extra2=os.environ.get("SLM_EXTRA2") == "1", hist=hist), open(f"{out}/{tag}.json", "w"))
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="slm_net"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--out", default="runs/main")
    ap.add_argument("--data", default="real"); ap.add_argument("--init", default=None)
    a = ap.parse_args()
    torch.set_num_threads(2)
    train(a.name, a.seed, a.steps, a.out, a.lr, a.bs, a.data, a.init)
