"""Inference-time / memory benchmark (one tile at a time, median of repeats). Run on an otherwise idle GPU."""
from __future__ import annotations
import sys, time, json, os
import numpy as np, torch
from . import core, models, train, classical as C, evalkit
from .run_eval import load_nets


def timeit(fn, rep=5):
    fn()
    ts = []
    for _ in range(rep):
        torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def main(runs=("runs/main",), out="results/runtime.json"):
    data = train.load_split("cuda"); tiles = data["test"]["tiles"][:1]
    nets = load_nets(list(runs)); res = []
    import copy
    slm = evalkit.net_fn(nets["slm_net"][0][1])
    ens = [evalkit.net_fn(n) for _, n in nets["slm_net"]]
    cpu_net = evalkit.net_fn(copy.deepcopy(nets["slm_net"][0][1]).cpu())
    to_cpu = lambda sb: core.SensorBatch(sb.pos.cpu(), sb.val.cpu())
    methods = {"slm_net (GPU)": slm, f"slm_net ensemble of {len(ens)} (GPU)": lambda sb, R: torch.stack([f(sb, R) for f in ens]).mean(0),
               f"slm_net (CPU, {torch.get_num_threads()} threads)": lambda sb, R: cpu_net(to_cpu(sb), R),
               "tps_global (GPU)": lambda sb, R: models.tps_grid(sb.pos, sb.vn, R),
               "idw (GPU)": C.Classical("idw"), "kriging OK (GPU+CPU fit)": C.Classical("ok"),
               "anisotropic kriging (GPU+CPU fit)": C.Classical("ok_aniso"), "GMT surface (CPU)": C.Classical("gmt"),
               "tps_local (CPU/scipy)": C.Classical("tps"), "linear (CPU/scipy)": C.Classical("linear")}
    for R in (64, 128, 256):
        for cov in (0.01, 0.02, 0.05, 0.10):
            g = torch.Generator(device="cuda"); g.manual_seed(0)
            sb, _ = core.make_batch(tiles, core.n_from_coverage(cov), "random", R, False, g)
            for name, fn in methods.items():
                if R > 64 and name.startswith(("tps_local", "linear")) and cov > 0.02:
                    continue
                if R > 128 and "CPU," in name:            # the CPU network at 256 x 256 is reported only up to 128
                    continue
                torch.cuda.reset_peak_memory_stats()
                try:
                    t = timeit(lambda: fn(sb, R), rep=3 if "CPU" in name else 5)
                except Exception as e:
                    t = float("nan")
                res.append(dict(method=name, R=R, cov=cov, n_sensors=sb.pos.shape[1], seconds=t, peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9))
                print(res[-1], flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
