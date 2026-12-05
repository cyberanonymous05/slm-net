"""Queue of all training jobs for the paper. Runs `--workers` jobs concurrently on the GPU; skips finished jobs.

    python -m slmnet.run_all --steps 6000 --lr 1e-3 --workers 2 --stage main
"""
from __future__ import annotations
import argparse, os, subprocess, sys, time

MAIN = [("slm_net", range(4)), ("unet", range(3)), ("anp", range(3)), ("gnn_only", range(3)), ("fno_only", range(3))]
ABL = [("slm_no_skip", [0]), ("slm_idw", [0]), ("slm_net@nograd", [0]), ("slm_net@nospec", [0]), ("slm_net@nophys", [0]),
       ("slm_k4", [0]), ("slm_m8", [0]), ("slm_gnn1", [0])]


def jobs(stage, steps, lr, out=None, only=None, slm_name="slm_net"):
    J = []
    if stage in ("main", "all"):
        # interleave seeds so that partial progress yields complete comparisons early
        for seed in range(4):
            for name, seeds in [((slm_name if n == "slm_net" else n), sd) for n, sd in MAIN]:
                if seed in seeds:
                    J.append(dict(name=name, seed=seed, steps=steps, lr=lr, out=out or "runs/main", data="real"))
    if stage in ("abl", "all"):
        for name, seeds in ABL:
            for s in seeds:
                J.append(dict(name=name, seed=s, steps=steps, lr=lr, out="runs/abl", data="real"))
    if stage in ("s2r", "all"):
        J.append(dict(name="slm_net", seed=0, steps=steps, lr=lr, out="runs/s2r_synth", data="synth"))
    if stage == "v3":      # revision 3: recipe R2 adopted -> 24k steps, both training pools, adopted width for SLM-Net and its components
        # seeds: 4 for SLM-Net, 3 for the independent baselines, 2 for the component models and the footprint variant,
        # 1 for the capacity-matched U-Net (a control, not an ensemble member)
        V3 = [("slm_w64", range(4), {}), ("unet", range(3), {}), ("anp", range(3), {}), ("gnn_w64", range(2), {}),
              ("fno_w64", range(2), {}), ("unet_w96", range(1), {}), ("slm_w64fp", range(4), {"SLM_FP": "0.25"})]   # 4 seeds: footprint_protocol.md, amendment 2
        if os.environ.get("SLM_V3_TAPER"):       # taper_protocol.md, if probe G is adopted: e.g. SLM_V3_TAPER=slm_w64_ti2
            V3.append((os.environ["SLM_V3_TAPER"], range(2), {"SLM_FP": "0.25"}))
        for seed in range(4):
            for name, seeds, env in V3:
                if seed in seeds:
                    J.append(dict(name=name, seed=seed, steps=steps, lr=lr, out=out or "runs/main_v3", data="real", env=env))
    if stage == "uq":
        J += [dict(name="slm_net_uq", seed=s, steps=steps, lr=lr, out=out or "runs/uq", data="real") for s in range(2)]
    if only:
        J = [j for j in J if j["name"] in only]
    return J


# rough GPU hours per 24k-step job with 4 jobs sharing one RTX 3090 (for longest-job-first scheduling)
COST = {"unet_w96": 2.5, "slm_w64": 2.0, "slm_w64fp": 2.0, "fno_w64": 1.9, "gnn_w64": 1.3, "unet": 1.3, "anp": 0.8}


def done(j):
    return os.path.exists(f"{j['out']}/{j['name'].replace('@', '-')}_s{j['seed']}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--stage", default="main")
    ap.add_argument("--out", default=None, help="output folder for the main / uq stage (default runs/main, runs/uq)")
    ap.add_argument("--only", default="", help="comma-separated model names to keep")
    ap.add_argument("--slm_name", default="slm_net", help="architecture used for SLM-Net in the main stage (e.g. slm_w64)")
    ap.add_argument("--skip", default="", help="name:seed,... already running elsewhere (not started again)")
    ap.add_argument("--adopt", default="", help="pid,... of jobs already running: they occupy worker slots until they exit")
    ap.add_argument("--lpt", action="store_true", help="start the longest jobs first (shortest total time)")
    a = ap.parse_args()
    skip = {tuple(x.split(":")) for x in a.skip.split(",") if x}
    todo = [j for j in jobs(a.stage, a.steps, a.lr, a.out, [x for x in a.only.split(",") if x], a.slm_name)
            if not done(j) and (j["name"], str(j["seed"])) not in skip]
    if a.lpt:
        todo.sort(key=lambda j: -COST.get(j["name"], 2.0 if j["name"].startswith("slm_w64") else 1.0))
    print(f"{len(todo)} jobs: " + ", ".join(f"{j['name']}:{j['seed']}" for j in todo), flush=True)

    class _Adopted:                    # a running process started by an earlier queue
        def __init__(self, pid):
            self.pid = pid

        def poll(self):            # exited or a zombie (PID 1 here does not reap orphans, so a finished job can stay as 'Z')
            try:
                state = open(f"/proc/{self.pid}/stat").read().rsplit(")", 1)[1].split()[0]
            except OSError:
                return 0
            return 0 if state in ("Z", "X") else None
    running = [(_Adopted(int(p)), None) for p in a.adopt.split(",") if p]
    os.makedirs("runs/logs", exist_ok=True)
    while todo or running:
        running = [(p, j) for p, j in running if p.poll() is None]
        while todo and len(running) < a.workers:
            j = todo.pop(0)
            log = open(f"runs/logs/{j['out'].replace('/', '_')}_{j['name'].replace('@', '-')}_s{j['seed']}.log", "w")
            cmd = [sys.executable, "-m", "slmnet.train", "--name", j["name"], "--seed", str(j["seed"]), "--steps", str(j["steps"]),
                   "--lr", str(j["lr"]), "--out", j["out"], "--data", j["data"]]
            env = dict(os.environ, **j.get("env", {}))
            running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), j))
            print(time.strftime("%H:%M:%S"), "start", j["name"], j["seed"], flush=True)
        time.sleep(5)
    print("all done", flush=True)
