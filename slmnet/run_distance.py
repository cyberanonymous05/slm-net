"""Error as a function of distance to the nearest sounding: interpolation (near the data) vs. extrapolation into gaps.

Grid-cell distances are physical (km: 1.853 km per arc-minute north-south, times cos(lat) east-west). Idealised geometries and
the real-footprint geometry (footprints of held-out test / confirmation tiles) on the curated test tiles; the same sounding sets
as the main benchmark. Per tile and distance bin: sum of squared errors and number of cells.

    python -m slmnet.run_distance --runs runs/main_v3 --out results/distance
"""
from __future__ import annotations
import argparse, os, time
import numpy as np, pandas as pd, torch
from . import train, evalkit, models, core, data_footprints, classical as C
from .run_eval import load_nets

DY_KM = 111.195 / 60.0
EDGES_KM = np.array([0.0, 2.0, 5.0, 10.0, 20.0, 40.0, 1e9])
CONDS = ((0.02, "random"), (0.02, "clustered"), (0.05, "transect"), (0.01, "footprint"), (0.02, "footprint"), (0.05, "footprint"))


def nearest_km(pos, lat, G=64):
    """pos (B,N,2) in [0,1]^2, lat (B,) degrees -> (B,G,G) km to the nearest sounding."""
    B = pos.shape[0]
    g = models.grid_coords(G, pos.device)                                    # (G*G, 2): x, y in [0,1]
    sx = (DY_KM * G * torch.cos(torch.deg2rad(lat.float())))[:, None, None]  # km per unit x
    sy = DY_KM * G
    q = torch.stack([g[:, 0][None].expand(B, -1) * sx[:, :, 0], g[:, 1][None].expand(B, -1) * sy], -1)
    p = torch.stack([pos[..., 0] * sx[:, :, 0], pos[..., 1] * sy], -1)
    return torch.cdist(q, p).min(-1).values.view(B, G, G)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs/main"]); ap.add_argument("--out", default="results/distance")
    ap.add_argument("--nets", default="slm_net,slm_net_fp,slm_net_fpt,unet,fno_only"); ap.add_argument("--classical", default="ok,ok_aniso,gmt,tps_gpu,idw")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.environ.get("SLM_MEM_FRAC"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["SLM_MEM_FRAC"]))
    data = train.load_split("cuda", train_device="cpu"); split = data["test"]; ev = evalkit.Evaluator(split)
    bank, _ = data_footprints.heldout_bank(("test", "confirm"))
    core.set_footprints(torch.tensor(bank, device="cuda"))
    nets = load_nets(a.runs)
    meths = []
    for c in [x for x in a.classical.split(",") if x]:
        if c == "tps_gpu":
            meths.append(("tps_gpu", 0, lambda sb, R: models.tps_grid(sb.pos, sb.vn, R) * sb.sd[:, :, None, None] + sb.mu[:, :, None, None]))
        elif c == "idw":
            meths.append(("idw", 0, C.Classical("idw", k=32, p=4.0)))
        else:
            meths.append((c, 0, C.Classical(c)))
    for n in [x for x in a.nets.split(",") if x]:
        for seed, net in nets.get(n, []):
            meths.append((n, seed, evalkit.net_fn(net)))
    rows = []
    for cov, st in CONDS:
        t0 = time.time()
        chunks = ev.chunks(cov, st, 64)
        dists = [nearest_km(sb.pos, lat) for sb, tgt, lat in chunks]
        for label, seed, fn in meths:
            a0 = 0
            for (sb, tgt, lat), dk in zip(chunks, dists):
                with torch.no_grad():
                    e2 = ((fn(sb, 64).float() - tgt)[:, 0] ** 2)
                b = torch.bucketize(dk, torch.tensor(EDGES_KM[1:-1], device=dk.device, dtype=dk.dtype))
                for i in range(len(tgt)):
                    sse = torch.zeros(len(EDGES_KM) - 1, device=dk.device).scatter_add_(0, b[i].flatten(), e2[i].flatten())
                    cnt = torch.bincount(b[i].flatten(), minlength=len(EDGES_KM) - 1)
                    t = a0 + i
                    for j in range(len(EDGES_KM) - 1):
                        if cnt[j] > 0:
                            rows.append(dict(method=label, seed=seed, cov=cov, strategy=st, tile=t, region=split["meta"][t]["region"],
                                             bin=j, lo_km=EDGES_KM[j], hi_km=EDGES_KM[j + 1], sse=float(sse[j]), n=int(cnt[j])))
                a0 += len(tgt)
        print(f"[distance] {cov} {st} done ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(f"{a.out}/distance_per_tile.csv", index=False)
    print("[distance] wrote", f"{a.out}/distance_per_tile.csv", flush=True)


if __name__ == "__main__":
    main()
