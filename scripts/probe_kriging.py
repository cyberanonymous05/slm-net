"""Quick check of kriging variance and anisotropic kriging on validation tiles (development check, not a reported result)."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from slmnet import train, evalkit, classical as C

if __name__ == "__main__":
    d = train.load_split("cpu"); ev = evalkit.Evaluator(d["val"])
    for st, cov in [("random", 0.05), ("clustered", 0.02), ("transect", 0.05), ("swath", 0.05)]:
        sb, tgt, lat = ev.chunks(cov, st, 64)[0]
        row = []
        for kind in ("ok", "ok_aniso"):
            t0 = time.time(); m, s = C.Classical(kind).mean_std(sb, 64); dt = time.time() - t0
            e = m - tgt; rm = e.pow(2).flatten(1).mean(1).sqrt().mean().item()
            row.append(f"{kind}: rmse {rm:7.1f}  raw90cov {(e.abs() <= 1.645 * s).float().mean().item():.2f} ({dt:.1f}s)")
        print(f"{st:9s} {cov:.2f} | " + " | ".join(row), flush=True)
    sb, tgt, lat = ev.chunks(0.05, "random", 64)[0]
    pos, vn = C._np(sb); par = [C._w_variogram_aniso((pos[i], vn[i])) for i in range(len(vn))]
    print("anisotropy kept in", sum(p[4] < 1 for p in par), "of", len(par), "tiles; ratios", np.round([p[4] for p in par], 2))
    k = C.Classical("ok_aniso"); k.mean_std(sb, 64, with_std=False)
    print("after leave-one-out selection: anisotropic model used in", int(k.last_use_aniso.sum()), "of", len(k.last_use_aniso), "tiles")
