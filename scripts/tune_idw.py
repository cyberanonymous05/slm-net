import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from slmnet import train, evalkit, models
if __name__ == '__main__':
    data = train.load_split('cuda'); ev = evalkit.Evaluator(data['val'])
    best = None
    for k in (8, 16, 32):
        for p in (1.0, 2.0, 3.0, 4.0):
            f = lambda sb, R: models.idw_grid(sb.pos, sb.vn, R, k=k, power=p)[0] * sb.sd[:, :, None, None] + sb.mu[:, :, None, None]
            sc = np.mean([ev.run(f, c, s, 64)['rmse'].mean() for c in (0.02, 0.05, 0.10) for s in ('random', 'clustered', 'transect')])
            print(f"k={k:2d} p={p}: mean val RMSE {sc:.1f} m", flush=True)
            if best is None or sc < best[0]: best = (sc, k, p)
    print("BEST", best)
