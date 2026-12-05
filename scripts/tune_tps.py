import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch, numpy as np
from slmnet import train, evalkit, models
if __name__ == '__main__':
    data = train.load_split('cuda'); ev = evalkit.Evaluator(data['val'])
    for sm in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
        row = []
        for cov in (0.01, 0.02, 0.05, 0.10):
            f = lambda sb, R: models.tps_grid(sb.pos, sb.vn, R, smooth=sm) * sb.sd[:, :, None, None] + sb.mu[:, :, None, None]
            r = ev.run(f, cov, 'random', 64); row.append(r['rmse'].mean())
        for st in ('clustered', 'transect'):
            r = ev.run(f, 0.05, st, 64); row.append(r['rmse'].mean())
        print(f"smooth {sm:7.0e}  RMSE@1/2/5/10% random + 5% clustered/transect:", np.round(row, 1))
