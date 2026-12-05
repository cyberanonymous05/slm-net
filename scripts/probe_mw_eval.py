import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from slmnet import train, evalkit, models
if __name__ == '__main__':
    data = train.load_split('cuda'); ev = evalkit.Evaluator(data['val'])
    def load(p):
        ck = torch.load(p); net = models.build(ck['name']).cuda(); net.load_state_dict(ck['ema']); net.eval(); return evalkit.net_fn(net)
    M = {'base': load('runs/main/slm_net_s0.pt'), 'mw': load('runs/probe_mw/slm_net-mw_s0.pt')}
    print({k: round(json.load(open(f))['best_val_nrmse'], 4) for k, f in (('base', 'runs/main/slm_net_s0.json'), ('mw', 'runs/probe_mw/slm_net-mw_s0.json'))}, 'val NRMSE (selection metric)')
    tot = {k: [] for k in M}
    print(f"{'cond':18s}" + "".join(f"{k:>9s}" for k in M) + "   change")
    for st in ('random', 'uniform', 'clustered', 'transect', 'swath'):
        for cov in (0.01, 0.02, 0.05, 0.10):
            row = {k: ev.run(f, cov, st, 64)['rmse'].mean() for k, f in M.items()}
            for k in M: tot[k].append(row[k])
            print(f"{st:10s} {cov*100:4.1f}%   " + "".join(f"{v:9.1f}" for v in row.values()) + f"   {(row['mw']/row['base']-1)*100:+.1f}%", flush=True)
    r = np.array(tot['mw']) / np.array(tot['base']) - 1
    print(f"mean change in metres-RMSE (mw vs base): {r.mean()*100:+.2f}%   conditions better: {(r<0).sum()}/{len(r)}")
