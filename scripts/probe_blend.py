import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from slmnet import train, evalkit, models, classical as C
if __name__ == '__main__':
    data = train.load_split('cuda'); ev = evalkit.Evaluator(data['val'])
    net = models.build('slm_net').cuda(); net.load_state_dict(torch.load('runs/main/slm_net_s0.pt')['ema']); net.eval()
    slm = evalkit.net_fn(net); ok = C.Classical('ok')
    M = {'slm': slm, 'ok': ok, 'blend.5': lambda sb, R: 0.5 * slm(sb, R) + 0.5 * ok(sb, R), 'blend.7': lambda sb, R: 0.7 * slm(sb, R) + 0.3 * ok(sb, R)}
    print(f"{'cond':18s}" + "".join(f"{k:>10s}" for k in M)); tot = {k: 0 for k in M}; n = 0
    for st, cov in (('random', 0.02), ('random', 0.05), ('uniform', 0.05), ('clustered', 0.02), ('clustered', 0.05), ('transect', 0.02), ('transect', 0.05), ('swath', 0.02), ('swath', 0.05)):
        row = {k: ev.run(f, cov, st, 64)['rmse'].mean() for k, f in M.items()}
        for k in M: tot[k] += row[k]
        n += 1
        print(f"{st:10s} {cov*100:3.0f}%   " + "".join(f"{v:10.1f}" for v in row.values()), flush=True)
    print("mean change vs slm (%):", {k: round((tot[k] / tot['slm'] - 1) * 100, 1) for k in M})
