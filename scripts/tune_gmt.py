import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from slmnet import train, evalkit, models, classical as C
if __name__ == '__main__':
    data = train.load_split('cuda'); ev = evalkit.Evaluator(data['val'])
    M = {'tps_gpu': lambda sb, R: models.tps_grid(sb.pos, sb.vn, R) * sb.sd[:, :, None, None] + sb.mu[:, :, None, None], 'ok': C.Classical('ok')}
    for T in (0.0, 0.1, 0.25, 0.35): M[f'gmtT{T}'] = C.Classical('gmt', T=T)
    print(f"{'cond':18s}" + "".join(f"{k:>10s}" for k in M)); tot = {k: 0 for k in M}
    for st, cov in (('random', 0.02), ('random', 0.05), ('clustered', 0.02), ('transect', 0.02), ('transect', 0.05), ('swath', 0.02)):
        row = {k: ev.run(f, cov, st, 64)['rmse'].mean() for k, f in M.items()}
        for k in M: tot[k] += row[k]
        print(f"{st:10s} {cov*100:3.0f}%   " + "".join(f"{v:10.1f}" for v in row.values()), flush=True)
    print('sum', {k: round(v, 1) for k, v in tot.items()})
