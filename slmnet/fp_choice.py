"""Which footprint-aware model is recommended for real survey layouts (results/taper_protocol.md): the one with the lower mean
RMSE of the real-footprint geometry on VALIDATION tiles (validation footprints; region means, averaged over the five
coverages; single models, averaged over seeds). Recorded in results/fp_choice.json before the test tables are read.

    python -m slmnet.fp_choice
"""
from __future__ import annotations
import json, time
import pandas as pd
from .analysis import region_level

CANDS = ("slm_net_fp", "slm_net_fpt")


def choose(val_fp: pd.DataFrame):
    d = val_fp[val_fp.method.isin(CANDS + ("slm_net",))]
    r = region_level(d, "rmse", ["cov", "strategy"])
    per = r.groupby(["method", "cov"]).rmse.mean().unstack(0)
    score = per.mean()
    avail = [c for c in CANDS if c in score.index]
    pick = min(avail, key=lambda c: score[c]) if avail else None
    return pick, per, score


if __name__ == "__main__":
    v = pd.read_csv("results/eval_nets_val/val_fp.csv")
    pick, per, score = choose(v)
    print(per.round(1).to_string()); print("mean over coverages:", score.round(1).to_dict())
    print("recommended footprint-aware model (validation):", pick)
    json.dump(dict(recommended=pick, mean_val_fp_rmse={k: float(x) for k, x in score.items()},
                   per_cov={m: {str(c): float(x) for c, x in per[m].items()} for m in per.columns},
                   recorded_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())), open("results/fp_choice.json", "w"), indent=1)
