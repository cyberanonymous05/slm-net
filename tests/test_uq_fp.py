import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd, torch
from slmnet import run_uq_fp, analysis


def test_candidate_lines_are_straight_and_distinct():
    g = torch.Generator().manual_seed(0)
    c = run_uq_fp.candidate_lines(3, 6, 41, "cpu", g)
    assert c.shape == (3, 6, 41)
    for b in range(3):
        for k in range(6):
            cells = c[b, k]
            assert len(set(cells.tolist())) == 41                      # no repeated cell
            xy = torch.stack([cells % 64, cells // 64], 1).float()
            s = torch.linalg.svdvals(xy - xy.mean(0))
            assert s[1] / s[0] < 0.15                                  # thin along one direction: a line


def test_memo_reuses_and_never_confuses_batches():
    calls = []
    m = run_uq_fp._Memo(lambda sb: calls.append(1) or sb.pos.sum(), size=2)
    from slmnet.core import SensorBatch
    a = SensorBatch(torch.zeros(1, 5, 2), torch.zeros(1, 5)); b = SensorBatch(torch.ones(1, 5, 2), torch.zeros(1, 5))
    assert m(a) == 0 and m(a) == 0 and len(calls) == 1
    assert m(b) == 10 and len(calls) == 2
    c = SensorBatch(torch.full((1, 5, 2), 2.0), torch.zeros(1, 5))
    assert m(c) == 20 and m(a) == 0 and len(calls) == 4               # a was evicted (size 2) and recomputed correctly


def test_holm_counts_in_paired_vs():
    rows = []
    rs = np.random.RandomState(0)
    for reg in range(12):
        for cov in (0.01, 0.02):
            base = 100 + rs.rand()
            for meth, f in (("ref", 1.0), ("m", 0.9 if cov == 0.01 else 1.0 + 0.001 * rs.randn())):
                rows.append(dict(method=meth, region=f"r{reg}", cls="x", tile=reg, detail=0, cov=cov, strategy="random",
                                 R=64, snr=np.nan, rmse=base * f))
    P = analysis.paired_vs(pd.DataFrame(rows), ref="ref", by=["cov", "strategy"])
    P = P.set_index("cov")
    assert P.loc[0.01, "p_holm"] < 0.05 and P.loc[0.02, "p_holm"] > 0.05
    assert P.loc[0.01, "p_holm"] >= P.loc[0.01, "wilcoxon_p"]
