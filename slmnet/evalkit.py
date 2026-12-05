"""Paired evaluation: identical sensor sets for every method; per-tile metrics in metres."""
from __future__ import annotations
import zlib
import numpy as np
import torch
from . import core


class Evaluator:
    def __init__(self, split: dict, bs: int = 16, seed: int = 2026):
        self.d, self.bs, self.seed, self._cache = split, bs, seed, {}

    def chunks(self, cov, strategy, R, snr=None, seed=None):
        key = (round(cov, 5), strategy, R, snr, seed)
        if key in self._cache:
            return self._cache[key]
        dev = self.d["tiles"].device
        out = []
        for ci, a in enumerate(range(0, len(self.d["tiles"]), self.bs)):
            g = torch.Generator(device=dev)
            g.manual_seed(self.seed * 7919 + (seed or 0) * 104729 + ci * 13 + int(cov * 1e4) + zlib.crc32(strategy.encode()) % 997)
            sb, tgt = core.make_batch(self.d["tiles"][a:a + self.bs], core.n_from_coverage(cov), strategy, R, False, g, snr_db=snr)
            out.append((sb, tgt, self.d["lat"][a:a + self.bs]))
        if len(self._cache) > 40:
            self._cache.clear()
        self._cache[key] = out
        return out

    @torch.no_grad()
    def run(self, fn, cov, strategy="random", R=64, snr=None, seed=None, keep_pred=False):
        res, preds = {}, []
        for sb, tgt, lat in self.chunks(cov, strategy, R, snr, seed):
            p = fn(sb, R).float()
            m = core.all_metrics(p, tgt, lat)
            for k, v in m.items():
                res.setdefault(k, []).append(v.cpu())
            if keep_pred:
                preds.append(p)
        out = {k: torch.cat(v).numpy() for k, v in res.items()}
        if keep_pred:
            out["_pred"] = torch.cat(preds)
        return out


def net_fn(net):
    """Wrap a trained network -> metres."""
    net.eval()

    def f(sb, R):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = net(sb, R)
        return o.float() * sb.sd[:, :, None, None] + sb.mu[:, :, None, None]
    return f


def _apply_pts(pos, k):
    """k in 0..7 -> dihedral transform of sensor coordinates (transpose, flip-x, flip-y bits)."""
    x, y = pos[..., 0], pos[..., 1]
    if k & 1:
        x, y = y, x
    if k & 2:
        x = 1 - x
    if k & 4:
        y = 1 - y
    return torch.stack([x, y], -1)


def _undo_img(img, k):
    if k & 4:
        img = img.flip(-2)
    if k & 2:
        img = img.flip(-1)
    if k & 1:
        img = img.transpose(-2, -1)
    return img


def tta_fn(fn):
    """Average a metres-predictor over the 8 dihedral symmetries of the domain."""
    from .core import SensorBatch

    def f(sb, R):
        outs = []
        for k in range(8):
            sbk = SensorBatch(_apply_pts(sb.pos, k), sb.val)
            outs.append(_undo_img(fn(sbk, R), k))
        return torch.stack(outs).mean(0)
    return f
