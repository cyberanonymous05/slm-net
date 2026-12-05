"""Test-time adaptation: per tile, fine-tune a copy of the trained network on a leave-out task built ONLY from that tile's own
soundings (hide a random 20 % of them, predict them from the rest), then grid with all soundings. The neural counterpart of
fitting a variogram to each survey. No ground truth is used."""
from __future__ import annotations
import copy
import torch, torch.nn.functional as F
from . import core


def _adapt(m, opt, pos, val, N, nh, g, sd_ref, steps):
    for _ in range(steps):
        perm = torch.randperm(N, device=pos.device, generator=g)
        held, keep = perm[:nh], perm[nh:]
        sbk = core.SensorBatch(pos[:, keep], val[:, keep])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(sbk, 64)
        grid = out.float() * sbk.sd[:, :, None, None] + sbk.mu[:, :, None, None]
        q = pos[:, held] * 2 - 1
        ph = F.grid_sample(grid, q[:, :, None, :], mode="bilinear", padding_mode="border", align_corners=False)[:, 0, :, 0]
        loss = (((ph - val[:, held]) / sd_ref) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()


def adapt_fn(net, steps=20, lr=1e-4, frac=0.2, part="all", seed=0):
    net.eval()

    def f(sb, R):
        outs = []
        for b in range(sb.pos.shape[0]):
            m = copy.deepcopy(net); m.eval()
            ps = [p for p in (m.dec.parameters() if part == "dec" else m.parameters())]
            for p in m.parameters():
                p.requires_grad_(False)
            for p in ps:
                p.requires_grad_(True)
            opt = torch.optim.Adam(ps, lr=lr)
            pos, val = sb.pos[b:b + 1], sb.val[b:b + 1]
            N = pos.shape[1]; nh = max(1, int(round(frac * N)))
            g = torch.Generator(device=pos.device); g.manual_seed(seed + b)
            sd_ref = sb.sd[b:b + 1]
            with torch.enable_grad():                 # callers (the evaluator) run under no_grad
                _adapt(m, opt, pos, val, N, nh, g, sd_ref, steps)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                sbf = core.SensorBatch(pos, val)
                o = m(sbf, R)
            outs.append(o.float() * sbf.sd[:, :, None, None] + sbf.mu[:, :, None, None])
        return torch.cat(outs)
    return f
