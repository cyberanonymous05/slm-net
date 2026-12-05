"""SLM-Net (graph encoder -> learned scatter-to-grid -> Fourier neural operator) and deep baselines.

All models are dense/batched (no sparse graph library) and share one interface::

    out = model(sb: core.SensorBatch, R: int) -> (B,1,R,R) normalised depth (sensor mean/std units)

Every deep model predicts a *residual over a thin-plate-spline surface* of the same soundings (`base_surface`), so that comparisons are about what the network adds.
"""
from __future__ import annotations
import math, re
import torch
import torch.nn as nn
import torch.nn.functional as F
from .core import SensorBatch


# --------------------------------------------------------------------------- helpers
def grid_coords(R: int, device) -> torch.Tensor:
    t = (torch.arange(R, device=device).float() + 0.5) / R
    yy, xx = torch.meshgrid(t, t, indexing="ij")
    return torch.stack([xx.flatten(), yy.flatten()], -1)                      # (R*R, 2) (x, y)


def _gather(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x (B,N,...) idx (B,M,k) -> (B,M,k,...)"""
    b = torch.arange(x.shape[0], device=x.device)[:, None, None]
    return x[b, idx]


def knn(q: torch.Tensor, p: torch.Tensor, k: int, exclude_self: bool = False):
    d = torch.cdist(q.float(), p.float())
    if exclude_self:
        d = d + torch.eye(d.shape[1], d.shape[2], device=d.device)[None] * 1e9
    k = min(k, p.shape[1] - (1 if exclude_self else 0))
    dist, idx = d.topk(k, dim=-1, largest=False)
    return dist, idx


def idw_grid(pos, vn, R, k=12, power=2.0, chunk=16384):
    """IDW prediction on an RxR grid. Returns (B,1,R,R) and nearest-sensor distance (B,1,R,R)."""
    B = pos.shape[0]
    g = grid_coords(R, pos.device)[None].expand(B, -1, -1)
    outs, dn = [], []
    for s in range(0, g.shape[1], chunk):
        dist, idx = knn(g[:, s:s + chunk], pos, k)
        w = 1.0 / (dist + 1e-4) ** power
        w = w / w.sum(-1, keepdim=True)
        outs.append((w * _gather(vn, idx)).sum(-1)); dn.append(dist[..., 0])
    return torch.cat(outs, 1).view(B, 1, R, R), torch.cat(dn, 1).view(B, 1, R, R)


def _phi(r):
    return torch.where(r < 1e-9, torch.zeros_like(r), r * r * torch.log(r.clamp_min(1e-9)))


def tps_grid(pos, vn, R, smooth=1e-3, chunk=16384):
    """Global thin-plate-spline interpolant (exact solve in float64) evaluated on an RxR grid. (B,1,R,R)."""
    B, N, _ = pos.shape
    p = pos.double(); v = vn.double()
    K = _phi(torch.cdist(p, p)) + smooth * torch.eye(N, device=p.device, dtype=torch.float64)
    P = torch.cat([torch.ones(B, N, 1, device=p.device, dtype=torch.float64), p], -1)
    A = torch.zeros(B, N + 3, N + 3, device=p.device, dtype=torch.float64)
    A[:, :N, :N] = K; A[:, :N, N:] = P; A[:, N:, :N] = P.transpose(1, 2)
    rhs = torch.zeros(B, N + 3, 1, device=p.device, dtype=torch.float64); rhs[:, :N, 0] = v
    sol, info = torch.linalg.solve_ex(A, rhs)
    bad = (info != 0) | ~torch.isfinite(sol).all(dim=(1, 2))
    if bad.any():          # degenerate (e.g. collinear) sounding sets: minimum-norm solution, i.e. no slope across the line
        sol[bad] = torch.linalg.pinv(A[bad]) @ rhs[bad]
    sol = sol[..., 0]
    w, a = sol[:, :N], sol[:, N:]
    g = grid_coords(R, pos.device).double()
    outs = []
    for s0 in range(0, g.shape[0], chunk):
        q = g[s0:s0 + chunk][None].expand(B, -1, -1)
        Kq = _phi(torch.cdist(q, p))
        outs.append(torch.einsum("bmn,bn->bm", Kq, w) + a[:, 0:1] + (q * a[:, None, 1:]).sum(-1))
    return torch.cat(outs, 1).float().view(B, 1, R, R)


def taper_weight(dn, N, L):
    """exp(-(d/L)^2), d = distance to the nearest sounding in units of the mean sounding spacing (side / sqrt(N))."""
    return torch.exp(-(dn * math.sqrt(N) / L) ** 2)


def base_surface(sb, R, base="tps", taper=2.0):
    """(surface, nearest-sensor distance) used as residual base / input channel.
    base: "tps" thin-plate spline | "idw" | "taper_idw" / "taper_mean": the spline near the soundings, reverting smoothly to IDW /
    to the sounding mean (0 in normalised units) far from them (results/taper_protocol.md)."""
    idw, dn = idw_grid(sb.pos, sb.vn, R)
    if base == "tps":
        return tps_grid(sb.pos, sb.vn, R), dn
    if base in ("taper_idw", "taper_mean"):
        w = taper_weight(dn, sb.pos.shape[1], taper)
        far = idw if base == "taper_idw" else torch.zeros_like(idw)
        return w * tps_grid(sb.pos, sb.vn, R) + (1 - w) * far, dn
    return idw, dn


# --------------------------------------------------------------------------- graph encoder
class GraphAttnLayer(nn.Module):
    def __init__(self, C, heads=4):
        super().__init__()
        self.h, self.d = heads, C // heads
        self.q, self.k, self.v, self.e = nn.Linear(C, C), nn.Linear(C, C), nn.Linear(C, C), nn.Linear(3, C)
        self.o = nn.Linear(C, C)
        self.ff = nn.Sequential(nn.Linear(C, 2 * C), nn.GELU(), nn.Linear(2 * C, C))
        self.n1, self.n2 = nn.LayerNorm(C), nn.LayerNorm(C)

    def forward(self, h, idx, rel):
        B, N, C = h.shape; k = idx.shape[-1]
        hn = _gather(h, idx)                                           # B,N,k,C
        e = self.e(rel)
        kk = (self.k(hn) + e).view(B, N, k, self.h, self.d)
        vv = (self.v(hn) + e).view(B, N, k, self.h, self.d)
        qq = self.q(h).view(B, N, 1, self.h, self.d)
        a = torch.softmax((qq * kk).sum(-1) / math.sqrt(self.d), dim=2)  # B,N,k,H
        msg = (a[..., None] * vv).sum(2).reshape(B, N, C)
        h = self.n1(h + self.o(msg))
        return self.n2(h + self.ff(h))


class GraphEncoder(nn.Module):
    def __init__(self, C=48, layers=3, k_nn=10, heads=4):
        super().__init__()
        self.k_nn, self.inp = k_nn, nn.Sequential(nn.Linear(4, C), nn.GELU(), nn.Linear(C, C))
        self.layers = nn.ModuleList([GraphAttnLayer(C, heads) for _ in range(layers)])

    def forward(self, sb: SensorBatch):
        pos, N = sb.pos, sb.pos.shape[1]
        dist, idx = knn(pos, pos, self.k_nn + 1)
        dist, idx = dist[..., 1:], idx[..., 1:]                        # drop self
        s = math.sqrt(N)
        rel = torch.cat([(_gather(pos, idx) - pos[:, :, None]) * s, dist[..., None] * s], -1)   # spacing units
        feat = torch.cat([pos, sb.vn[..., None], (dist.mean(-1, keepdim=True) * s).log1p()], -1)
        h = self.inp(feat)
        for l in self.layers:
            h = l(h, idx, rel)
        return h


# --------------------------------------------------------------------------- scatter-to-grid
class PointInterp(nn.Module):
    """Learned interpolation of node embeddings onto query points from the k_s nearest sensors."""
    def __init__(self, C, Cout, k_s=8):
        super().__init__()
        self.k_s = k_s
        self.msg = nn.Sequential(nn.Linear(C + 3, Cout), nn.GELU(), nn.Linear(Cout, Cout))
        self.att = nn.Sequential(nn.Linear(C + 3, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, q, pos, h, chunk=8192):
        B, M, _ = q.shape; s = math.sqrt(pos.shape[1])
        outs = []
        for a in range(0, M, chunk):
            qq = q[:, a:a + chunk]
            dist, idx = knn(qq, pos, self.k_s)
            rel = torch.cat([(_gather(pos, idx) - qq[:, :, None]) * s, dist[..., None] * s], -1)
            x = torch.cat([_gather(h, idx), rel.to(h.dtype)], -1)
            w = torch.softmax(self.att(x).squeeze(-1).float(), dim=-1).to(x.dtype)
            outs.append((w[..., None] * self.msg(x)).sum(2))
        return torch.cat(outs, 1)


# --------------------------------------------------------------------------- Fourier neural operator
class SpectralConv2d(nn.Module):
    def __init__(self, cin, cout, modes):
        super().__init__()
        self.m = modes
        sc = 1.0 / (cin * cout)
        self.w1 = nn.Parameter(sc * torch.randn(cin, cout, modes, modes, 2))
        self.w2 = nn.Parameter(sc * torch.randn(cin, cout, modes, modes, 2))

    def forward(self, x):
        B, C, H, W = x.shape
        with torch.autocast("cuda", enabled=False):
            xf = torch.fft.rfft2(x.float(), norm="ortho")
            m = min(self.m, H // 2, W // 2 + 1)
            out = torch.zeros(B, self.w1.shape[1], H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
            out[:, :, :m, :m] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :m, :m], torch.view_as_complex(self.w1[:, :, :m, :m]))
            out[:, :, -m:, :m] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -m:, :m], torch.view_as_complex(self.w2[:, :, :m, :m]))
            return torch.fft.irfft2(out, s=(H, W), norm="ortho")


class FNODecoder(nn.Module):
    def __init__(self, cin, width=48, modes=16, layers=4, pad_frac=0.125, cout=1):
        super().__init__()
        self.pad_frac = pad_frac
        self.lift = nn.Conv2d(cin, width, 1)
        self.spec = nn.ModuleList([SpectralConv2d(width, width, modes) for _ in range(layers)])
        self.byp = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.proj = nn.Sequential(nn.Conv2d(width, 2 * width, 1), nn.GELU(), nn.Conv2d(2 * width, cout, 1))

    def forward(self, x):
        R = x.shape[-1]; p = int(R * self.pad_frac)
        x = self.lift(x)
        if p:
            x = F.pad(x, (p, p, p, p), mode="reflect")
        for s, b in zip(self.spec, self.byp):
            x = F.gelu(s(x) + b(x))
        if p:
            x = x[..., p:-p, p:-p]
        return self.proj(x)


class PointwiseHead(nn.Module):
    """'GNN-only' decoder: pointwise MLP on the scattered features (no spectral operator)."""
    def __init__(self, cin, width=48, layers=4):
        super().__init__()
        mods, c = [], cin
        for _ in range(layers):
            mods += [nn.Conv2d(c, width, 1), nn.GELU()]; c = width
        self.net = nn.Sequential(*mods, nn.Conv2d(width, 1, 1))

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------------------------------- SLM-Net
class SLMNet(nn.Module):
    """variants: gnn_layers=0 -> 'FNO-only'; use_fno=False -> 'GNN-only'; idw_skip=False -> no residual base."""
    def __init__(self, C=48, gnn_layers=3, k_nn=10, k_s=8, width=48, modes=16, fno_layers=4,
                 use_fno=True, idw_skip=True, base="tps", uq=False, taper=2.0):
        super().__init__()
        self.idw_skip, self.base, self.uq, self.taper = idw_skip, base, uq, taper
        self.enc = GraphEncoder(C, gnn_layers, k_nn)
        self.interp = PointInterp(C, C, k_s)
        cin = C + 4                                                    # + idw, log nearest-dist, x, y
        self.dec = FNODecoder(cin, width, modes, fno_layers, cout=2 if uq else 1) if use_fno else PointwiseHead(cin, width, fno_layers)

    def forward(self, sb: SensorBatch, R: int, with_var: bool = False):
        """Normalised depth (B,1,R,R). uq=True models also predict a per-pixel log-variance (normalised units):
        returned as a second output when with_var=True (the mean alone otherwise, so every evaluator works unchanged)."""
        B, N = sb.pos.shape[:2]
        h = self.enc(sb)
        g = grid_coords(R, sb.pos.device)[None].expand(B, -1, -1)
        feats = self.interp(g, sb.pos, h)                              # B,R2,C
        idw, dn = base_surface(sb, R, self.base, self.taper)
        extra = torch.cat([idw.flatten(2).transpose(1, 2), (dn.flatten(2).transpose(1, 2) * math.sqrt(N)).log1p(), g], -1)
        x = torch.cat([feats, extra.to(feats.dtype)], -1).transpose(1, 2).reshape(B, -1, R, R)
        out = self.dec(x).float()
        mean = out[:, :1] + (idw if self.idw_skip else 0.0)
        if self.uq and with_var:
            return mean, out[:, 1:2].clamp(-12.0, 8.0)
        return mean


# --------------------------------------------------------------------------- baselines
def _fourier_embed(x, n=6):
    f = (2.0 ** torch.arange(n, device=x.device)) * math.pi
    a = x[..., None] * f
    return torch.cat([x, torch.sin(a).flatten(-2), torch.cos(a).flatten(-2)], -1)


class AttnBlock(nn.Module):
    def __init__(self, C, heads=4):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(C, 3 * C); self.o = nn.Linear(C, C)
        self.ff = nn.Sequential(nn.Linear(C, 2 * C), nn.GELU(), nn.Linear(2 * C, C))
        self.n1, self.n2 = nn.LayerNorm(C), nn.LayerNorm(C)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
        x = x + self.o(a)
        return x + self.ff(self.n2(x))


class ANP(nn.Module):
    """Attentive neural process-style baseline (deterministic path): sensor self-attention + query cross-attention."""
    def __init__(self, C=64, layers=2, idw_skip=True, base="tps"):
        super().__init__()
        self.idw_skip, self.base = idw_skip, base
        d_in = 2 + 24
        self.enc = nn.Sequential(nn.Linear(d_in + 1, C), nn.GELU(), nn.Linear(C, C))
        self.sa = nn.ModuleList([AttnBlock(C) for _ in range(layers)])
        self.qe = nn.Sequential(nn.Linear(d_in, C), nn.GELU(), nn.Linear(C, C))
        self.ca_q, self.ca_k, self.ca_v = nn.Linear(C, C), nn.Linear(C, C), nn.Linear(C, C)
        self.dec = nn.Sequential(nn.Linear(2 * C + 1, 2 * C), nn.GELU(), nn.Linear(2 * C, C), nn.GELU(), nn.Linear(C, 1))
        self.h = 4

    def forward(self, sb: SensorBatch, R: int):
        B, N = sb.pos.shape[:2]; C = self.ca_q.in_features
        r = self.enc(torch.cat([_fourier_embed(sb.pos), sb.vn[..., None]], -1))
        for l in self.sa:
            r = l(r)
        g = grid_coords(R, sb.pos.device)[None].expand(B, -1, -1)
        idw, _ = base_surface(sb, R, self.base)
        qe = self.qe(_fourier_embed(g))
        q = self.ca_q(qe).view(B, -1, self.h, C // self.h).transpose(1, 2)
        k = self.ca_k(r).view(B, N, self.h, C // self.h).transpose(1, 2)
        v = self.ca_v(r).view(B, N, self.h, C // self.h).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, -1, C)
        out = self.dec(torch.cat([qe, ctx, idw.flatten(2).transpose(1, 2)], -1)).transpose(1, 2).reshape(B, 1, R, R)
        return out.float() + (idw if self.idw_skip else 0.0)


class _Down(nn.Sequential):
    def __init__(self, ci, co):
        super().__init__(nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU(),
                         nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU())


class UNet(nn.Module):
    """Grid CNN baseline: sensors are rasterised on the 64x64 lattice (value, count) + IDW prefill + coordinates.
    For R != 64 the 64x64 prediction is bicubically upsampled (CNNs are not resolution-free)."""
    def __init__(self, base=48, idw_skip=True, native=64, base_kind="tps"):
        super().__init__()
        self.idw_skip, self.native, self.base_kind = idw_skip, native, base_kind
        b = base
        self.d1, self.d2, self.d3, self.d4 = _Down(5, b), _Down(b, 2 * b), _Down(2 * b, 4 * b), _Down(4 * b, 8 * b)
        self.u3, self.u2, self.u1 = _Down(12 * b, 4 * b), _Down(6 * b, 2 * b), _Down(3 * b, b)
        self.out = nn.Conv2d(b, 1, 1)

    def forward(self, sb: SensorBatch, R: int):
        B, N = sb.pos.shape[:2]; n = self.native
        ix = (sb.pos[..., 0] * n).long().clamp(0, n - 1); iy = (sb.pos[..., 1] * n).long().clamp(0, n - 1)
        flat = iy * n + ix
        cnt = torch.zeros(B, n * n, device=sb.pos.device).scatter_add_(1, flat, torch.ones_like(sb.vn))
        sm = torch.zeros(B, n * n, device=sb.pos.device).scatter_add_(1, flat, sb.vn)
        ras = (sm / cnt.clamp_min(1)).view(B, 1, n, n)
        idw, _ = base_surface(sb, n, self.base_kind)
        g = grid_coords(n, sb.pos.device).T.reshape(1, 2, n, n).expand(B, -1, -1, -1)
        x = torch.cat([ras, (cnt.view(B, 1, n, n) > 0).float(), idw, g], 1)
        e1 = self.d1(x); e2 = self.d2(F.max_pool2d(e1, 2)); e3 = self.d3(F.max_pool2d(e2, 2)); e4 = self.d4(F.max_pool2d(e3, 2))
        up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)
        d3 = self.u3(torch.cat([up(e4), e3], 1)); d2 = self.u2(torch.cat([up(d3), e2], 1)); d1 = self.u1(torch.cat([up(d2), e1], 1))
        out = self.out(d1).float() + (idw if self.idw_skip else 0.0)
        return out if R == n else F.interpolate(out, size=(R, R), mode="bicubic", align_corners=False)


# --------------------------------------------------------------------------- registry
def build(name: str) -> nn.Module:
    reg = {
        "slm_net": lambda: SLMNet(),
        "gnn_only": lambda: SLMNet(use_fno=False),
        "fno_only": lambda: SLMNet(gnn_layers=0),
        "slm_no_skip": lambda: SLMNet(idw_skip=False),
        "slm_idw": lambda: SLMNet(base="idw"),
        "slm_k4": lambda: SLMNet(k_s=4), "slm_k16": lambda: SLMNet(k_s=16),
        "slm_m8": lambda: SLMNet(modes=8), "slm_m24": lambda: SLMNet(modes=24),
        "slm_small": lambda: SLMNet(C=32, width=32, modes=12),
        "slm_w64": lambda: SLMNet(C=64, width=64),
        # revision 3 (recipe probe R2 adopted): component and capacity controls at the adopted width
        "fno_w64": lambda: SLMNet(C=64, width=64, gnn_layers=0), "gnn_w64": lambda: SLMNet(C=64, width=64, use_fno=False),
        "slm_w64fp": lambda: SLMNet(C=64, width=64),          # same architecture, trained with real-footprint batches (SLM_FP)
        "unet_w96": lambda: UNet(base=96),                     # U-Net with SLM-Net's parameter count (capacity control)
        "slm_net_uq": lambda: SLMNet(uq=True),
        "slm_gnn1": lambda: SLMNet(gnn_layers=1), "slm_gnn5": lambda: SLMNet(gnn_layers=5),
        "unet": lambda: UNet(), "anp": lambda: ANP(),
    }
    # loss ablations reuse slm_net architecture (the loss is selected in train.py via the name suffix)
    base = name.split("@")[0]
    # tapered base (results/taper_protocol.md): slm_ti2 = width 48, spline -> IDW, L = 2 ; slm_w64_tm4 = width 64, spline -> mean, L = 4
    m = re.fullmatch(r"slm(_w64)?_t([im])(\d+)", base)
    if m:
        kw = dict(C=64, width=64) if m.group(1) else {}
        return SLMNet(base="taper_idw" if m.group(2) == "i" else "taper_mean", taper=float(m.group(3)), **kw)
    return reg[base]()


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
