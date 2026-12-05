"""GPU-resident data pipeline: tile augmentation, sensor sampling (5 survey geometries), normalisation, metrics.

Everything here runs on the GPU in batches, so no DataLoader workers are needed.
Sensor positions are continuous coordinates in [0,1]^2 (x to the right, y downward); sensor values are
point soundings read (bilinearly) from the full-resolution tile, so they are independent of the output grid.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F

PIX_M = 463.83          # metres per 15-arc-second pixel at the equator
STRATEGIES = ("random", "uniform", "clustered", "transect", "swath")
G = 64                   # sampling lattice (coverage is always defined relative to a 64x64 grid)


# --------------------------------------------------------------------------- sampling
def _gumbel_topk(weights: torch.Tensor, n: int, gen: torch.Generator | None) -> torch.Tensor:
    """Sample n distinct cells per batch row with probability ~ weights (Gumbel top-k trick)."""
    u = torch.rand(weights.shape, device=weights.device, generator=gen).clamp_(1e-9, 1 - 1e-9)
    key = torch.log(weights.clamp_min(1e-12)) - torch.log(-torch.log(u))
    return key.topk(n, dim=1).indices


def _line_distance(B, device, n_lines, gen):
    """Distance (in domain units) from every lattice cell to the nearest of n random lines."""
    ys, xs = torch.meshgrid(torch.arange(G, device=device), torch.arange(G, device=device), indexing="ij")
    px = ((xs.flatten() + 0.5) / G)[None, None]; py = ((ys.flatten() + 0.5) / G)[None, None]    # 1,1,G2
    ang = torch.rand(B, n_lines, 1, device=device, generator=gen) * math.pi
    off = torch.rand(B, n_lines, 1, device=device, generator=gen)
    # line through centre point (cx, cy) with direction (cos a, sin a); offset moves the centre
    cx = 0.5 + (off - 0.5) * 0.9 * -torch.sin(ang) * 1.0
    cy = 0.5 + (off - 0.5) * 0.9 * torch.cos(ang) * 1.0
    d = (px - cx) * (-torch.sin(ang)) + (py - cy) * torch.cos(ang)                              # B,L,G2
    return d.abs().min(dim=1).values                                                            # B,G2


# --------------------------------------------------------------------------- real survey footprints (training only)
_FP = {"masks": None, "counts": None}


def set_footprints(masks: torch.Tensor):
    """masks (M, G, G) bool on the sampling device: real multibeam footprints of TRAINING tiles; enables strategy 'footprint'."""
    m = masks.reshape(len(masks), -1).bool()
    cnt = m.sum(1)
    order = torch.sort(cnt, stable=True).indices          # stable: identical sounding sets in every evaluation run
    _FP["masks"], _FP["counts"] = m[order].contiguous(), cnt[order].contiguous()


def _footprint_weights(B: int, n: int, device, gen) -> torch.Tensor:
    """(B, G*G) sampling weights: a random real footprint with n <= surveyed cells <= 1.3 n (at least 8 candidates), under a
    random rotation by a multiple of 90 degrees and a random flip; the n soundings are then drawn inside it (thinning)."""
    m, cnt = _FP["masks"], _FP["counts"]
    lo = int(torch.searchsorted(cnt, torch.tensor([n], device=cnt.device)))
    hi = int(torch.searchsorted(cnt, torch.tensor([int(1.3 * n) + 1], device=cnt.device)))
    if hi - lo < 8:
        lo = max(0, min(lo, len(cnt) - 8)); hi = min(len(cnt), lo + 8)
    pick = torch.randint(lo, hi, (B,), device=device, generator=gen).to(m.device)
    k = torch.randint(0, 4, (B,), device=device, generator=gen).tolist()
    fl = torch.randint(0, 2, (B,), device=device, generator=gen).tolist()
    w = m[pick].view(B, G, G).to(device)
    w = torch.stack([torch.rot90(w[i].flip(-1) if fl[i] else w[i], k[i], (0, 1)) for i in range(B)])
    return w.reshape(B, -1).float() + 1e-6


def sample_cells(B: int, n: int, strategy: str, device, gen=None) -> torch.Tensor:
    """Return flat lattice indices (B, n) on the GxG lattice."""
    G2 = G * G
    n = min(n, G2)
    if strategy == "footprint":
        if _FP["masks"] is None:
            raise RuntimeError("strategy 'footprint' needs core.set_footprints(...) first")
        return _gumbel_topk(_footprint_weights(B, n, device, gen), n, gen)
    if strategy == "random":
        return _gumbel_topk(torch.ones(B, G2, device=device), n, gen)
    if strategy == "uniform":                      # stratified / jittered regular network
        g = math.ceil(math.sqrt(n))
        i = torch.arange(g, device=device)
        cy, cx = torch.meshgrid(i, i, indexing="ij")
        cell = ((cy.flatten() * G // g) * G + (cx.flatten() * G // g))[None].expand(B, -1)    # g^2 anchor cells
        sel = _gumbel_topk(torch.ones(B, g * g, device=device), n, gen)
        return torch.gather(cell, 1, sel)
    ys, xs = torch.meshgrid(torch.arange(G, device=device), torch.arange(G, device=device), indexing="ij")
    px = ((xs.flatten() + 0.5) / G)[None, None]; py = ((ys.flatten() + 0.5) / G)[None, None]
    if strategy == "clustered":
        k = int(torch.randint(3, 8, (1,), device=device, generator=gen))
        c = torch.rand(B, k, 2, device=device, generator=gen)
        sig = 0.05 + 0.07 * torch.rand(B, k, 1, device=device, generator=gen)
        d2 = (px - c[..., 0:1]) ** 2 + (py - c[..., 1:2]) ** 2
        w = torch.exp(-d2 / (2 * sig ** 2)).sum(1) + 1e-4
        return _gumbel_topk(w, n, gen)
    if strategy in ("transect", "swath"):
        n_lines = int(torch.randint(3, 7, (1,), device=device, generator=gen))
        d = _line_distance(B, device, n_lines, gen)
        half = (0.8 if strategy == "transect" else 3.5) / G          # half-width in domain units
        w = torch.exp(-(d / half) ** 2 / 2) + 1e-5
        return _gumbel_topk(w, n, gen)
    raise ValueError(strategy)


def cells_to_points(cells: torch.Tensor, gen=None, jitter: bool = True) -> torch.Tensor:
    """Flat lattice cells -> continuous (x, y) in [0,1]^2 (uniform jitter inside the cell)."""
    iy, ix = cells // G, cells % G
    pts = torch.stack([ix, iy], dim=-1).float() + 0.5
    if jitter:
        pts = pts + (torch.rand(pts.shape, device=pts.device, generator=gen) - 0.5) * 0.98
    return pts / G


# --------------------------------------------------------------------------- tile geometry
def make_theta(B: int, device, aug: bool, gen=None) -> torch.Tensor:
    """Affine maps (output [-1,1]^2 -> tile [-1,1]^2): random crop scale, translation, rot90, flip."""
    th = torch.zeros(B, 2, 3, device=device)
    if not aug:
        th[:, 0, 0] = th[:, 1, 1] = 1.0
        return th
    s = 0.5 + 0.5 * torch.rand(B, device=device, generator=gen)                     # crop side fraction
    k = torch.randint(0, 4, (B,), device=device, generator=gen).float()
    flip = (torch.rand(B, device=device, generator=gen) < 0.5).float() * 2 - 1
    c, sn = torch.cos(k * math.pi / 2), torch.sin(k * math.pi / 2)
    th[:, 0, 0] = s * c * flip; th[:, 0, 1] = -s * sn
    th[:, 1, 0] = s * sn * flip; th[:, 1, 1] = s * c
    t = (1 - s)[:, None] * (torch.rand(B, 2, device=device, generator=gen) * 2 - 1)
    th[:, :, 2] = t
    return th


def render(tiles: torch.Tensor, theta: torch.Tensor, R: int) -> torch.Tensor:
    """Resample (B,1,H,W) tiles to an RxR grid through theta; downsampling is area-averaged."""
    up = R * 2 if R * 2 <= tiles.shape[-1] else R
    grid = F.affine_grid(theta, (tiles.shape[0], 1, up, up), align_corners=False)
    out = F.grid_sample(tiles, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return F.avg_pool2d(out, up // R) if up != R else out


def point_values(tiles: torch.Tensor, theta: torch.Tensor, pts01: torch.Tensor) -> torch.Tensor:
    """Point soundings at continuous output coordinates pts01 (B,N,2) in [0,1] -> values (B,N)."""
    p = pts01 * 2 - 1
    q = torch.einsum("bij,bnj->bni", theta[:, :, :2], p) + theta[:, None, :, 2]
    out = F.grid_sample(tiles, q[:, :, None, :], mode="bilinear", padding_mode="border", align_corners=False)
    return out[:, 0, :, 0]


class SensorBatch:
    """pos (B,N,2) in [0,1], val (B,N) metres, plus normalisation stats computed from sensors only."""
    __slots__ = ("pos", "val", "mu", "sd", "vn")

    def __init__(self, pos, val):
        self.pos, self.val = pos, val
        self.mu = val.mean(1, keepdim=True)
        self.sd = val.std(1, keepdim=True).clamp_min(2.0)           # metres; floor avoids /0 on flat tiles
        self.vn = (val - self.mu) / self.sd


def make_batch(tiles: torch.Tensor, n: int, strategy: str, R: int, aug: bool, gen=None,
               snr_db: float | None = None, noise_aug: bool = False, device=None):
    """tiles: (B,1,256,256) metres on `device`. Returns SensorBatch and target (B,1,R,R) metres."""
    device = tiles.device
    B = tiles.shape[0]
    theta = make_theta(B, device, aug, gen)
    cells = sample_cells(B, n, strategy, device, gen)
    pts = cells_to_points(cells, gen, jitter=True)
    val = point_values(tiles, theta, pts)
    tgt = render(tiles, theta, R)
    if snr_db is not None or noise_aug:
        sd = val.std(1, keepdim=True)
        if noise_aug:
            snr = torch.tensor([1e9, 30., 20., 10.], device=device)[torch.randint(0, 4, (B, 1), device=device, generator=gen)]
            snr = torch.where(torch.rand(B, 1, device=device, generator=gen) < 0.5, torch.full_like(snr, 1e9), snr)
        else:
            snr = torch.full((B, 1), snr_db, device=device)
        val = val + sd * 10 ** (-snr / 20) * torch.randn(val.shape, device=device, generator=gen)
    return SensorBatch(pts, val), tgt


def n_from_coverage(cov: float) -> int:
    return max(8, int(round(cov * G * G)))


# --------------------------------------------------------------------------- metrics (GPU, per sample)
def _gauss_win(device, size=7, sigma=1.5):
    ax = torch.arange(size, device=device).float() - size // 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(a, b, data_range):
    w = _gauss_win(a.device)
    mu_a, mu_b = F.conv2d(a, w), F.conv2d(b, w)
    saa = F.conv2d(a * a, w) - mu_a ** 2; sbb = F.conv2d(b * b, w) - mu_b ** 2; sab = F.conv2d(a * b, w) - mu_a * mu_b
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    return s.flatten(1).mean(1)


def terrain_derivs(z: torch.Tensor, dx: torch.Tensor, dy: float):
    """slope (deg) and laplacian (m per km^2) from depth (B,1,R,R); dx (B,) metres, dy metres."""
    gy = (z[:, :, 2:, 1:-1] - z[:, :, :-2, 1:-1]) / (2 * dy)
    gx = (z[:, :, 1:-1, 2:] - z[:, :, 1:-1, :-2]) / (2 * dx[:, None, None, None])
    slope = torch.rad2deg(torch.atan(torch.sqrt(gx ** 2 + gy ** 2)))
    lap = ((z[:, :, 2:, 1:-1] + z[:, :, :-2, 1:-1] - 2 * z[:, :, 1:-1, 1:-1]) / dy ** 2 +
           (z[:, :, 1:-1, 2:] + z[:, :, 1:-1, :-2] - 2 * z[:, :, 1:-1, 1:-1]) / dx[:, None, None, None] ** 2) * 1e6
    return slope, lap


def morans_i(e: torch.Tensor) -> torch.Tensor:
    """Moran's I of the error field with rook contiguity, per sample. e: (B,1,R,R)."""
    e = e - e.mean((2, 3), keepdim=True)
    num = (e[:, :, :, :-1] * e[:, :, :, 1:]).sum((1, 2, 3)) + (e[:, :, :-1, :] * e[:, :, 1:, :]).sum((1, 2, 3))
    n_edges = e[:, :, :, :-1].numel() // e.shape[0] + e[:, :, :-1, :].numel() // e.shape[0]
    den = (e ** 2).sum((1, 2, 3))
    n = e[0].numel()
    return (n / (2 * n_edges)) * 2 * num / den.clamp_min(1e-9)     # symmetric weights: sum_ij w_ij = 2*n_edges


def all_metrics(pred, tgt, lat_deg: torch.Tensor | None = None):
    """pred,tgt: (B,1,R,R) metres. Returns dict of (B,) tensors."""
    B, _, R, _ = pred.shape
    err = pred - tgt
    var = tgt.flatten(1).var(1, unbiased=False)
    mse = (err ** 2).flatten(1).mean(1)
    out = dict(rmse=mse.sqrt(), mae=err.abs().flatten(1).mean(1), bias=err.flatten(1).mean(1),
               r2=1 - mse / var.clamp_min(1e-6), nrmse=mse.sqrt() / var.sqrt().clamp_min(1e-3))
    dy = PIX_M * 256 / R
    lat = lat_deg if lat_deg is not None else torch.zeros(B, device=pred.device)
    dx = dy * torch.cos(torch.deg2rad(lat))
    sp, lp = terrain_derivs(pred, dx, dy); st, lt = terrain_derivs(tgt, dx, dy)
    out["slope_rmse"] = ((sp - st) ** 2).flatten(1).mean(1).sqrt()
    out["slope_bias"] = (sp - st).flatten(1).mean(1)
    out["lap_rmse"] = ((lp - lt) ** 2).flatten(1).mean(1).sqrt()
    out["rms_rough_ratio"] = lp.flatten(1).std(1) / lt.flatten(1).std(1).clamp_min(1e-9)
    rng = (tgt.flatten(1).max(1).values - tgt.flatten(1).min(1).values).clamp_min(1.0)
    out["ssim"] = ssim(pred, tgt, rng[:, None, None, None])
    out["moran_err"] = morans_i(err)
    return out
