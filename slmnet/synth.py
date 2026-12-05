"""Fast GPU procedural seafloor generator (spectral synthesis + ridges, seamounts, canyons, fracture zones).

Used only for the sim-to-real experiments; units are metres of depth.
"""
from __future__ import annotations
import math
import torch


def _spectral_field(B, N, beta, aniso, ang, device, gen):
    ky = torch.fft.fftfreq(N, device=device)[:, None]; kx = torch.fft.fftfreq(N, device=device)[None, :]
    c, s = torch.cos(ang)[:, None, None], torch.sin(ang)[:, None, None]
    u = kx * c + ky * s; v = -kx * s + ky * c
    k = torch.sqrt((u * aniso[:, None, None]) ** 2 + v ** 2).clamp_min(1.0 / N)
    amp = k ** (-beta[:, None, None] / 2); amp[:, 0, 0] = 0
    noise = torch.randn(B, N, N, device=device, generator=gen, dtype=torch.float32)
    f = torch.fft.ifft2(torch.fft.fft2(noise) * amp).real
    return (f - f.mean((1, 2), keepdim=True)) / f.std((1, 2), keepdim=True).clamp_min(1e-6)


def generate(B: int, N: int = 256, device="cuda", seed: int | None = None) -> torch.Tensor:
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(B, device=device, generator=gen)
    beta = r(2.4, 3.6); aniso = r(1.0, 4.0); ang = r(0, math.pi)
    f = _spectral_field(B, N, beta, aniso, ang, device, gen)                    # abyssal-hill / fractal texture
    ys, xs = torch.meshgrid(torch.linspace(0, 1, N, device=device), torch.linspace(0, 1, N, device=device), indexing="ij")
    z = f * r(15, 120)[:, None, None]
    # seamounts
    for _ in range(3):
        cx, cy = r(0, 1)[:, None, None], r(0, 1)[:, None, None]
        h, w = r(0, 1)[:, None, None] * r(300, 2500)[:, None, None], r(0.03, 0.15)[:, None, None]
        on = (torch.rand(B, 1, 1, device=device, generator=gen) < 0.5).float()
        z = z - on * h * torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * w ** 2))
    # ridge / trench / fracture: signed distance to a random line
    ang2 = r(0, math.pi)[:, None, None]; off = r(0.2, 0.8)[:, None, None]
    d = (xs - 0.5) * -torch.sin(ang2) + (ys - 0.5) * torch.cos(ang2) - (off - 0.5)
    ridge = r(200, 1800)[:, None, None] * torch.exp(-d ** 2 / (2 * r(0.03, 0.12)[:, None, None] ** 2))
    kind = torch.randint(0, 4, (B, 1, 1), device=device, generator=gen)
    z = z - ridge * (kind == 0) + ridge * (kind == 1) * 1.5                      # ridge (shallower) / trench (deeper)
    step = torch.tanh(d / r(0.01, 0.06)[:, None, None]) * r(100, 900)[:, None, None]
    z = z + step * (kind == 2)                                                    # fracture-zone / escarpment step
    # long-wavelength regional slope
    g = r(-1500, 1500)[:, None, None] * (xs * torch.cos(ang2) + ys * torch.sin(ang2))
    z = z + g + r(500, 5500)[:, None, None]
    return z.clamp_min(5.0).float()
