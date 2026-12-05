"""Classical interpolators with automatic parameter fitting: IDW, nearest, linear (Delaunay), thin-plate spline,
ordinary / universal kriging (per-tile variogram fit, local neighbourhood solve on the GPU).

Each ``predict(sb, R)`` returns metres (B,1,R,R). CPU-bound methods are parallelised over tiles (process pool).
"""
from __future__ import annotations
import math, os, shutil
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from . import models
from .models import grid_coords, knn, _gather

_POOL = None


def pool(n=int(os.environ.get("SLM_POOL", "8"))):
    global _POOL
    if _POOL is None:
        _POOL = ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"))
    return _POOL


# ------------------------------------------------------------------ CPU workers (numpy / scipy only)
def _grid_np(R):
    t = (np.arange(R) + 0.5) / R
    xx, yy = np.meshgrid(t, t)
    return np.stack([xx.ravel(), yy.ravel()], -1)


def _w_nearest(a):
    from scipy.spatial import cKDTree
    pos, v, R = a
    return v[cKDTree(pos).query(_grid_np(R))[1]].reshape(R, R)


def _w_linear(a):
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    pos, v, R = a
    q = _grid_np(R)
    try:
        out = LinearNDInterpolator(pos, v)(q)
    except Exception:              # degenerate (collinear) sounding set: no triangulation exists -> nearest neighbour
        return _w_nearest((pos, v, R))
    bad = np.isnan(out)
    if bad.any():
        out[bad] = NearestNDInterpolator(pos, v)(q[bad])
    return out.reshape(R, R)


def _w_tps(a):
    from scipy.interpolate import RBFInterpolator
    pos, v, R, smooth, nb = a
    try:
        f = RBFInterpolator(pos, v, kernel="thin_plate_spline", smoothing=smooth, neighbors=min(nb, len(v)))
        return f(_grid_np(R)).reshape(R, R)
    except Exception:              # degenerate (collinear) sounding set: the affine part is undetermined -> nearest neighbour
        return _w_nearest((pos, v, R))


GMT_BIN = os.environ.get("SLM_GMT") or shutil.which("gmt") or "gmt"


def _w_gmt(a):
    """GMT `surface`: continuous-curvature spline in tension (Smith & Wessel 1990), the standard bathymetry gridder."""
    import subprocess, tempfile
    pos, v, R, tension = a
    with tempfile.TemporaryDirectory() as td:
        np.savetxt(os.path.join(td, "in.xyz"), np.c_[pos[:, 0], pos[:, 1], v], fmt="%.9f")
        r = subprocess.run([GMT_BIN, "surface", "in.xyz", "-R0/1/0/1", f"-I{1.0 / R:.12g}", "-r", f"-T{tension}", "-C0.0001", "-N2000", "-Gout.nc", "--GMT_VERBOSE=e"],
                           cwd=td, capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise RuntimeError("gmt surface failed: " + r.stderr[-300:])
        import netCDF4
        with netCDF4.Dataset(os.path.join(td, "out.nc")) as ds:
            z = np.asarray(ds.variables["z"][:], dtype=np.float64)
            y = np.asarray(ds.variables["y"][:]) if "y" in ds.variables else np.asarray(ds.variables["lat"][:])
    return z if y[0] < y[-1] else z[::-1]                                        # rows ordered by ascending y, like our grids


def _w_variogram(a):
    """Fit nugget / partial sill / range for spherical, exponential, gaussian models; return best."""
    from scipy.spatial.distance import pdist
    from scipy.optimize import least_squares
    pos, v = a
    rng = np.random.RandomState(0)
    sub = rng.choice(len(v), min(len(v), 500), replace=False)
    d = pdist(pos[sub]); g = 0.5 * pdist(v[sub, None], "sqeuclidean")
    hmax = 0.5 * d.max()
    edges = np.linspace(0, hmax, 16)
    bi = np.digitize(d, edges) - 1
    ok = (bi >= 0) & (bi < 15)
    cnt = np.bincount(bi[ok], minlength=15)[:15].astype(float)
    gam = np.bincount(bi[ok], weights=g[ok], minlength=15)[:15] / np.maximum(cnt, 1)
    h = np.bincount(bi[ok], weights=d[ok], minlength=15)[:15] / np.maximum(cnt, 1)
    m = cnt > 3
    h, gam, cnt = h[m], gam[m], cnt[m]
    var = float(v.var()) + 1e-9
    best = None
    for mid, fn in enumerate((_sph, _exp)):   # Gaussian model excluded: unstable in local neighbourhood solves
        def res(p):
            return (fn(h, p[0], p[1], p[2]) - gam) * np.sqrt(cnt) / (gam + 1e-3 * var)
        try:
            s = least_squares(res, x0=[0.1 * var, var, 0.2], bounds=([0, 1e-4 * var, 0.02], [var, 5 * var, 3.0]))
            if best is None or s.cost < best[0]:
                best = (s.cost, mid, *s.x)
        except Exception:
            pass
    if best is None:
        best = (0, 1, 0.1 * var, var, 0.3)
    return best[1:]


ANISO_MIN_N, ANISO_GAIN = 40, 0.0       # fit anisotropy only with >= 40 soundings; whether it is used is then decided per tile by
                                         # leave-one-out cross-validation at the soundings (Classical.mean_std), the standard check


def _w_variogram_aniso(a):
    """Geometric anisotropy: (model, nugget, partial sill, major range, minor/major ratio, major-axis angle in radians).
    Directional experimental variogram (4 direction classes x 12 lag classes), weighted least squares as in the isotropic fit."""
    from scipy.optimize import least_squares
    pos, v = a
    mid, nug, sill, rng0 = _w_variogram(a)
    iso = (mid, nug, sill, rng0, 1.0, 0.0)
    if len(v) < ANISO_MIN_N:
        return iso
    r = np.random.RandomState(0)
    sub = r.choice(len(v), min(len(v), 500), replace=False)
    P, V = pos[sub], v[sub]
    iu = np.triu_indices(len(sub), 1)
    dx, dy = (P[:, None, 0] - P[None, :, 0])[iu], (P[:, None, 1] - P[None, :, 1])[iu]
    d = np.hypot(dx, dy); g = 0.5 * (V[:, None] - V[None, :])[iu] ** 2
    ang = np.mod(np.arctan2(dy, dx), np.pi)
    hmax = 0.5 * d.max()
    li = np.digitize(d, np.linspace(0, hmax, 13)) - 1
    ai = np.floor(np.mod(ang + np.pi / 8, np.pi) / (np.pi / 4)).astype(int)            # 4 direction classes centred on 0,45,90,135 deg
    ok = (li >= 0) & (li < 12)
    key = li[ok] * 4 + ai[ok]
    cnt = np.bincount(key, minlength=48).astype(float)
    sel = cnt > 3
    hb = np.bincount(key, weights=d[ok], minlength=48)[sel] / cnt[sel]
    ab = (np.arange(48) % 4)[sel] * np.pi / 4
    gb = np.bincount(key, weights=g[ok], minlength=48)[sel] / cnt[sel]
    cb = cnt[sel]
    if len(gb) < 12:
        return iso
    var = float(v.var()) + 1e-9
    fn = (_sph, _exp)[mid]

    def heff(p):
        c, s_ = np.cos(ab - p[4]), np.sin(ab - p[4])
        return hb * np.sqrt(c ** 2 + (s_ / p[3]) ** 2)

    def res(p):
        return (fn(heff(p), p[0], p[1], p[2]) - gb) * np.sqrt(cb) / (gb + 1e-3 * var)

    def res_iso(p):
        return (fn(hb, p[0], p[1], p[2]) - gb) * np.sqrt(cb) / (gb + 1e-3 * var)
    lo, hi = [0, 1e-4 * var, 0.02], [var, 5 * var, 3.0]
    try:
        ci = least_squares(res_iso, x0=[min(nug, var), min(max(sill, 1e-4 * var), 5 * var), min(max(rng0, 0.02), 3.0)], bounds=(lo, hi))
        best = None
        for th in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
            s2 = least_squares(res, x0=list(ci.x) + [0.6, th], bounds=(lo + [0.2, -np.pi], hi + [1.0, 2 * np.pi]))
            if best is None or s2.cost < best.cost:
                best = s2
    except Exception:
        return iso
    if best.cost > (1 - ANISO_GAIN) * ci.cost:
        return (mid, *ci.x, 1.0, 0.0)
    n_, s_, r_, q_, t_ = best.x
    return (mid, n_, s_, r_, q_, float(np.mod(t_, np.pi)))


def _aniso_T(ratio, theta):
    """Per-tile linear map (B,2,2): rotate the major axis onto x, then stretch the minor axis by 1/ratio."""
    c, s = torch.cos(theta), torch.sin(theta)
    Rm = torch.stack([torch.stack([c, s], -1), torch.stack([-s, c], -1)], -2)          # rotation by -theta
    S = torch.diag_embed(torch.stack([torch.ones_like(ratio), 1.0 / ratio], -1))
    return S @ Rm


def _sph(h, n, s, r):
    x = np.minimum(h / r, 1.0)
    return n + s * (1.5 * x - 0.5 * x ** 3)


def _exp(h, n, s, r):
    return n + s * (1 - np.exp(-3 * h / r))


def _gau(h, n, s, r):
    return n + s * (1 - np.exp(-3 * (h / r) ** 2))


# ------------------------------------------------------------------ GPU kriging
def _gamma_t(h, mid, nug, sill, rng):
    """Variogram on tensors. h (B,...); parameters (B,1,..)->broadcast. mid (B,) long."""
    x = h / rng
    sph = nug + sill * (1.5 * x.clamp(max=1.0) - 0.5 * x.clamp(max=1.0) ** 3)
    ex = nug + sill * (1 - torch.exp(-3 * x))
    ga = nug + sill * (1 - torch.exp(-3 * x ** 2))
    m = mid.view(-1, *([1] * (h.dim() - 1)))
    g = torch.where(m == 0, sph, torch.where(m == 1, ex, ga))
    return torch.where(h < 1e-9, torch.zeros_like(g), g)


@torch.no_grad()
def kriging_points(pos, vn, par, q, k=32, universal=False, chunk=2048, T=None, return_var=False, exclude_self=False):
    """Local-neighbourhood ordinary / universal kriging at query points q (B,M,2), on the GPU or CPU.
    T (B,2,2): optional anisotropy map applied to all coordinates. return_var: also return the kriging variance
    (normalised units), sigma^2 = sol . rhs of the kriging system. exclude_self: leave-one-out (q must equal pos)."""
    B, N = vn.shape
    dev = pos.device
    P = par.to(dev)
    mid, nug, sill, rng = P[:, 0].long(), P[:, 1], P[:, 2], P[:, 3]
    sh = lambda t, n: t.view(-1, *([1] * n))
    if T is not None:
        T = T.to(dev).float()
        pos = torch.einsum("bij,bnj->bni", T, pos.float()); q = torch.einsum("bij,bnj->bni", T, q.float())
    outs, vars_ = [], []
    kk = min(k, N - (1 if exclude_self else 0))
    for s in range(0, q.shape[1], chunk):
        qq = q[:, s:s + chunk]; M = qq.shape[1]
        if exclude_self:
            d = torch.cdist(qq.float(), pos.float())
            d[:, torch.arange(M, device=dev), torch.arange(s, s + M, device=dev)] = 1e9
            dist, idx = d.topk(kk, dim=-1, largest=False)
        else:
            dist, idx = knn(qq, pos, kk)
        nb = _gather(pos, idx).double(); nv = _gather(vn, idx).double()          # B,M,k,2 / B,M,k
        h = torch.cdist(nb, nb)                                                    # B,M,k,k
        nd = 3 if universal else 1
        A = torch.zeros(B, M, kk + nd, kk + nd, device=dev, dtype=torch.float64)
        A[:, :, :kk, :kk] = _gamma_t(h, mid, sh(nug, 3).double(), sh(sill, 3).double(), sh(rng, 3).double())
        A[:, :, :kk, kk] = 1; A[:, :, kk, :kk] = 1
        b = torch.zeros(B, M, kk + nd, device=dev, dtype=torch.float64)
        b[:, :, :kk] = _gamma_t(dist.double(), mid, sh(nug, 2).double(), sh(sill, 2).double(), sh(rng, 2).double())
        b[:, :, kk] = 1
        if universal:
            A[:, :, :kk, kk + 1:kk + 3] = nb; A[:, :, kk + 1:kk + 3, :kk] = nb.transpose(-1, -2)
            b[:, :, kk + 1:kk + 3] = qq.double()
        A[:, :, :kk, :kk] += torch.eye(kk, device=dev, dtype=torch.float64) * 1e-8 * sh(sill, 3).double()
        w, info = torch.linalg.solve_ex(A, b[..., None])
        bad = (info != 0) | ~torch.isfinite(w).all(dim=(-2, -1))
        if bad.any():      # degenerate neighbourhoods (e.g. collinear soundings with a linear drift): minimum-norm solution
            w[bad] = torch.linalg.pinv(A[bad]) @ b[bad][..., None]
        w = w[..., 0]
        outs.append((w[:, :, :kk] * nv).sum(-1))
        if return_var:
            vars_.append((w * b).sum(-1).clamp_min(0))
    out = torch.cat(outs, 1).float()
    return (out, torch.cat(vars_, 1).float()) if return_var else out


@torch.no_grad()
def kriging_grid(pos, vn, par, R, k=32, universal=False, chunk=2048, T=None, return_var=False):
    B = vn.shape[0]
    g = grid_coords(R, pos.device)[None].expand(B, -1, -1)
    r = kriging_points(pos, vn, par, g, k, universal, chunk, T, return_var)
    if return_var:
        return r[0].view(B, 1, R, R), r[1].view(B, 1, R, R)
    return r.view(B, 1, R, R)


# ------------------------------------------------------------------ method wrappers (return metres)
def _np(sb):
    return sb.pos.double().cpu().numpy(), sb.vn.double().cpu().numpy()


def _to_m(sb, out):
    return out * sb.sd[:, :, None, None] + sb.mu[:, :, None, None]


class Classical:
    def __init__(self, kind, **kw):
        self.kind, self.kw = kind, kw
        self.name = kind + ("" if not kw else "[" + ",".join(f"{k}={v}" for k, v in kw.items()) + "]")

    def __call__(self, sb, R):
        dev = sb.pos.device
        if self.kind == "idw":
            out, _ = models.idw_grid(sb.pos, sb.vn, R, k=self.kw.get("k", 16), power=self.kw.get("p", 2.0))
            return _to_m(sb, out)
        pos, vn = _np(sb)
        P = pool()
        if self.kind in ("nearest", "linear", "tps"):
            fn = {"nearest": _w_nearest, "linear": _w_linear, "tps": _w_tps}[self.kind]
            args = [(pos[i], vn[i], R) + ((self.kw.get("smooth", 1e-3), self.kw.get("nb", 48)) if self.kind == "tps" else ()) for i in range(len(vn))]
            res = list(P.map(fn, args))
            out = torch.tensor(np.stack(res), dtype=torch.float32, device=dev)[:, None]
            return _to_m(sb, out)
        if self.kind == "gmt":
            res = list(P.map(_w_gmt, [(pos[i], vn[i], R, self.kw.get("T", 0.25)) for i in range(len(vn))]))
            return _to_m(sb, torch.tensor(np.stack(res), dtype=torch.float32, device=dev)[:, None])
        if self.kind in ("ok", "uk", "ok_aniso", "uk_aniso"):
            out, _ = self.mean_std(sb, R, with_std=False)
            return out
        raise ValueError(self.kind)

    def mean_std(self, sb, R, with_std=True):
        """Kriging prediction and kriging standard deviation, both in metres: (B,1,R,R) each (std None if not requested).
        SLM_KRIGE_CPU=1: solve on the CPU (sensor sets are still drawn wherever the caller drew them, so pairing is kept)."""
        dev0 = sb.pos.device
        if os.environ.get("SLM_KRIGE_CPU") == "1" and dev0.type == "cuda":
            from .core import SensorBatch
            m, sd = self.mean_std(SensorBatch(sb.pos.cpu(), sb.val.cpu()), R, with_std)
            return m.to(dev0), (sd.to(dev0) if sd is not None else None)
        pos, vn = _np(sb)
        P = pool()
        aniso = self.kind.endswith("_aniso"); uni = self.kind.startswith("uk"); k = self.kw.get("k", 32)
        args = [(pos[i], vn[i]) for i in range(len(vn))]
        par = torch.tensor(np.array(list(P.map(_w_variogram, args))), dtype=torch.float32)
        T = None
        if aniso:   # per tile: anisotropic or isotropic model, whichever has the lower leave-one-out error at the soundings
            pa = torch.tensor(np.array(list(P.map(_w_variogram_aniso, args))), dtype=torch.float32)
            Ta = _aniso_T(pa[:, 4], pa[:, 5])
            e_iso = (kriging_points(sb.pos, sb.vn, par, sb.pos, k, uni, exclude_self=True) - sb.vn).pow(2).mean(1)
            e_an = (kriging_points(sb.pos, sb.vn, pa[:, :4], sb.pos, k, uni, T=Ta, exclude_self=True) - sb.vn).pow(2).mean(1)
            use = (e_an < e_iso).cpu() & (pa[:, 4] < 1)
            self.last_use_aniso = use
            par = torch.where(use[:, None], pa[:, :4], par)
            T = _aniso_T(torch.where(use, pa[:, 4], torch.ones_like(pa[:, 4])), torch.where(use, pa[:, 5], torch.zeros_like(pa[:, 5])))
        r = kriging_grid(sb.pos, sb.vn, par, R, k=k, universal=uni, T=T, return_var=with_std)
        out, var = (r if with_std else (r, None))
        std = var.sqrt() * sb.sd[:, :, None, None] if with_std else None
        return _to_m(sb, out), std
