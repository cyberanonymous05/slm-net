import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from slmnet import models, predict


def _tps(sb, R):
    return models.tps_grid(sb.pos, sb.vn, R) * sb.sd[:, :, None, None] + sb.mu[:, :, None, None]


def test_window_origins_cover_every_cell():
    for n in (100, 256, 300, 700, 960):
        o = predict.window_origins(n)
        covered = np.zeros(max(n, 256), bool)
        for a in o:
            covered[a:a + 256] = True
        assert covered[:n].all() and o[0] == 0 and (n <= 256 or o[-1] == n - 256)


def test_blend_is_a_weighted_mean():
    rng = np.random.default_rng(0)
    ny, nx = 300, 520
    cx, cy = rng.uniform(0, nx, 3000), rng.uniform(0, ny, 3000)
    const = lambda sb, R: torch.full((1, 1, R, R), 1234.5)
    m, s, info = predict.grid_windowed(cx, cy, np.zeros(3000), (ny, nx), [const], device="cpu")
    assert info["windows"] == len(predict.window_origins(ny)) * len(predict.window_origins(nx)) and info["zoomed"] == 0
    assert s is None and np.allclose(m, 1234.5)


def test_stitched_tps_reproduces_a_plane():
    """A thin-plate spline reproduces a plane exactly, so the stitched grid must too: checks window placement, the
    x / y order and the half-cell convention of the blending."""
    rng = np.random.default_rng(1)
    ny, nx = 330, 610
    cx, cy = rng.uniform(0, nx, 2500), rng.uniform(0, ny, 2500)
    plane = lambda x, y: 3000.0 + 2.0 * x - 5.0 * y
    m, s, _ = predict.grid_windowed(cx, cy, plane(cx, cy), (ny, nx), [_tps, _tps], device="cpu")
    X, Y = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5)
    assert np.nanmax(np.abs(m - plane(X, Y))) < 0.5            # metres, over a 1000 m+ range
    assert np.allclose(s, 0, atol=1e-3)                         # identical members: zero spread


def test_cli_switches_to_windows_for_large_areas(tmp_path, monkeypatch):
    rng = np.random.default_rng(2)
    lon, lat = rng.uniform(-44, -42, 1500), rng.uniform(30, 31.5, 1500)
    calls = {}
    def fake(lon_, lat_, dep_, ckpts, tta=False, extent=None, device=None):
        calls["windowed"] = True
        return dict(depth=np.ones((4, 5)), depth_std=None, lon=np.zeros((4, 5)), lat=np.zeros((4, 5)), frame=dict(side=2e5))
    monkeypatch.setattr(predict, "grid_soundings_windowed", fake)
    f = tmp_path / "s.csv"; np.savetxt(f, np.stack([lon, lat, 3000 + 0 * lon], 1), delimiter=",")
    predict.main([str(f), "--ckpt", "x.pt", "--out", str(tmp_path / "g.npy")])
    assert calls.get("windowed")


def test_blend_is_continuous_where_a_window_is_skipped():
    """Soundings removed from the middle of the area: the middle window is skipped and its area must be filled smoothly
    (the old floor on the taper made a visible step there)."""
    rng = np.random.default_rng(3)
    ny = nx = 640
    cx, cy = rng.uniform(0, nx, 4000), rng.uniform(0, ny, 4000)
    keep = ~((np.abs(cx - 320) < 150) & (np.abs(cy - 320) < 150))
    def per_window(sb, R):                                   # a different constant in every window: worst case for seams
        return torch.full((1, 1, R, R), float(sb.pos.shape[1]))
    m, _, info = predict.grid_windowed(cx[keep], cy[keep], np.zeros(keep.sum()), (ny, nx), [per_window], device="cpu",
                                       min_pts=200)
    assert info["zoomed"] >= 1 and np.isfinite(m).all()          # sparse windows used a wider context; no empty cells
    step = max(np.abs(np.diff(m, axis=1)).max(), np.abs(np.diff(m, axis=0)).max())
    spread = m.max() - m.min()
    assert step < 0.05 * spread, (step, spread)
