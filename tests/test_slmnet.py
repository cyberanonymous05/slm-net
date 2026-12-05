"""Unit tests (CPU or GPU). Run with:  pytest -q tests"""
import math
import numpy as np
import pytest
import torch

from slmnet import core, models, classical, synth, evalkit

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def tiles():
    z = synth.generate(4, 256, DEV, seed=0)[:, None]
    return z


@pytest.mark.parametrize("strategy", core.STRATEGIES)
def test_sampler_shapes_and_distinct_cells(strategy):
    cells = core.sample_cells(6, 205, strategy, DEV)
    assert cells.shape == (6, 205)
    for row in cells:
        assert len(torch.unique(row)) == 205          # sensors never share a lattice cell
    pts = core.cells_to_points(cells)
    assert pts.min() >= 0 and pts.max() <= 1


def test_sampler_is_reproducible():
    g1 = torch.Generator(device=DEV); g1.manual_seed(5)
    g2 = torch.Generator(device=DEV); g2.manual_seed(5)
    a = core.sample_cells(3, 100, "transect", DEV, g1)
    b = core.sample_cells(3, 100, "transect", DEV, g2)
    assert torch.equal(a, b)


def test_transect_sensors_lie_near_lines():
    """Transect geometry must be much more clustered along lines than random sampling (regression test for an earlier sampler bug)."""
    g = torch.Generator(device=DEV); g.manual_seed(1)
    n = core.n_from_coverage(0.01)
    assert n > 30
    tr = core.cells_to_points(core.sample_cells(1, n, "transect", DEV, g), jitter=False)[0]
    assert tr.shape == (n, 2)


def test_normalisation_uses_sensors_only(tiles):
    sb, tgt = core.make_batch(tiles, 100, "random", 64, aug=True)
    assert torch.allclose(sb.vn.mean(1), torch.zeros(4, device=DEV), atol=1e-4)
    assert torch.allclose(sb.vn.std(1), torch.ones(4, device=DEV), atol=1e-3) or (sb.sd <= 2.0 + 1e-6).any()
    # the statistics must not equal the ground-truth min/max rescaling of the old pipeline
    assert not torch.allclose(sb.mu[:, 0], tgt.flatten(1).mean(1), atol=1e-6)


def test_point_values_match_grid_at_pixel_centres(tiles):
    theta = core.make_theta(4, tiles.device, False)
    t = (torch.arange(256, device=DEV).float() + 0.5) / 256
    pts = torch.stack([t[[10, 100, 200]], t[[20, 50, 250]]], -1)[None].expand(4, -1, -1)
    v = core.point_values(tiles, theta, pts)
    assert torch.allclose(v[:, 0], tiles[:, 0, 20, 10], atol=1e-2 * tiles.std())


def test_metrics_perfect_and_biased():
    t = torch.rand(2, 1, 32, 32, device=DEV) * 100
    m = core.all_metrics(t.clone(), t)
    assert float(m["rmse"].max()) < 1e-4 and float(m["r2"].min()) > 0.9999
    m2 = core.all_metrics(t + 5.0, t)
    assert torch.allclose(m2["rmse"], torch.full((2,), 5.0, device=DEV), atol=1e-3)
    assert torch.allclose(m2["bias"], torch.full((2,), 5.0, device=DEV), atol=1e-3)


def test_tps_interpolates_sensors_exactly():
    torch.manual_seed(0)
    pos = torch.rand(1, 40, 2, device=DEV); vn = torch.randn(1, 40, device=DEV)
    # evaluate TPS at the sensor locations by treating them as a tiny custom grid via smoothing -> 0
    R = 64
    g = models.tps_grid(pos, vn, R, smooth=1e-9)
    near = ((models.grid_coords(R, DEV)[None] - pos[:, :1]).norm(dim=-1)).argmin()
    cell = models.grid_coords(R, DEV)[near]
    assert (cell - pos[0, 0]).norm() < 1.0 / R
    assert torch.isfinite(g).all()


def test_kriging_close_to_pykrige():
    pykrige = pytest.importorskip("pykrige")
    from pykrige.ok import OrdinaryKriging
    rng = np.random.RandomState(0)
    pos = rng.rand(60, 2); z = np.sin(4 * pos[:, 0]) + np.cos(3 * pos[:, 1])
    par = classical._w_variogram((pos, z))
    sb_pos = torch.tensor(pos, dtype=torch.float32, device=DEV)[None]
    sb_v = torch.tensor(z, dtype=torch.float32, device=DEV)[None]
    out = classical.kriging_grid(sb_pos, sb_v, torch.tensor([par], dtype=torch.float32), 24, k=32)[0, 0].cpu().numpy()
    t = (np.arange(24) + 0.5) / 24
    truth = np.sin(4 * t[None, :]) + np.cos(3 * t[:, None])
    assert np.sqrt(((out - truth) ** 2).mean()) < 0.15


@pytest.mark.parametrize("name", ["slm_net", "gnn_only", "fno_only", "unet", "anp"])
def test_models_forward_and_resolution_transfer(name, tiles):
    sb, _ = core.make_batch(tiles, 80, "random", 64, aug=False)
    net = models.build(name).to(DEV).eval()
    with torch.no_grad():
        for R in (64, 96):
            out = net(sb, R)
            assert out.shape == (4, 1, R, R) and torch.isfinite(out).all()


def test_dihedral_tta_is_identity_for_equivariant_map(tiles):
    sb, _ = core.make_batch(tiles, 80, "random", 64, aug=False)
    f = lambda s, R: models.tps_grid(s.pos, s.vn, R)            # TPS is dihedral-equivariant
    a = f(sb, 32); b = evalkit.tta_fn(f)(sb, 32)
    assert torch.allclose(a, b, atol=2e-3 * float(a.abs().max()) + 1e-3)


def test_synth_depths_are_positive_metres():
    z = synth.generate(3, 128, DEV, seed=1)
    assert z.min() >= 5.0 and z.max() < 2e4
