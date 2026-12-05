"""Tests for the revision-3 additions: kriging variance, anisotropic kriging, degenerate (collinear) sounding sets,
real-survey cross-validation folds and test-time adaptation. CPU is enough:  pytest -q tests"""
import numpy as np
import pytest
import torch

from slmnet import core, models, classical, run_rscv, tta_train, evalkit

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _field(n=120, seed=0):
    rng = np.random.RandomState(seed)
    pos = rng.rand(n, 2)
    z = 3000 + 80 * np.sin(5 * pos[:, 0]) + 40 * np.cos(3 * pos[:, 1])
    return pos, z


def test_kriging_variance_is_zero_at_data_and_grows_away_from_it():
    pos, z = _field()
    vn = (z - z.mean()) / z.std()
    par = torch.tensor([classical._w_variogram((pos, vn))], dtype=torch.float32)
    p = torch.tensor(pos, dtype=torch.float32, device=DEV)[None]; v = torch.tensor(vn, dtype=torch.float32, device=DEV)[None]
    m, var = classical.kriging_points(p, v, par, p, k=32, return_var=True)
    assert torch.allclose(m, v, atol=1e-3)                        # exact interpolator at the data
    assert var.max().item() < 5e-3                                 # ... with (numerically) zero kriging variance there
    far = torch.tensor([[[0.5, 1.4], [1.4, 0.5]]], device=DEV)     # outside the data hull
    _, var_far = classical.kriging_points(p, v, par, far, k=32, return_var=True)
    assert (var_far > 0.05).all()


def test_isotropic_transform_reproduces_ordinary_kriging():
    pos, z = _field(seed=1)
    vn = (z - z.mean()) / z.std()
    par = torch.tensor([classical._w_variogram((pos, vn))], dtype=torch.float32)
    p = torch.tensor(pos, dtype=torch.float32, device=DEV)[None]; v = torch.tensor(vn, dtype=torch.float32, device=DEV)[None]
    a = classical.kriging_grid(p, v, par, 16)
    T = classical._aniso_T(torch.tensor([1.0]), torch.tensor([0.3]))   # ratio 1: a pure rotation, distances unchanged
    b = classical.kriging_grid(p, v, par, 16, T=T)
    assert torch.allclose(a, b, atol=1e-4)


def test_anisotropy_fit_recovers_orientation():
    rng = np.random.RandomState(2)
    pos = rng.rand(400, 2)
    th = np.deg2rad(30.0)
    u = pos[:, 0] * np.cos(th) + pos[:, 1] * np.sin(th)            # ridges elongated along 30 deg vary across it only
    w = -pos[:, 0] * np.sin(th) + pos[:, 1] * np.cos(th)
    z = np.sin(12 * w) + 0.05 * np.sin(2 * u)
    mid, nug, sill, rng_, ratio, theta = classical._w_variogram_aniso((pos, (z - z.mean()) / z.std()))
    assert ratio < 0.7
    d = abs(((np.rad2deg(theta) - 30.0) + 90) % 180 - 90)          # major axis (longest range) along the ridges
    assert d < 20


@pytest.mark.parametrize("kind", ["nearest", "linear", "idw", "tps", "ok", "uk", "ok_aniso"])
def test_collinear_soundings_give_finite_grids(kind):
    x = (np.arange(40) + 0.5) / 64
    P = np.stack([x, x], 1)                                        # one straight track (diagonal)
    v = 3000 + 50 * np.sin(7 * x)
    sb = core.SensorBatch(torch.tensor(P, dtype=torch.float32, device=DEV)[None], torch.tensor(v, dtype=torch.float32, device=DEV)[None])
    g = classical.Classical(kind, **({"k": 32, "p": 4.0} if kind == "idw" else {}))(sb, 32)
    assert torch.isfinite(g).all()


def test_collinear_soundings_tps_base_and_network():
    x = (np.arange(40) + 0.5) / 64
    P = torch.tensor(np.stack([x, np.full_like(x, 0.3)], 1), dtype=torch.float32, device=DEV)[None]
    v = torch.tensor(3000 + 50 * np.sin(7 * x), dtype=torch.float32, device=DEV)[None]
    sb = core.SensorBatch(P, v)
    assert torch.isfinite(models.tps_grid(sb.pos, sb.vn, 32)).all()
    net = models.build("slm_small").to(DEV).eval()
    with torch.no_grad():
        assert torch.isfinite(net(sb, 32)).all()


def test_rscv_folds_are_balanced_blocks():
    f = run_rscv.fold_map(7)
    assert f.shape == (64, 64)
    counts = np.bincount(f[::8, ::8].ravel(), minlength=5)
    assert counts.sum() == 64 and counts.max() - counts.min() <= 1
    assert (f.reshape(8, 8, 8, 8).std(axis=(1, 3)) == 0).all()     # constant inside every 8 x 8 block
    assert (run_rscv.fold_map(7) == f).all()                       # deterministic


def test_rscv_tasks_never_leak_targets_into_inputs():
    mask = np.zeros((1, 64, 64), bool); mask[0, 10:14, :] = True
    depth = np.where(mask, 3000.0, np.nan).astype(np.float32)
    tk = run_rscv.tasks(mask, depth, [dict(qualifies=True)])
    for t in tk:
        iy = (t["pos"][:, 1] * 64 - 0.5).round().astype(int); ix = (t["pos"][:, 0] * 64 - 0.5).round().astype(int)
        assert not t["tgt"][iy, ix].any()


def test_test_time_adaptation_shapes_and_no_change_with_zero_steps():
    net = models.build("slm_small").to(DEV).eval()
    pos, z = _field(80, seed=3)
    sb = core.SensorBatch(torch.tensor(pos, dtype=torch.float32, device=DEV)[None], torch.tensor(z, dtype=torch.float32, device=DEV)[None])
    with torch.no_grad():
        base = evalkit.net_fn(net)(sb, 32)
        a0 = tta_train.adapt_fn(net, steps=0)(sb, 32)
        a2 = tta_train.adapt_fn(net, steps=2, lr=1e-4)(sb, 32)
    assert a2.shape == base.shape == (1, 1, 32, 32)
    assert torch.allclose(a0, base, atol=1e-2)
    for p in net.parameters():                                     # the original network is never modified
        assert not p.requires_grad or p.grad is None


def test_uq_head_returns_mean_and_logvar():
    net = models.build("slm_net_uq").to(DEV).eval()
    pos, z = _field(60, seed=4)
    sb = core.SensorBatch(torch.tensor(pos, dtype=torch.float32, device=DEV)[None], torch.tensor(z, dtype=torch.float32, device=DEV)[None])
    with torch.no_grad():
        m = net(sb, 32); m2, lv = net(sb, 32, with_var=True)
    assert m.shape == lv.shape == (1, 1, 32, 32) and torch.allclose(m, m2)


def test_footprint_sampler_draws_inside_real_footprints():
    G = core.G
    plus = np.zeros((G, G), bool); plus[31:33, :] = True; plus[:, 31:33] = True      # invariant under rotations / flips
    small = np.zeros((G, G), bool); small[5:7, 5:20] = True                           # 30 cells: too few for n = 200
    core.set_footprints(torch.tensor(np.stack([plus] * 8 + [small] * 8), device=DEV))
    g = torch.Generator(device=DEV); g.manual_seed(0)
    cells = core.sample_cells(16, 200, "footprint", DEV, g)
    assert cells.shape == (16, 200)
    assert plus.reshape(-1)[cells.cpu().numpy()].all()                                # only the large footprint qualifies
    assert (cells.sort(1).values.diff(dim=1) > 0).all()                               # distinct cells
    core._FP.update(masks=None, counts=None)


def test_revision3_training_queue_and_aliases():
    from slmnet import run_all, run_eval
    J = run_all.jobs("v3", 24000, 1e-3)
    count = {}
    for j in J:
        count[j["name"]] = count.get(j["name"], 0) + 1
        assert j["steps"] == 24000 and j["out"] == "runs/main_v3"
    assert count == {"slm_w64": 4, "unet": 3, "anp": 3, "gnn_w64": 2, "fno_w64": 2, "unet_w96": 1, "slm_w64fp": 4}
    assert all(j["env"] == {"SLM_FP": "0.25"} for j in J if j["name"] == "slm_w64fp")
    assert all(not j["env"] for j in J if j["name"] != "slm_w64fp")       # only the secondary variant sees real footprints
    for k, v in {"slm_w64": "slm_net", "fno_w64": "fno_only", "gnn_w64": "gnn_only", "slm_w64fp": "slm_net_fp", "unet_w96": "unet_wide"}.items():
        assert run_eval.ALIAS[k] == v
        models.build(k)                                                    # every aliased architecture exists


def test_distance_to_nearest_sounding_is_physical():
    from slmnet.run_distance import nearest_km
    pos = torch.tensor([[[0.5 / 64, 0.5 / 64]]])                           # one sounding at the centre of cell (0, 0)
    d = nearest_km(pos, torch.tensor([60.0]))
    assert abs(d[0, 0, 0].item()) < 1e-4
    assert abs(d[0, 1, 0].item() - 1.853) < 0.01                           # one cell north: 1 arc-minute of latitude
    assert abs(d[0, 0, 1].item() - 1.853 * 0.5) < 0.01                     # one cell east at 60 N: cos(60) = 0.5


def test_tapered_base_is_spline_near_soundings_and_idw_far_away():
    torch.manual_seed(1)
    pos = torch.rand(2, 30, 2) * 0.25                       # soundings in one corner -> large empty area elsewhere
    sb = core.SensorBatch(pos, 1000 + 50 * torch.randn(2, 30))
    tps, dn = models.base_surface(sb, 32, "tps")
    tap, _ = models.base_surface(sb, 32, "taper_idw", 1.0)
    idw, _ = models.idw_grid(sb.pos, sb.vn, 32)
    w = models.taper_weight(dn, 30, 1.0)
    near, far = w > 0.99, w < 1e-3
    assert near.any() and far.any()
    assert torch.allclose(tap, w * tps + (1 - w) * idw, atol=1e-5)                   # the blend, everywhere
    assert ((tap - tps)[near].abs() <= 0.011 * (tps - idw)[near].abs() + 1e-6).all()   # = spline near the soundings
    assert ((tap - idw)[far].abs() <= 1e-3 * (tps - idw)[far].abs() + 1e-6).all()      # = IDW far away
    assert tap.abs().max() <= max(tps.abs().max(), idw.abs().max()) + 1e-5
    mean_tap, _ = models.base_surface(sb, 32, "taper_mean", 1.0)
    assert mean_tap[far].abs().max() < 1e-2                  # reverts to the sounding mean (0 in normalised units)


def test_tapered_model_names_and_report_alias():
    from slmnet import run_eval
    for name, base, L, width in (("slm_ti1", "taper_idw", 1.0, 48), ("slm_w64_ti1", "taper_idw", 1.0, 64), ("slm_tm4", "taper_mean", 4.0, 48)):
        m = models.build(name)
        assert (m.base, m.taper) == (base, L)
        assert models.n_params(m) == models.n_params(models.build("slm_w64" if width == 64 else "slm_net"))
    assert run_eval.alias("slm_w64_ti1") == "slm_net_fpt" and run_eval.alias("slm_w64fp") == "slm_net_fp"
    assert run_eval.alias("slm_ti1") == "slm_ti1"            # probe models keep their own name
