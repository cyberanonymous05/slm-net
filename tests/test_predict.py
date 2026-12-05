import os, sys, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from slmnet import models, predict


def _ckpt(tmp_path, seed):
    torch.manual_seed(seed)
    net = models.build("slm_small")
    p = str(tmp_path / f"c{seed}.pt"); torch.save(dict(name="slm_small", seed=seed, ema=net.state_dict()), p); return p


def _soundings(n=120, seed=0):
    rng = np.random.RandomState(seed)
    lon = 150 + rng.rand(n) * 0.9; lat = -20 + rng.rand(n) * 0.9
    depth = 2500 + 300 * np.sin(6 * (lon - 150)) + 200 * np.cos(5 * (lat + 20))
    return lon, lat, depth


def test_projection_roundtrip():
    lon, lat, _ = _soundings()
    pos, fr = predict.to_unit_square(lon, lat)
    assert pos.min() >= 0 and pos.max() <= 1
    Lo, La = predict.grid_coords_lonlat(fr, 64)                    # grid corners bracket the soundings
    assert Lo.min() < lon.min() and Lo.max() > lon.max() and La.min() < lat.min() and La.max() > lat.max()
    assert La[0, 0] > La[-1, 0]                                    # row 0 is north


def test_grid_and_ensemble(tmp_path):
    lon, lat, d = _soundings()
    res = predict.grid_soundings(lon, lat, d, [_ckpt(tmp_path, 0), _ckpt(tmp_path, 1)], res=48, tta=False, device="cpu")
    assert res["depth"].shape == (48, 48) and np.isfinite(res["depth"]).all()
    assert res["depth_std"] is not None and (res["depth_std"] >= 0).all()
    # elevations (negative) are flipped to depths
    res2 = predict.grid_soundings(lon, lat, -d, [_ckpt(tmp_path, 0)], res=48, tta=False, device="cpu")
    assert res2["depth"].mean() > 0


def test_cli_netcdf(tmp_path):
    lon, lat, d = _soundings(); csv = tmp_path / "s.csv"
    np.savetxt(csv, np.c_[lon, lat, d], delimiter=",", header="lon,lat,depth", comments="")
    out = str(tmp_path / "g.nc")
    predict.main([str(csv), "--ckpt", _ckpt(tmp_path, 0), "--res", "32", "--out", out, "--no_tta"])
    import netCDF4
    with netCDF4.Dataset(out) as ds:
        assert ds["depth"].shape == (32, 32) and ds["lon"].shape == (32, 32)


def test_cli_conformal_interval(tmp_path):
    lon, lat, d = _soundings(); csv = tmp_path / "s.csv"
    np.savetxt(csv, np.c_[lon, lat, d], delimiter=",", header="lon,lat,depth", comments="")
    out = str(tmp_path / "g.nc")
    predict.main([str(csv), "--ckpt", _ckpt(tmp_path, 0), _ckpt(tmp_path, 1), "--res", "32", "--out", out, "--no_tta",
                  "--conformal_scale", "30"])
    import netCDF4
    with netCDF4.Dataset(out) as ds:
        sd, hw = np.asarray(ds["depth_std"][:]), np.asarray(ds["depth_hw90"][:])
    assert np.allclose(hw, 30 * sd, rtol=1e-5) and (hw >= 0).all()
