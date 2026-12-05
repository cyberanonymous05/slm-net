"""Grid your own soundings with SLM-Net (command line and Python API).

    python -m slmnet.predict soundings.csv --ckpt runs/main/slm_net_s0.pt runs/main/slm_net_s1.pt --res 256 --out grid.nc

`soundings.csv` has three columns `lon,lat,depth` (header optional). Depths are metres, positive down; if most values are
negative they are treated as elevations (negative below sea level) and flipped. Several checkpoints give an ensemble:
the output then also contains the ensemble spread (`depth_std`, metres; standard deviation over members, ddof = 1) as a
data-dependent uncertainty indicator. Raw ensemble spreads are far too narrow (paper, uncertainty section);
`--conformal_scale S` adds `depth_hw90 = S * depth_std`, the half-width of an approximate 90 % interval. Factors S estimated on
the validation tiles are listed in `results/conformal_scales.csv` (4-member ensembles without test-time augmentation, 64-cell
grids of about 1.86 km cells); use `--no_tta` with them. On other grids or data the intervals are approximate.

The model was trained on tiles of 256 x 256 cells of 15 arc-seconds (about 1.07 degrees, 118 km north-south). An area
up to about 1.3 tiles across is gridded in one frame (mapped to a padded square). A larger area is gridded automatically
in overlapping 256-cell windows on the 15-arc-second lattice (as in training) that are blended with a smooth taper
(`--windowed` forces this mode for any area); the output is then a regular 15-arc-second longitude/latitude grid.
"""
from __future__ import annotations
import argparse, sys, warnings
import numpy as np, torch
from . import core, models, evalkit

M_PER_DEG_LAT = 110_574.0
M_PER_DEG_LON_EQ = 111_320.0


def load_soundings(path: str):
    a = np.genfromtxt(path, delimiter=",", comments="#", dtype=float)
    if a.ndim == 1:
        a = a[None]
    if np.isnan(a[0]).any():                                    # header row
        a = a[1:]
    a = a[np.isfinite(a).all(1)]
    return a[:, 0], a[:, 1], a[:, 2]


def to_unit_square(lon, lat, pad=0.05, extent=None):
    """Local equirectangular projection; returns (pos in [0,1]^2 with y pointing south, dict describing the frame)."""
    lon0, lat0 = (lon.min() + lon.max()) / 2, (lat.min() + lat.max()) / 2
    kx = M_PER_DEG_LON_EQ * np.cos(np.radians(lat0))
    x, y = (lon - lon0) * kx, (lat - lat0) * M_PER_DEG_LAT
    if extent is None:
        side = max(np.ptp(x), np.ptp(y)) * (1 + 2 * pad)
        cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    else:                                                         # (west, east, south, north) in degrees
        w, e, s, n = extent
        side = max((e - w) * kx, (n - s) * M_PER_DEG_LAT)
        cx, cy = ((w + e) / 2 - lon0) * kx, ((s + n) / 2 - lat0) * M_PER_DEG_LAT
    px, py = (x - cx) / side + 0.5, 0.5 - (y - cy) / side         # row 0 = north
    frame = dict(lon0=lon0, lat0=lat0, kx=kx, cx=cx, cy=cy, side=side)
    return np.stack([px, py], 1), frame


def grid_coords_lonlat(frame, R):
    """Cell-centre lon/lat (R, R) of the output grid (row 0 = north)."""
    u = (np.arange(R) + 0.5) / R
    X, Yr = np.meshgrid(u, u)
    x = (X - 0.5) * frame["side"] + frame["cx"]
    y = (0.5 - Yr) * frame["side"] + frame["cy"]
    return frame["lon0"] + x / frame["kx"], frame["lat0"] + y / M_PER_DEG_LAT


WIN = 256                         # window side in 15" cells = the training tile
CELL_DEG = 15.0 / 3600.0


def window_origins(n, win=WIN, stride=WIN // 2):
    """Origins of windows of `win` cells covering n cells with the given stride (the last window ends at the edge)."""
    if n <= win:
        return [0]
    o = list(range(0, n - win, stride))
    return o + [n - win]


def taper(win=WIN, first_y=False, last_y=False, first_x=False, last_x=False):
    """Separable sin^2 blending weight, zero on the window's first row / column, flat (= 1) on a side that lies on the outer
    edge of the area. With half-overlapping windows the weights of neighbours sum to one."""
    def t1(first, last):
        t = np.sin(np.pi * np.arange(win) / win) ** 2
        if first:
            t[: win // 2] = 1.0
        if last:
            t[win // 2:] = 1.0
        return t
    return np.outer(t1(first_y, last_y), t1(first_x, last_x))


def _window_prediction(cx, cy, val, oy, ox, win, fns, device, min_pts, max_side):
    """Ensemble predictions (S, win, win) for the window at (oy, ox). A window with fewer than `min_pts` soundings is
    predicted from a larger window centred on it (2x, 4x, ... wider, at the same cell size) and cropped back, so data gaps
    are filled from the nearest soundings instead of being left empty. Returns (predictions or None, zoom factor)."""
    zoom = 1
    while True:
        side = win * zoom
        y0, x0 = oy + (win - side) / 2, ox + (win - side) / 2
        sel = (cx >= x0) & (cx < x0 + side) & (cy >= y0) & (cy < y0 + side)
        if sel.sum() >= min_pts:
            break
        if side >= max_side:
            return None, zoom
        zoom *= 2
    pos = np.stack([(cx[sel] - x0) / side, (cy[sel] - y0) / side], 1)
    sb = core.SensorBatch(torch.tensor(pos, dtype=torch.float32, device=device)[None],
                          torch.tensor(val[sel], dtype=torch.float32, device=device)[None])
    P = np.stack([f(sb, side)[0, 0].float().cpu().numpy() for f in fns]).astype(np.float64)
    o = (side - win) // 2
    return P[:, o:o + win, o:o + win], zoom


@torch.no_grad()
def grid_windowed(cx, cy, val, shape, fns, win=WIN, stride=None, min_pts=20, device=None):
    """Grid soundings over an area larger than one training tile by blending overlapping windows.
    cx, cy: sounding positions in output-grid cell units (column, row; row 0 = north; cell centres at i + 0.5); val: metres;
    shape: (ny, nx); fns: gridders fn(sb, R) -> (1, 1, R, R) metres, one per ensemble member (any gridder works, e.g. kriging).
    Windows of win x win cells, half-overlapping, blended with a sin^2 taper (weights sum to one). A window holding fewer than
    `min_pts` soundings is predicted from a 2x (4x, ...) wider window centred on it. Returns (mean, ensemble spread or None,
    info) with info = dict(windows=..., zoomed=... windows that needed a wider context)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cx, cy, val = (np.asarray(a, float) for a in (cx, cy, val))
    keep = np.isfinite(cx) & np.isfinite(cy) & np.isfinite(val)
    cx, cy, val = cx[keep], cy[keep], val[keep]
    ny, nx = shape
    acc, acc2, wsum = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    info = dict(windows=0, zoomed=0, empty=0)
    oys, oxs = window_origins(ny, win, stride or win // 2), window_origins(nx, win, stride or win // 2)
    for oy in oys:
        for ox in oxs:
            P, zoom = _window_prediction(cx, cy, val, oy, ox, win, fns, device, min_pts, 4 * max(ny, nx, win))
            if P is None:
                info["empty"] += 1
                continue
            info["windows"] += 1; info["zoomed"] += int(zoom > 1)
            h, w = min(win, ny - oy), min(win, nx - ox)
            Wt = taper(win, oy == oys[0], oy == oys[-1], ox == oxs[0], ox == oxs[-1])[:h, :w]
            acc[oy:oy + h, ox:ox + w] += Wt * P.mean(0)[:h, :w]
            if len(P) > 1:
                acc2[oy:oy + h, ox:ox + w] += Wt * P.var(0, ddof=1)[:h, :w]
            wsum[oy:oy + h, ox:ox + w] += Wt
    cover = wsum > 0
    mean = np.where(cover, acc / np.where(cover, wsum, 1), np.nan)
    spread = np.where(cover, np.sqrt(acc2 / np.where(cover, wsum, 1)), np.nan) if len(fns) > 1 else None
    return mean, spread, info


def load_models(ckpts, device):
    nets = []
    for c in ckpts:
        ck = torch.load(c, map_location=device)
        net = models.build(ck["name"]).to(device); net.load_state_dict(ck["ema"]); net.eval()
        nets.append(net)
    return nets


@torch.no_grad()
def grid_soundings(lon, lat, depth, ckpts, res=256, tta=True, extent=None, device=None):
    """Returns dict(depth, depth_std (or None), lon, lat, frame). depth in metres positive down, shape (res, res)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    depth = np.asarray(depth, float)
    if np.median(depth) < 0:
        depth = -depth                                            # elevations -> depths
    pos, frame = to_unit_square(np.asarray(lon, float), np.asarray(lat, float), extent=extent)
    side_km = frame["side"] / 1000
    if not 40 <= side_km <= 250:
        warnings.warn(f"area side {side_km:.0f} km is outside the 40-250 km range used in training; "
                      "consider gridding in overlapping windows", stacklevel=2)
    if len(depth) < 20:
        warnings.warn("fewer than 20 soundings: results will be unreliable", stacklevel=2)
    sb = core.SensorBatch(torch.tensor(pos, dtype=torch.float32, device=device)[None], torch.tensor(depth, dtype=torch.float32, device=device)[None])
    preds = []
    for net in load_models(ckpts, device):
        f = evalkit.net_fn(net)
        preds.append((evalkit.tta_fn(f) if tta else f)(sb, res)[0, 0].cpu().numpy())
    P = np.stack(preds)
    lons, lats = grid_coords_lonlat(frame, res)
    return dict(depth=P.mean(0), depth_std=P.std(0, ddof=1) if len(P) > 1 else None, lon=lons, lat=lats, frame=frame)


@torch.no_grad()
def grid_soundings_windowed(lon, lat, depth, ckpts, tta=False, extent=None, device=None, pad_deg=0.02):
    """Large areas: a regular 15-arc-second grid over `extent` (west, east, south, north; default: sounding extent plus a
    small margin), gridded in blended 256-cell windows. Returns the same dict as grid_soundings (lon / lat are 2-D)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    lon, lat, depth = (np.asarray(a, float) for a in (lon, lat, depth))
    if np.median(depth) < 0:
        depth = -depth
    w, e, s, n = extent or (lon.min() - pad_deg, lon.max() + pad_deg, lat.min() - pad_deg, lat.max() + pad_deg)
    nx, ny = int(np.ceil((e - w) / CELL_DEG)), int(np.ceil((n - s) / CELL_DEG))
    cx, cy = (lon - w) / CELL_DEG, (n - lat) / CELL_DEG
    inside = (cx >= 0) & (cx < nx) & (cy >= 0) & (cy < ny)
    fns = []
    for net in load_models(ckpts, device):
        f = evalkit.net_fn(net)
        fns.append(evalkit.tta_fn(f) if tta else f)
    mean, spread, info = grid_windowed(cx[inside], cy[inside], depth[inside], (ny, nx), fns, device=device)
    lons, lats = np.meshgrid(w + (np.arange(nx) + 0.5) * CELL_DEG, n - (np.arange(ny) + 0.5) * CELL_DEG)
    frame = dict(west=w, east=e, south=s, north=n, side=max(e - w, n - s) * 111_195.0, **info)
    return dict(depth=mean, depth_std=spread, lon=lons, lat=lats, frame=frame)


def save_netcdf(out, res):
    import netCDF4
    with netCDF4.Dataset(out, "w") as ds:
        ds.createDimension("y", res["depth"].shape[0]); ds.createDimension("x", res["depth"].shape[1])
        for k, unit, long in (("lon", "degrees_east", "cell-centre longitude"), ("lat", "degrees_north", "cell-centre latitude")):
            v = ds.createVariable(k, "f8", ("y", "x")); v[:] = res[k]; v.units = unit; v.long_name = long
        v = ds.createVariable("depth", "f4", ("y", "x"), zlib=True, fill_value=np.float32(np.nan)); v[:] = res["depth"]; v.units = "m"; v.long_name = "depth below sea level (positive down), SLM-Net"
        if res["depth_std"] is not None:
            v = ds.createVariable("depth_std", "f4", ("y", "x"), zlib=True); v[:] = res["depth_std"]; v.units = "m"; v.long_name = "ensemble standard deviation (uncalibrated)"
        if res.get("depth_hw90") is not None:
            v = ds.createVariable("depth_hw90", "f4", ("y", "x"), zlib=True); v[:] = res["depth_hw90"]; v.units = "m"
            v.long_name = f"half-width of an approximate 90% interval (conformal scale {res['conformal_scale']:g} x ensemble standard deviation)"
        ds.comment = "Row 0 is the northern edge. Produced by slmnet.predict."


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv"); ap.add_argument("--ckpt", nargs="+", required=True); ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--out", default="grid.nc"); ap.add_argument("--no_tta", action="store_true")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("WEST", "EAST", "SOUTH", "NORTH"), help="output area in degrees (default: sounding extent + 5%)")
    ap.add_argument("--windowed", action="store_true", help="grid in blended 256-cell windows on a 15-arcsec lattice (automatic for large areas)")
    ap.add_argument("--conformal_scale", type=float, default=None, help="multiply the ensemble spread by this factor to write "
                    "depth_hw90, the half-width of an approximate 90%% interval (factors: results/conformal_scales.csv)")
    a = ap.parse_args(argv)
    if a.conformal_scale is not None and len(a.ckpt) < 2:
        ap.error("--conformal_scale needs an ensemble (two or more --ckpt files)")
    lon, lat, dep = load_soundings(a.csv)
    w, e, s, n = a.bbox or (lon.min(), lon.max(), lat.min(), lat.max())
    big = max(e - w, n - s) > 1.3 * WIN * CELL_DEG
    if a.windowed or big:
        if big and not a.windowed:
            print(f"area {e - w:.2f} x {n - s:.2f} degrees is larger than about 1.3 training tiles: gridding in blended windows "
                  "on a 15-arcsec lattice (--res is ignored)")
        res = grid_soundings_windowed(lon, lat, dep, a.ckpt, tta=not a.no_tta, extent=a.bbox)
    else:
        res = grid_soundings(lon, lat, dep, a.ckpt, a.res, tta=not a.no_tta, extent=a.bbox)
    if a.conformal_scale is not None:
        res["depth_hw90"], res["conformal_scale"] = a.conformal_scale * res["depth_std"], a.conformal_scale
    if a.out.endswith(".npy"):
        np.save(a.out, res["depth"])
    else:
        save_netcdf(a.out, res)
    R = res["depth"].shape
    print(f"{len(dep)} soundings -> {R[0]}x{R[1]} grid, {res['frame']['side']/1000:.0f} km wide, "
          f"depth {np.nanmin(res['depth']):.0f}..{np.nanmax(res['depth']):.0f} m" + (f", mean spread {np.nanmean(res['depth_std']):.1f} m" if res["depth_std"] is not None else "") + f" -> {a.out}")


if __name__ == "__main__":
    main()
