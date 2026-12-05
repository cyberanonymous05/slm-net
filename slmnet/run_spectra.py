"""Where does the gain come from? Wavelength decomposition of the gridding error.

For every test tile and condition, the error field (prediction - truth, metres, 64 x 64, mean removed, 2-D Hann window) is
Fourier transformed with the tile's true pixel spacing (1 arc-minute: 1.853 km north-south, 1.853 cos(lat) km east-west) and
its power is binned by wavelength. By Parseval's theorem the binned power adds up to the (windowed) error variance, so the RMSE
difference between two methods can be split into wavelength bands: which scales does SLM-Net get right that kriging misses?

Same tiles and the same sounding sets as the main benchmark (the evaluator's seeds).

    python -m slmnet.run_spectra --runs runs/main --out results/spectra
"""
from __future__ import annotations
import argparse, os, time
import numpy as np, pandas as pd, torch
from . import train, evalkit, models, classical as C
from .run_eval import load_nets

DY_KM = 111.195 / 60.0                                      # one arc-minute of latitude
EDGES_KM = np.array([3.7, 6.0, 10.0, 16.0, 26.0, 42.0, 125.0])          # ~1.6x wide: robust to window leakage
CONDS = ((0.02, "random"), (0.05, "random"), (0.02, "clustered"), (0.05, "transect"), (0.05, "swath"))


def _bins(lat, G=64):
    """Per-tile wavelength-bin index of every FFT coefficient (-1 = outside the bins / DC)."""
    dx = DY_KM * np.cos(np.deg2rad(lat))
    kx = np.fft.fftfreq(G, d=dx); ky = np.fft.fftfreq(G, d=DY_KM)
    k = np.sqrt(kx[None, :] ** 2 + ky[:, None] ** 2)
    with np.errstate(divide="ignore"):
        lam = np.where(k > 0, 1.0 / k, np.inf)
    b = np.digitize(lam, EDGES_KM) - 1
    b[(lam < EDGES_KM[0]) | (lam >= EDGES_KM[-1])] = -1
    return b


def band_power(err, lat):
    """err (B,G,G) numpy metres -> (B, n_bins) error power per wavelength bin (m^2; bins sum to the windowed variance)."""
    B, G, _ = err.shape
    w = np.outer(np.hanning(G), np.hanning(G)); w /= np.sqrt((w ** 2).mean())
    e = (err - err.mean(axis=(1, 2), keepdims=True)) * w
    P = np.abs(np.fft.fft2(e)) ** 2 / G ** 4                   # sum over all coefficients = mean(e^2)
    out = np.zeros((B, len(EDGES_KM) - 1))
    for i in range(B):
        b = _bins(float(lat[i]), G)
        for j in range(len(EDGES_KM) - 1):
            out[i, j] = P[i][b == j].sum()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs/main"]); ap.add_argument("--out", default="results/spectra")
    ap.add_argument("--nets", default="slm_net,unet,fno_only"); ap.add_argument("--classical", default="ok,gmt,tps_gpu,ok_aniso")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.environ.get("SLM_MEM_FRAC"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["SLM_MEM_FRAC"]))
    data = train.load_split("cuda", train_device="cpu")
    split = data["test"]; ev = evalkit.Evaluator(split)
    nets = load_nets(a.runs)
    meths = []
    for c in [x for x in a.classical.split(",") if x]:
        if c == "tps_gpu":
            meths.append(("tps_gpu", 0, lambda sb, R: models.tps_grid(sb.pos, sb.vn, R) * sb.sd[:, :, None, None] + sb.mu[:, :, None, None]))
        else:
            meths.append((c, 0, C.Classical(c)))
    for n in [x for x in a.nets.split(",") if x]:
        for seed, net in nets.get(n, []):
            meths.append((n, seed, evalkit.net_fn(net)))
    rows = []
    for cov, st in CONDS:
        t0 = time.time()
        for label, seed, fn in meths:
            a0 = 0
            for sb, tgt, lat in ev.chunks(cov, st, 64):
                with torch.no_grad():
                    p = fn(sb, 64).float()
                err = (p - tgt)[:, 0].cpu().numpy().astype(np.float64)
                bp = band_power(err, lat.cpu().numpy() if torch.is_tensor(lat) else np.asarray(lat))
                mse = (err ** 2).mean(axis=(1, 2))
                for i in range(len(err)):
                    t = a0 + i
                    r = dict(method=label, seed=seed, cov=cov, strategy=st, tile=t, region=split["meta"][t]["region"], mse=float(mse[i]))
                    r.update({f"b{j}": float(bp[i, j]) for j in range(bp.shape[1])})
                    rows.append(r)
                a0 += len(err)
        print(f"[spectra] {cov} {st} done ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{a.out}/band_power_per_tile.csv", index=False)
    pd.DataFrame(dict(lo_km=EDGES_KM[:-1], hi_km=EDGES_KM[1:])).to_csv(f"{a.out}/bands.csv", index=False)
    print("[spectra] wrote", f"{a.out}/band_power_per_tile.csv", flush=True)


if __name__ == "__main__":
    main()
