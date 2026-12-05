# Regional demonstration: design (fixed before the final run)

Written 2026-12-03 ~20:10 UTC. Design chosen ~19:50 UTC, before the script was first run. Code: `slmnet/run_regional.py`;
figure and numbers: `slmnet/assets_v3.py::regional_assets`.

* **Purpose.** Show the large-area procedure of the gridding tool (half-overlapping 256-cell windows blended with a sin^2
  taper, `slmnet/predict.py::grid_windowed`) on a whole 4 x 4 degree window with a REAL survey layout, and compare it with
  how large areas are usually gridded. One region and one sounding draw: a demonstration, not a statistical test (the
  statistics are in the benchmark tables).
* **Region.** `mar_north` (Mid-Atlantic Ridge near 30-34 N, 44-40 W): a curated TEST region (never used for training or
  model selection), chosen for its ridge / transform / abyssal-hill morphology and its substantial multibeam coverage.
* **Soundings.** GMRT multibeam-surveyed cells of the window's 1.84-km lattice (>= 8 of 16 sub-cells, as in the real-survey
  cross-validation); 2 % of all lattice cells (the middle of the benchmark's coverage range) drawn inside them, seed 0;
  depths read from ETOPO 2022 (the benchmark's truth).
* **Methods.** SLM-Net-FP and SLM-Net (ensembles of all trained seeds), ordinary and anisotropic kriging, all in the same
  blended windows; GMT surface (tension 0.25) in one pass over the whole window.
* **Reported.** RMSE over the window, near (< 5 km) and far (> 20 km) from a sounding, wall-clock time.

## Pipeline check (before the final models existed; not a result)
With a single old 8k-step footprint-trained model, an earlier version of the blending (windows with < 20 soundings were
skipped, which left seams) gave RMSE 290 m (SLM-Net) vs 285 m (anisotropic kriging), 288 m (ordinary kriging) and 288 m
(GMT surface). Recorded here for transparency. The blending was then changed for every windowed method alike: a window with
fewer than 20 soundings is predicted from a 2x (4x, ...) wider window centred on it, so no area is left empty and there are
no seams (`tests/test_windowed.py`). Region, coverage, seed and methods are unchanged for the final run.
With the new blending (same old model, same soundings): SLM-Net 287 m, ordinary kriging 287 m, anisotropic kriging 289 m,
GMT surface 292 m; every cell gridded, 5 of 49 windows needed the wider context. Also recorded for transparency only.
