# Pre-specified protocol: a base surface that does not extrapolate into survey gaps (probe G)

Written 2026-12-03 ~17:30 UTC, BEFORE any tapered base surface was computed and before any model with it was trained.

**What motivated it (disclosed in full).**
1. Interim results of the main-benchmark models (`runs/main`, 8k-step recipe) on the real-footprint geometry of the CURATED TEST
   set (`results/interim_nets_fp`, classical `results/eval_fp_classical`): single-model SLM-Net was worse than the best classical
   method (ordinary / anisotropic kriging) at 0.5-2 % coverage (+2.5 to +7.4 %) and better at 5-10 % (-2.7 to -3.4 %).
2. Validation exploration (`results/explore_val_fp`, 0.5 % coverage only): the IDW-base ablation `slm_idw` 357.6 m, ordinary
   kriging 373.9 m, SLM-Net (thin-plate-spline base) 430.6 m, the spline base alone 778.5 m.
3. Interim error-vs-distance analysis (`results/interim_distance`, curated test, SLM-Net and the spline only): with real
   footprints 85 % of the grid cells are more than 10 km and 50 % more than 40 km from the nearest sounding (idealised
   geometries: 34 % and 3 %); beyond 40 km the spline's RMSE is 1757 m against 778 m for SLM-Net.
Because item 1 is a test-set observation, the test results of every model trained under this protocol are reported whatever
they show, and no decision below uses a test set.

**Hypothesis.** The thin-plate spline grows without bound away from the data (its affine part and r^2 log r kernel), so in the
large gaps of real survey layouts the residual network has to undo a large, unbounded error it rarely saw in training. A base
that equals the spline near the soundings and reverts smoothly to a bounded predictor far from them removes this failure mode
while keeping the spline's advantage near the data.

**Base family.** s = w * TPS + (1 - w) * F, w = exp(-(d / L)^2), d = distance to the nearest sounding in units of the mean
sounding spacing (tile side / sqrt(N)), F in {IDW (k = 12, power 2: the model's existing input channel), the sounding mean},
L in {1, 2, 4, 8}. Eight candidates. Everything in normalised units, as the existing base.

**Step 1 - choose (F, L) without training, on VALIDATION tiles, from the base surfaces alone.**
Conditions: the 25 idealised validation conditions, and the real-footprint geometry on validation tiles (footprints of
validation tiles, 5 coverages x 3 sounding draws), identical sounding sets for every candidate. For every candidate, mean
relative RMSE change versus the plain spline over each group. Rule: among candidates whose idealised mean change is <= +0.5 %,
take the lowest real-footprint mean change; candidates within 0.1 percentage points of it -> the largest L (closest to the
spline). If no candidate qualifies, stop here and report it.

**Step 2 - probe G (A/B against probe F's footprint model F1).** `slm_net` architecture (width 48), the 8k-step recipe of the
main benchmark, seed 0, SLM_FP = 0.25 with the IDENTICAL bank of 636 training footprints used by F1
(`runs/probe_fp/footprints_used.npz`); only the base surface differs -> `runs/probe_taper/`.
Decision on validation data only:
1. Primary: real-footprint geometry on validation tiles (as in probe F: validation footprints, 5 coverages x 3 draws): mean
   relative RMSE change versus F1 <= -1.0 %.
2. Guard: the 25 idealised validation conditions: mean relative RMSE change versus F1 <= +0.5 %.
3. Reported, not used: the same numbers versus F0 (the main-benchmark model) and ordinary kriging; RSCV on validation tiles.

**If adopted.** A footprint-aware model with the tapered base is trained with the final recipe (width 64, 24k steps, both
training pools, the complete bank of training footprints, SLM_FP = 0.25, 2 seeds) and reported on every test set next to
SLM-Net (main model) and SLM-Net-FP (spline base, protocol F). Which of the two footprint-aware models is recommended for real
survey layouts is decided by the mean RMSE of the real-footprint geometry on VALIDATION tiles of the final models, recorded
before their test results are read. **If not adopted**, it is reported as a negative result (`results/negative_results.md`).

The main model (SLM-Net: spline base, idealised geometries) and every headline number of the paper are not affected.

## Step 1 outcome (base surfaces only, validation tiles; computed 17:27-17:29 UTC, `results/probe_taper_base.json`)
Mean relative RMSE change versus the plain spline (idealised / real-footprint): IDW +8.67 / -28.99 %; taper to IDW L = 1
-0.02 / -29.52 %, L = 2 -2.53 / -29.29 %, L = 4 -2.58 / -25.43 %, L = 8 -1.68 / -16.70 %; taper to the mean L = 1 +34.62 /
-19.64 %, L = 2 +9.20 / -22.63 %, L = 4 +0.42 / -22.31 %, L = 8 -1.30 / -16.11 %. Rule applied as written: **taper to IDW,
L = 1** (`slm_ti1` for probe G, `slm_w64_ti1` for the final recipe). Probe G started 17:53 UTC.

## Amendment 1 (2026-12-03 ~18:25 UTC, BEFORE probe G finished and before any probe-G decision metric was computed)
Probe G's training-time validation curve (idealised geometries, NRMSE, the metric logged by every training run) started
better than F1 (0.590 vs 0.618 at 500 steps) but fell behind from 1500 steps on (0.564 vs 0.530 at 4000 steps). A likely
reason: with L = 1 the IDW predictor (with its 'bull's-eye' structure) already enters within one sounding spacing of the data,
where the network cannot undo it; the base-only rule of step 1 measures accuracy, not this. Step 1's runner-up, **L = 2**
(0.23 percentage points behind L = 1 on the real-footprint base error, 2.5 points better on the idealised one), keeps the pure
spline within about one spacing of the soundings. We therefore add ONE more probe, the last of this family:
**Probe G2**: identical to probe G except L = 2 (`slm_ti2`, `runs/probe_taper2/`), started when probe G finishes; the same
decision rule versus F1 (primary <= -1.0 %, guard <= +0.5 %, validation only). If both G and G2 pass, the one with the larger
primary improvement is adopted; if only one passes, that one; if neither, both are reported as negative results and the
footprint-aware model of the paper stays SLM-Net-FP (spline base). No further taper lengths or base variants will be tried.

## Probe G outcome (recorded 2026-12-03 ~18:40 UTC; `results/probe_taper.json` written 18:39 UTC)
Real-footprint geometry, validation tiles, mean RMSE (m) at 0.5 / 1 / 2 / 5 / 10 % coverage: F0 398.7 / 348.0 / 293.6 / 231.2 /
249.1; F1 373.5 / 325.8 / 289.4 / 232.1 / 248.1; G 383.0 / 332.8 / 313.5 / 261.8 / 279.1; ordinary kriging 389.2 / 337.9 /
312.8 / 259.5 / 270.7. Primary (G vs F1): **+7.66 %** (better in 0/5). Guard (idealised, G vs F1): **+8.00 %** (better in 0/25).
RSCV validation tiles (reported only): F0 109.7, F1 108.2, G 109.8 m. **Not adopted.** Although the tapered base alone is ~30 %
better than the spline on real footprints (step 1), the network trained on it is worse than the network trained on the plain
spline with the same footprints: the spline's trend information, which the network learns to correct once it has seen real
footprints, is worth more than a base that does not extrapolate. Probe G2 (amendment 1) runs as pre-specified.

## Probe G2 outcome and final decision (recorded 2026-12-03 ~19:19 UTC; `results/probe_taper2.json` written 19:18 UTC)
Real-footprint geometry, validation tiles, mean RMSE (m) at 0.5 / 1 / 2 / 5 / 10 %: G2 401.1 / 333.6 / 307.1 / 251.7 / 275.2
(F1 373.5 / 325.8 / 289.4 / 232.1 / 248.1). Primary (G2 vs F1): **+7.06 %** (better in 0/5). Guard: **+5.62 %** (better in
0/25). RSCV validation tiles (reported only): G2 108.6 m (F1 108.2). **Not adopted.**
**Final decision of this protocol: neither G nor G2 passes; no tapered-base model is trained with the final recipe; the
footprint-aware model of the paper stays SLM-Net-FP (spline base, protocol F).** Both probes are reported as negative results
(`results/negative_results.md`, item 7).
