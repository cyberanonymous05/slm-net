# Pre-specified protocol: training on real survey footprints (probe F)

Written 2026-12-03 ~16:20 UTC, AFTER the first real-survey cross-validation (RSCV, `results/rscv/rscv_interim.csv`) was run with
the models of the main benchmark and BEFORE any model was trained or evaluated with real-footprint sampling.

**What RSCV showed.** On real multibeam survey layouts with measured truth, single-model SLM-Net was 2.8 % better than the
validation-selected classical method (anisotropic ordinary kriging), 95 % CI [-8.5, +2.7] %, i.e. not significant; per tile it
was close to a tie (better on 39 of 71 tiles). The main benchmark samples sounding positions from five idealised geometries only.

**Hypothesis.** Part of the gap is a sampling-geometry domain gap: real multibeam footprints (long, wide, irregular swaths with
large empty areas) are not represented by the idealised samplers.

**Intervention.** `SLM_FP=0.25`: 25 % of training batches take their sounding positions from real multibeam footprints of
TRAINING tiles (`slmnet/data_footprints.py`; GMRT multibeam-only layer aggregated exactly as for RSCV; a footprint with
n..1.3 n surveyed cells is drawn for a batch of n soundings, randomly rotated by a multiple of 90 degrees / flipped, and thinned
to n cells). Values always come from the ETOPO training tile. No validation, test, confirmation or multibeam-test tile
contributes a footprint. The five idealised geometries share the other 75 % in their usual proportions.

**Probe.** `slm_net`, seed 0, the 8k-step recipe of the main benchmark (same data, steps, learning rate, batch size, loss) with
`SLM_FP=0.25` only -> `runs/probe_fp/`. Reference: `runs/main/slm_net_s0.pt`. A clean A/B: only the sampler differs.

**Decision, on validation data only.**
1. Primary: *real-footprint geometry on validation tiles* - every validation tile (ETOPO truth on the full grid) with sounding
   positions drawn from real footprints of the qualifying VALIDATION RSCV tiles (held-out geometry), at the five coverages
   (footprints with n..1.3 n cells, thinned to n, seeded). Adopt only if the mean relative RMSE change is <= -1.0 %.
2. Guard: the 25 idealised validation conditions: mean relative RMSE change must be <= +0.5 %.
3. Reported, not used for the decision: RSCV on the validation tiles.

If adopted, every deep model of the main comparison is retrained with the same sampler mix (fairness: same data, same budget);
the real-footprint geometry (footprints of held-out test / confirmation tiles) is added to the test benchmark as a sixth
geometry for every method; RSCV is re-run with the retrained models, and both the original (pre-specified) RSCV result and the
result of the retrained models are reported. If not adopted, this is reported as a negative result.

## Amendment 1 (2026-12-03 ~16:30 UTC, before ANY method was evaluated on the real-footprint geometry of a test set)
The real-footprint geometry on the test sets (curated test, random-ocean confirmation, multibeam held-out; footprints of
held-out test + confirmation tiles, 5 coverages) is added to the benchmark for EVERY method regardless of the probe decision:
it tests realistic survey layouts with full-grid truth on many more tiles than RSCV, which is valuable whatever the probe shows.
The probe was started with the first 636 footprints of the (randomly ordered) training-tile bank, the bank download being still
in progress (`runs/probe_fp/footprints_used.npz`); any retraining uses the complete bank.

## Outcome (recorded 2026-12-03 ~17:05 UTC, `results/probe_fp.json`)
Primary (real-footprint geometry, validation): -2.83 % (better in 4/5 coverages; -6.3 % at 0.5 % and 1 % coverage).
Guard (idealised geometries, validation): +0.56 % (limit +0.5 %). RSCV validation tiles (not used for the decision): -1.3 %.
**Not adopted** (the guard failed by 0.06 percentage points). The main model is therefore trained on the idealised geometries
only. Because realistic survey layouts matter to users, a footprint-trained variant of the adopted model (`slm_w64fp`, reported
as "SLM-Net-FP", 2 seeds, same recipe plus SLM_FP=0.25 with the complete bank of 2039 training footprints) is trained and
reported on every test set as a clearly labelled SECONDARY model; it is not used for any headline number.

## Amendment 2 (2026-12-03 ~19:35 UTC, before any test-set evaluation of SLM-Net-FP)
Two more seeds of SLM-Net-FP (4 in total, as for SLM-Net) so that its deep ensemble can be evaluated as an uncertainty estimate
and for survey design on real survey layouts (with 2 members an ensemble spread is not a usable uncertainty). No other change.
