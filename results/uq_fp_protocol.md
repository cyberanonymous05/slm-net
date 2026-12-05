# Protocol: uncertainty and survey-line planning on real survey layouts

Written 2026-12-03 ~19:45 UTC, before any evaluation of the final (24k-step) models on the test tiles for this experiment.
Code: `slmnet/run_uq_fp.py`; tables: `slmnet/assets_v3.py::uq_fp_tables`.

## Why
The uncertainty and survey-design experiments of `run_uq_cmp.py` use the five idealised sounding geometries. Real surveys
leave large unsurveyed gaps (85 % of cells of real layouts are more than 10 km from a sounding), which is exactly where an
uncertainty map is needed to decide where to survey next. This experiment repeats the comparison on the real-footprint
geometry and asks the practical question directly: given the existing survey, which next survey line helps most?

## Design (fixed before the test run)
* Tiles: calibration scale fitted on the 72 validation tiles with the validation footprint bank; scored on the 131 curated test
  tiles with the held-out test + confirmation footprint bank (the banks of the accuracy tables). Coverages 0.5, 1, 2, 5 %.
* Predictors: SLM-Net-FP deep ensemble (all trained seeds; the validation-chosen footprint-aware model), SLM-Net deep
  ensemble, ordinary kriging, anisotropic kriging, and the hybrids (SLM-Net-FP mean with either kriging s.d.).
* **Reference kriging** (the classical competitor): the kriging variant with the lower mean RMSE on the real-footprint
  geometry on VALIDATION tiles (`results/eval_fp_classical_val/val_fp.csv`, region means averaged over the five coverages).
  Applied now: ordinary 315.7 m, anisotropic 313.8 m, so the reference is **anisotropic kriging**. Ordinary kriging is
  reported as well.
* Line planning: existing survey = real footprint at 1 % and 2 %; 24 candidate straight lines per tile (random direction,
  within 30 % of the tile width of the centre), each adding 1 % new soundings; policies: random line, space-filling (largest
  summed distance to existing soundings), largest summed kriging s.d. (ordinary, anisotropic), largest summed SLM-Net-FP
  ensemble spread, and an oracle (see Amendment 1).
  After the line is added the area is re-gridded by SLM-Net-FP, ordinary and anisotropic kriging.

## Pre-specified comparisons (reported whatever they show; nothing is decided by them)
All are relative changes of the mean of region means (tiles -> regions, equal region weight; the two base coverages and the
four calibration coverages averaged), with 95 % intervals from 4000 region-bootstrap resamples.
* **C1** CRPS: SLM-Net-FP ensemble vs reference kriging. Also reported: hybrid (SLM-Net-FP mean + reference kriging s.d.)
  vs reference kriging; calibrated 90 % coverage, mean width and rank correlation for every predictor.
* **L1** value of the learned uncertainty for planning: RMSE after the new line, gridded by SLM-Net-FP, line chosen by
  the ensemble spread vs a random line.
* **L2** whole workflow: SLM-Net-FP gridding with the spread-chosen line vs reference-kriging gridding with the line chosen
  by its own kriging s.d.
* **L3** which uncertainty map picks the better line (same gridder, SLM-Net-FP): spread vs reference-kriging s.d.;
  spread vs space-filling.
* Reported only: share of the oracle's improvement over a random line realised by each policy.

## Pipeline check
Before the final models existed, the script was run once on the first 32 validation and 32 test tiles with two old 8k-step
checkpoints (a mixed two-member "ensemble") to check that it runs and that the oracle beats a random line (a check of the
cell-index conventions). Those outputs are a software test, not results, and are not reported.

## Amendment 1 (2026-12-03 ~19:55 UTC, after the pipeline check, before any evaluation of the final models)
The pipeline check showed that the line crossing the largest *current* errors is not the best line: uncertainty-guided
lines gave lower errors, because the error map is noisy and a line through scattered large errors does not cross the
biggest gaps. That "oracle" was therefore no upper bound. It is replaced by a true oracle among the same 24 candidates:
every candidate is added in turn, the area is re-gridded by SLM-Net-FP, and the line giving the lowest RMSE is kept (it
needs the truth; it bounds every policy for the SLM-Net-FP gridder). The other policies and all comparisons are unchanged.
The same check confirmed the cell-index conventions independently: the space-filling and kriging-s.d. lines beat random
lines clearly (a transposed index would make them no better than random).
