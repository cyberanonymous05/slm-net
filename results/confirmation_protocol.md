# Pre-specified protocol for the random-ocean confirmation set (written BEFORE any model or baseline was run on it)

Written 2026-12-03, before `slmnet.data_confirm` was built. Rationale: the 15 curated test regions were chosen by hand to cover seafloor
types; a random sample of the ocean removes that selection effect and adds statistical power.

* Windows: 120 random 4x4-degree windows (seed 2026), kept only if the window centre is >= 6 degrees from every tile used in training
  (both pools), validation, the curated test set and the multibeam set; at most 5 tiles per window, at most 40 windows.
* Tiles, conditions (5 coverages x 5 geometries, same sensor sampling), metrics and statistics: identical to the curated test set.
* Methods: all eight classical methods (best-of-8 oracle per condition) and every trained model, exactly as trained for the main
  benchmark. No retraining, no tuning, no change of any hyper-parameter after looking at this set.
* Primary endpoint: mean relative RMSE change of single-model SLM-Net vs. the best classical method over the 25 conditions, with a
  region-clustered bootstrap 95% CI.
* The result is reported whatever it is, next to the curated-test and multibeam results, plus a pooled analysis over all three sets.

## Amendment 1 (2026-12-03 15:12 UTC, still before ANY model or baseline was evaluated on this set)
The first draw (120 windows, minimum centre distance 6 degrees) gave only 48 usable tiles in 12 windows, because the ocean that is
far from every training tile is mostly shelf or coast. Changed BEFORE any evaluation: 450 random windows (same seed), minimum centre
distance 5 degrees (window edges still >= 2.5 degrees from every other tile), everything else unchanged. If the result is still
below 20 usable windows it is reported as is.
