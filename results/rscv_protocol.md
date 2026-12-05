# Pre-specified protocol: real-survey cross-validation (RSCV)

Written 2026-12-03 ~15:40 UTC, BEFORE the RSCV data were downloaded and before any method was run on them.

**Why.** The main benchmark hides synthetic subsets of ETOPO 2022, whose deep-ocean cells are partly predicted from satellite
altimetry, and samples sounding positions from five idealised geometries. RSCV removes both: inputs are REAL survey coverage
(multibeam swaths as they were actually run) and the truth is MEASURED multibeam depth. No altimetry enters inputs or truth.

**Data** (`slmnet/data_rscv.py`). Every curated-test, confirmation and validation tile; GMRT `topo-mask` (multibeam only) resampled
NaN-strict to the tile's 15" lattice; a 64 x 64 lattice cell is *surveyed* if >= 8 of its 16 sub-cells are surveyed (value = mean
surveyed depth). A tile qualifies if 0.5 % <= surveyed fraction <= 12 % and it has >= 20 surveyed cells (the models were trained on
coverages up to 10 %). Fallback fixed in advance: if fewer than 30 test + confirmation tiles qualify, RSCV is reported as a
small-sample secondary analysis, without changing the rules.

**Folds.** The 64 x 64 lattice is cut into 8 x 8 blocks of 8 x 8 cells (about 15 km); blocks are dealt at random (seed = tile index)
to 5 folds. In fold k the surveyed cells outside fold-k blocks are the input soundings (position = cell centre, value = cell
depth) and the surveyed cells inside fold-k blocks are the targets. Folds with fewer than 8 inputs or 0 targets are skipped.
Every method sees exactly the same inputs and targets.

**Methods.** All classical methods of the main benchmark (incl. GMT surface, ordinary/universal kriging and any kriging variant
added before this analysis is run) and every trained model, exactly as used in the main benchmark. No retraining or tuning on
RSCV tiles.

**Metric and endpoint.** Per tile: RMSE over all targets of all folds (metres). Primary endpoint: relative change of the mean tile
RMSE of single-model SLM-Net vs. the best classical method, where "best classical" is the classical method with the lowest mean
RMSE on the VALIDATION-tile RSCV; 95 % CI from a region-clustered bootstrap over test + confirmation regions. Also reported:
the oracle best classical method on the test tiles, every method's mean RMSE, and each set separately.

The result is reported whatever it is.
