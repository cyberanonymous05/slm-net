# Protocol: GMT surface tension for real survey layouts (written before any test-set evaluation of a re-tuned GMT)

Written 2026-12-04 ~06:03 UTC, AFTER the final evaluation (so the real-footprint results of GMT surface with tension 0.25 on
the test sets are known: it is 39-49 % worse than SLM-Net there) and BEFORE any other tension was run on any test tile.

**Why.** The GMT surface tension (0.25) was chosen on validation tiles with the five idealised geometries
(`scripts/tune_gmt.py`). On real multibeam footprints half of the cells are more than 40 km from a sounding, and a spline
with low tension overshoots there (error-vs-distance table: 2109 m beyond 40 km against 745-770 m for kriging and SLM-Net).
In practice the tension is chosen for the data at hand. To keep GMT surface a fair baseline on real survey layouts, its
tension is re-tuned for that layout type, on validation data only.

**Tuning (validation only).** Real-footprint geometry on the 72 validation tiles with the validation footprint bank, the
five coverages, the same seeded sounding sets as every other method (`run_eval --exps val_fp`). Candidates: tension 0.25
(existing results), 0.35, 0.5, 0.75 and 1.0. Criterion: the mean over the five coverages of the region-mean RMSE (the rule
used to choose the reference kriging in `uq_fp_protocol.md`). Ties within 0.5 % go to the tension closer to 0.25.

**Use.** The chosen tension is added as one more classical method, "GMT surface (tension tuned on real layouts)", for the
real-footprint geometry on all three test sets. It enters both classical reference pools (the method selected on
validation in each condition, and the test-set oracle) and replaces tension 0.25 in the "vs. GMT" columns of the
real-footprint tables. Tension 0.25 stays in the tables for transparency. Nothing else changes; idealised geometries keep
tension 0.25 (tuned for them). If 0.25 remains the best tension on validation footprints, nothing is added and this is
reported. The real-survey cross-validation keeps its pre-specified method set (`rscv_protocol.md`); the tuned GMT is
reported there as an additional row only.

## Outcome (recorded 2026-12-04 ~06:06 UTC, validation only; `results/tune_gmt_fp/val_fp.csv`)
Mean over the five coverages of the region-mean RMSE on validation real-footprint layouts: tension 0.25 547.2 m, 0.35 548.0 m,
0.5 552.0 m, 0.75 557.5 m, 1.0 561.3 m (ordinary kriging 315.7 m, anisotropic kriging 313.8 m). **Tension 0.25 stays the best**;
higher tension does not remove the large errors far from the soundings (at 0.5 % coverage every tension gives 1069-1080 m,
kriging 374 m). As pre-specified, nothing is added. The large errors of GMT surface on real layouts are therefore not an
artefact of a tension tuned for the idealised geometries: they come from extrapolation across large unsurveyed areas
(error-vs-distance table), which is why spline grids are normally masked away from the data. No test tile was evaluated with
any tension other than 0.25.
