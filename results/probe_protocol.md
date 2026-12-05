# Pre-specified decision rules for accuracy probes (written 2026-12-03 15:27 UTC, before any probe was run)

All decisions use VALIDATION tiles only (8 validation regions, 72 tiles). No test, confirmation or multibeam tile is touched.
Metric: mean, over the 20-condition validation probe (5 geometries x coverages 1/2/5/10 %, R = 64), of the tile-mean RMSE in metres
(`scripts/probe_recipe_eval.py`). Reference R0 = the current main recipe (`runs/main/slm_net_s0.pt`: 8 000 steps, pool 1, width 48).

## Probe A: training recipe
* R1: slm_net, 24 000 steps, training pools 1 + 2 (3 934 tiles, 2.3x), everything else unchanged.
* R2: slm_w64 (graph and FNO width 64 instead of 48), 24 000 steps, pools 1 + 2.
* Rule: if the better of R1/R2 is >= 1.0 % lower than R0, it becomes the main recipe. Then EVERY deep model of the main comparison
  (SLM-Net x 4 seeds; FNO-only, GNN-only, U-Net, ANP x 3 seeds each) is retrained with the same data and number of steps, and every
  evaluation is re-run. Ablations, sim-to-real and block hold-out keep the 8 000-step recipe and are compared within that recipe.
  Otherwise R0 stays.

## Probe B: test-time adaptation (TTA-train)
* Per tile, fine-tune a copy of the network for K steps on a leave-out task built from that tile's own soundings only
  (hold out a random 20 % of the soundings, predict them from the rest), then predict with all soundings.
* K and the learning rate are chosen on validation regions 1-4; the decision is made on validation regions 5-8.
* Rule: adopt (as a documented optional mode, reported next to the plain model) only if >= 1.5 % lower RMSE than no adaptation on
  regions 5-8, and better in at least 15 of 20 conditions.

## Outcomes (recorded 2026-12-03 ~17:05 UTC)
* Probe A (recipe), validation, 20 conditions: R1 (24k steps, both training pools) -1.24 % (better in 20/20); R2 (R1 + width 64,
  16.9 M parameters) -1.42 % (better in 19/20). Rule: adopt the better arm if >= 1.0 % -> **R2 adopted** (`results/probe_recipe.json`).
  Consequence, as pre-specified: every deep model of the main comparison is retrained with the same data and steps
  (`python -m slmnet.run_all --stage v3`). SLM-Net's two component models (FNO-only, GNN-only) are retrained at the adopted width so
  that they remain ablations of the adopted model, and a U-Net with SLM-Net's parameter count (base 96, 17.5 M) is added as a
  capacity control. Ablations, synthetic pre-training and the spatial-block hold-out keep the 8k-step recipe.
* Probe B (test-time adaptation): -0.09 %, better in 14/20 -> not adopted (`results/probe_tta.json`).

## Deviation recorded 2026-12-04 06:20 UTC (made 2026-12-03 ~17:09 UTC, during training, before any final model was evaluated)
* To shorten the training queue, FNO-only and GNN-only were trained with **2 seeds each instead of the 3 planned above**
  (`runs/queue_v3b.log`, 13 jobs). U-Net and ANP kept 3 seeds, SLM-Net 4. A wide U-Net (1 seed) and SLM-Net-FP (4 seeds,
  `results/footprint_protocol.md`) were added. The first test-set evaluation of any final model started 2026-12-04 ~01:40 UTC.
  The paper reports the seed counts per model. This deviation was not recorded at the time; it is recorded here.
