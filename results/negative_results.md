# Things tried that did not help (report in the paper; all decisions made on validation tiles only)

1. **Blending SLM-Net with fitted ordinary kriging** (validation, 9 conditions): 50/50 blend +1.2% RMSE, 70/30 blend +0.3% vs SLM-Net alone.
   Kriging carries no information the network lacks; feeding kriging into the network was therefore not pursued.
2. **Metre-weighted training loss** (`slm_net@mw`: per-sample MSE weighted by sounding variance, clamped to [0.1, 10], to optimise
   RMSE in metres): validation RMSE +0.72% worse on average, better in 1 of 20 conditions (val NRMSE 0.5242 vs 0.5199).
   Pre-specified rule: adopt only if >= 1.5% better. Not adopted. (`scripts/probe_mw_eval.py`)
3. **Gradient / spectral loss terms** and **removing the residual connection to the spline base** (ablations): see results/abl.
4. **Plain thin-plate-spline tension variants** (GMT surface): tension 0 overshoots on clustered data (RMSE +40%); tension 0.25 chosen on validation.
5. **Per-tile test-time adaptation** (fine-tune a copy of the network on each tile's own soundings, leave-20 %-out, before
   gridding; `slmnet/tta_train.py`, `scripts/probe_tta.py`, protocol `results/probe_protocol.md`, Probe B). Four settings tuned
   on 4 validation regions (best: all weights, lr 3e-5, 20 steps, -0.16 %), decided on 4 other validation regions over 20
   conditions: mean RMSE change -0.09 %, better in 14/20. Pre-specified rule: adopt only if >= 1.5 % better and better in >= 15/20.
   Not adopted. The network already uses the soundings of a tile as well as a few gradient steps can.
6. **Real-footprint training as the MAIN model's recipe** (probe F, `results/footprint_protocol.md`): on validation tiles it
   improved the real-footprint geometry by 2.8 % (6.3 % at 0.5-1 % coverage) but cost 0.56 % on the idealised geometries
   (pre-specified guard +0.5 %). Not adopted for the main model; reported as the secondary model SLM-Net-FP.
7. **A base surface that does not extrapolate into survey gaps** (probes G and G2, `results/taper_protocol.md`): the spline
   tapered to IDW beyond L sounding spacings. As a base surface alone it is ~30 % better than the spline on real footprints
   (validation, no training), but networks trained on it with the same real footprints were WORSE than the network trained on
   the plain spline: L = 1 +7.7 % on real footprints / +8.0 % on idealised geometries, L = 2 +7.1 % / +5.6 % (validation,
   versus probe F's model). Neither adopted. The spline's extrapolated trend is information the network learns to correct once
   it has seen real footprints; a bounded base removes it.
