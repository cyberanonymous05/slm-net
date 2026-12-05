#!/usr/bin/env bash
# Final evaluation of the deep models with the models actually used in the paper (classical methods do not depend on the
# training and are evaluated once, scripts/reproduce.sh):
#   bash scripts/final_eval.sh runs/main_v3
# Independent evaluations run in parallel on one GPU (about 1-1.5 h on an otherwise idle RTX 3090); the runtime benchmark
# runs alone at the end because it measures wall-clock time.
set -uo pipefail
cd "$(dirname "$0")/.."
RUNS=${1:-runs/main_v3}
log() { echo "[$(date +%H:%M:%S)] $*"; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/logs results/_superseded
# retrained models replace the old ones everywhere; old network results are kept outside the results/eval_* glob
for d in results/eval_nets results/eval_nets_confirm results/eval_nets_fp results/eval_nets_val; do
  [ -d "$d" ] && mv "$d" "results/_superseded/$(basename $d)_$(date +%Y%m%d%H%M)"
done
L=runs/logs/final_eval
log "A: nets on the curated test set (main), resolution and noise"
( python3 -m slmnet.run_eval --runs "$RUNS" --no_classical --exps main,res,noise --out results/eval_nets > ${L}_A.log 2>&1 ) &
log "B: nets on the multibeam held-out and random-ocean confirmation sets"
( python3 -m slmnet.run_eval --runs "$RUNS" --no_classical --exps gmrt,confirm --out results/eval_nets > ${L}_B.log 2>&1 ) &
log "C: real-footprint geometry: validation (for the validation-based choice of the footprint-aware model), then the test sets"
( python3 -m slmnet.run_eval --runs "$RUNS" --no_classical --no_tta --exps val_fp --out results/eval_nets_val > ${L}_C.log 2>&1 && \
  python3 -m slmnet.fp_choice >> ${L}_C.log 2>&1 && \
  python3 -m slmnet.run_eval --runs "$RUNS" --no_classical --no_tta --exps main_fp,confirm_fp,gmrt_fp --out results/eval_nets_fp >> ${L}_C.log 2>&1 ) &
log "D: real-survey cross-validation"
( SLM_POOL=4 python3 -m slmnet.run_rscv --runs "$RUNS" --out results/rscv > ${L}_D.log 2>&1 ) &
log "E: uncertainty and survey design (deep ensemble vs kriging s.d. vs hybrid)"
UQ=""; [ -d runs/uq ] && UQ="--uq_runs runs/uq"
( SLM_POOL=4 python3 -m slmnet.run_uq_cmp --runs "$RUNS" --out results/uq_cmp $UQ > ${L}_E.log 2>&1 ) &
log "F: wavelength decomposition, error vs distance, real-survey case figure, 4x4-degree regional demonstration"
( python3 -m slmnet.run_spectra --runs "$RUNS" --out results/spectra > ${L}_F.log 2>&1 ; \
  SLM_POOL=4 python3 -m slmnet.run_distance --runs "$RUNS" --out results/distance >> ${L}_F.log 2>&1 ; \
  python3 -m slmnet.fig_case --runs "$RUNS" >> ${L}_F.log 2>&1 ; \
  SLM_POOL=3 python3 -m slmnet.run_regional --runs "$RUNS" --region mar_north --cov 0.02 --out results/regional >> ${L}_F.log 2>&1 ) &
log "G: uncertainty and survey-line planning on real survey layouts (results/uq_fp_protocol.md)"
( SLM_POOL=3 python3 -m slmnet.run_uq_fp --runs "$RUNS" --out results/uq_fp > ${L}_G.log 2>&1 ) &
wait
for g in A B C D E F G; do
  if grep -q -E "Traceback|Error" ${L}_$g.log; then log "group $g FAILED (see ${L}_$g.log)"; else log "group $g ok"; fi
done
log "runtime benchmark (alone on the GPU)"
python3 -m slmnet.bench_runtime > ${L}_runtime.log 2>&1 || log "runtime benchmark FAILED"
log "figures, tables, numbers"
python3 -m slmnet.make_assets > ${L}_assets.log 2>&1
grep -E "^\[skip" ${L}_assets.log
log "done"
