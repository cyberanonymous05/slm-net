#!/usr/bin/env bash
# Revision-3 retraining, run ONLY if the pre-specified recipe probe passes (results/probe_protocol.md, results/probe_recipe.json):
# every deep model of the main comparison is retrained with the adopted recipe (both training pools, 24k steps), same data and
# budget for all models. Ablations, synthetic pre-training and the spatial-block hold-out keep the 8k-step recipe.
#   bash scripts/retrain_v3.sh slm_net      # or slm_w64, whichever the probe adopted
set -euo pipefail
cd "$(dirname "$0")/.."
SLM_NAME=${1:-slm_net}
export SLM_EXTRA2=1 SLM_TILES_CPU=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SLM_MEM_FRAC=${SLM_MEM_FRAC:-0.3}
python -m slmnet.run_all --stage main --steps 24000 --lr 1e-3 --workers ${WORKERS:-3} --out runs/main_v3 --slm_name "$SLM_NAME"
