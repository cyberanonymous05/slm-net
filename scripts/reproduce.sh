#!/usr/bin/env bash
# Reproduce every number, table and figure of the paper (written to outputs/) (about 14 h on one RTX 3090 + 12 CPU cores; most of it is training).
# Every step skips work that is already done, so the script can be re-run after an interruption.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 0. environment + tests (CPU is enough)
pip install -r requirements.txt
python -m pytest -q tests
# optional baseline: GMT 'surface' -> mamba create -p envs/gmt -c conda-forge gmt ; export SLM_GMT=$PWD/envs/gmt/bin/gmt

# 1. data (needs internet): ETOPO 2022 windows, GMRT multibeam held-out tiles, random-ocean confirmation set,
#    real-survey cross-validation cells and the bank of real survey footprints of TRAINING tiles
python -m slmnet.data_real                 # 53 curated windows (train / val / test)
python -m slmnet.data_real --extra         # random training-only windows, pool 1
python -m slmnet.data_real --extra2        # random training-only windows, pool 2
python -m slmnet.data_gmrt                 # 58 multibeam-measured held-out tiles (GMRT)
python -m slmnet.data_confirm              # random-ocean confirmation set (protocol: results/confirmation_protocol.md)
python -m slmnet.data_rscv                 # real multibeam coverage of held-out tiles (protocol: results/rscv_protocol.md)
python -m slmnet.data_footprints           # real multibeam footprints of training tiles (protocol: results/footprint_protocol.md)

# 2. classical methods on every test set and geometry (CPU + GPU kriging)
CL=nearest,linear,idw,tps,ok,uk,tps_gpu,gmt,ok_aniso
SLM_POOL=8 python -m slmnet.run_eval --only_classical --classical $CL --exps main,res,noise,gmrt,confirm,val --out results/eval_classical
SLM_POOL=8 python -m slmnet.run_eval --only_classical --classical $CL --exps main_fp,confirm_fp,gmrt_fp --out results/eval_fp_classical
SLM_POOL=8 python -m slmnet.run_eval --only_classical --classical $CL --exps val_fp --out results/eval_fp_classical_val

# 3. the 8k-step recipe: original main comparison, ablations, synthetic pre-training (used by the ablation table and the probes)
python -m slmnet.run_all --stage all --steps 8000 --lr 1e-3 --workers 2
python -m slmnet.run_eval --runs runs/abl runs/main --no_classical --no_tta --no_ens --exps main --out results/abl \
  --which slm_net,slm_no_skip,slm_idw,slm_net@nograd,slm_net@nospec,slm_net@nophys,slm_k4,slm_m8,slm_gnn1
python -m slmnet.run_eval --runs runs/s2r_synth --no_classical --no_tta --no_ens --exps main --out results/s2r

# 4. pre-specified probes, decided on validation tiles only (results/probe_protocol.md, results/footprint_protocol.md)
SLM_EXTRA2=1 python -m slmnet.train --name slm_net --seed 0 --steps 24000 --lr 1e-3 --out runs/probe_recipe/r1
SLM_EXTRA2=1 python -m slmnet.train --name slm_w64 --seed 0 --steps 24000 --lr 1e-3 --out runs/probe_recipe/r2
python scripts/probe_recipe_eval.py        # -> results/probe_recipe.json (R2 adopted)
python scripts/probe_tta.py                # -> results/probe_tta.json (not adopted)
SLM_FP=0.25 python -m slmnet.train --name slm_net --seed 0 --steps 8000 --lr 1e-3 --out runs/probe_fp
python scripts/probe_fp_eval.py            # -> results/probe_fp.json (not adopted; reported as a secondary model)

# 5. final training (recipe R2: 24k steps, both training pools; every deep model with the same data and steps)
SLM_EXTRA2=1 SLM_TILES_CPU=1 SLM_MEM_FRAC=0.23 python -m slmnet.run_all --stage v3 --steps 24000 --lr 1e-3 --workers 4 --out runs/main_v3 --lpt

# 6. evaluation of the final models, real-survey cross-validation, uncertainty, wavelength and distance analyses, runtime,
#    figures, tables and numeric macros
bash scripts/final_eval.sh runs/main_v3

