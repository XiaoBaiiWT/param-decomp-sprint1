#!/usr/bin/env bash
# Usage, from the repo root: bash jack/train_and_score.sh <arm> [training module]   (arm: T1_seed0, T1_seed1, T2a, T2b, T2c, T5, T5b; module default jack.run_multilevel_ppgd)
set -euo pipefail
arm=$1
source .venv/bin/activate
python -m "${2:-jack.run_multilevel_ppgd}" "jack/configs/ss2L_full_${arm}.yaml" > "jack/outputs/full_${arm}.log" 2>&1
run_id=$(grep -m1 -o "Run ID: [^ ]*" "jack/outputs/full_${arm}.log" | cut -d" " -f3)
python -m jack.score_scopes \
    --checkpoint "$HOME/param_decomp_out/decompositions/${run_id}/model_100000.pth" \
    --ci_rmsnorm True --staged_fractions 0.5 \
    --out_path "jack/outputs/f3_${arm}.csv" > "jack/outputs/f3_${arm}.log" 2>&1
