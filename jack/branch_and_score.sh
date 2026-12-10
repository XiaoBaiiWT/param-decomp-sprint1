#!/usr/bin/env bash
# Usage, from the repo root: CUDA_VISIBLE_DEVICES=<gpu> bash jack/branch_and_score.sh <B_T1|B_Pool4|B_T2d>
# Trains one 40k branch from T1 seed 0's step-60k decomposition, then scores its final checkpoint
# (batch-wide: 4 sparse starts, zero, zero without weight delta).
set -e
source .venv/bin/activate
arm=$1
mkdir -p jack/outputs
python -m jack.run_branched_ppgd "jack/configs/ss2L_branch_$arm.yaml" > "jack/outputs/branch_$arm.log" 2>&1
id=$(grep -m1 -o 'Run ID: [^ ]*' "jack/outputs/branch_$arm.log" | cut -d' ' -f3)
python -m jack.score_h3_h8 --checkpoint "$HOME/param_decomp_out/decompositions/$id/model_40000.pth" \
    --ci_rmsnorm True --k_uniform 0 --k_sparse 4 --out_path "jack/outputs/h3_h8_$arm.csv" \
    > "jack/outputs/h3_h8_$arm.log" 2>&1
