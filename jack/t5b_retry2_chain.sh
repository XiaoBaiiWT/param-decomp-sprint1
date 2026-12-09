#!/usr/bin/env bash
# Usage, from the repo root, on one GPU: CUDA_VISIBLE_DEVICES=<gpu> bash jack/t5b_retry2_chain.sh
# T5b's 1,200-step smoke run with lambda_alpha 0.02, the pick, and (by 23:00 Taipei time) T5b's
# full run and its scoring.
source .venv/bin/activate
bash jack/run_job.sh smoke_T5b_1200 bash -c 'python -m jack.run_sac_ppgd jack/configs/ss2L_smoke1200_T5b.yaml > jack/outputs/smoke_T5b_1200.log 2>&1'
if python -m jack.t5b_pick jack/outputs/smoke_T5b_1200.log jack/outputs/smoke_T5b_1600.log jack/configs/ss2L_full_T5b.yaml \
        --alpha0 "$(grep alpha0 jack/configs/ss2L_smoke1200_T5b.yaml | awk '{print $2}')" > jack/outputs/t5b_pick.log 2>&1 \
    && [ "$(TZ=Asia/Taipei date +%H%M)" -lt 2300 ]; then
    echo "launching T5b at $(TZ=Asia/Taipei date +%H:%M)" > jack/outputs/t5b_launch.log
    tail -4 jack/configs/ss2L_full_T5b.yaml >> jack/outputs/t5b_launch.log
    cp jack/outputs/t5b_pick.log jack/outputs/t5b_launch.log jack/outputs/results/
    bash jack/run_job.sh T5b bash jack/train_and_score.sh T5b jack.run_sac_ppgd
fi
cp jack/outputs/t5b_pick.log jack/outputs/results/
