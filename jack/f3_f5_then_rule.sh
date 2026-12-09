#!/usr/bin/env bash
# Usage, from the repo root, on one GPU: CUDA_VISIBLE_DEVICES=<gpu> bash jack/f3_f5_then_rule.sh <position_level_raises_loss: True|False>
# Baseline check, then F3 and F5 on Goodfire's SimpleStories decomposition, then the T2b/T2c rule; if it passes, T2b and T2c start side by side on the same GPU.
source .venv/bin/activate
bash jack/run_job.sh baseline bash -c 'python -m jack.check_without_ci_rmsnorm /home/nus_founder/goodfire/s-eab2ace8_local/model_400000.pth --check_only > jack/outputs/baseline_check.log 2>&1'
bash jack/run_job.sh f3_s-eab2ace8 bash -c 'python -m jack.score_scopes --staged_fractions 0.5 --out_path jack/outputs/f3_s-eab2ace8.csv > jack/outputs/f3_s-eab2ace8.log 2>&1'
bash jack/run_job.sh f5_s-eab2ace8 bash -c 'python -m jack.pooling_test --out_path jack/outputs/f5_s-eab2ace8.jsonl > jack/outputs/f5_s-eab2ace8.log 2>&1'
if python -m jack.t2_rule jack/outputs/f3_s-eab2ace8.summary.json --position_level_raises_loss "$1" > jack/outputs/t2_rule.log 2>&1; then
    for arm in T2b T2c; do
        tmux new -d -s "$arm" "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES bash jack/run_job.sh $arm bash jack/train_and_score.sh $arm"
    done
fi
cp jack/outputs/t2_rule.log jack/outputs/results/
