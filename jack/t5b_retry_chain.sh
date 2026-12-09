#!/usr/bin/env bash
# Usage, from the repo root, on one GPU: CUDA_VISIBLE_DEVICES=<gpu> bash jack/t5b_retry_chain.sh
# T5b's 800-step smoke run (prior_every 1,000) and gate; if only the alpha condition fails, once more
# for 1,600 steps with prior_every 2,000 (and the full run then uses 2,000). If a gate passes before
# 23:00 Taipei time: T5b's full run and its scoring.
source .venv/bin/activate
before_2300() { [ "$(TZ=Asia/Taipei date +%H%M)" -lt 2300 ]; }
bash jack/run_job.sh smoke_T5b_800 bash -c 'python -m jack.run_sac_ppgd jack/configs/ss2L_smoke_T5b.yaml > jack/outputs/smoke_T5b_800.log 2>&1'
python -m jack.sac_smoke_gate jack/outputs/smoke_T5b_800.log --steps 800 --out_name t5b_smoke_gate_800 > jack/outputs/t5b_smoke_gate_800.log 2>&1
gate=$?
if [ "$gate" = 2 ] && before_2300; then
    sed -e 's/^steps: 800$/steps: 1600/' -e 's/^save_freq: 160$/save_freq: 320/' -e 's/^    prior_every: 1000$/    prior_every: 2000/' \
        jack/configs/ss2L_smoke_T5b.yaml > jack/configs/ss2L_smoke1600_T5b.yaml
    bash jack/run_job.sh smoke_T5b_1600 bash -c 'python -m jack.run_sac_ppgd jack/configs/ss2L_smoke1600_T5b.yaml > jack/outputs/smoke_T5b_1600.log 2>&1'
    python -m jack.sac_smoke_gate jack/outputs/smoke_T5b_1600.log --steps 1600 --out_name t5b_smoke_gate_1600 > jack/outputs/t5b_smoke_gate_1600.log 2>&1
    gate=$?
    [ "$gate" = 0 ] && sed -i 's/^    prior_every: 1000$/    prior_every: 2000/' jack/configs/ss2L_full_T5b.yaml
fi
echo "gate exit $gate at $(TZ=Asia/Taipei date +%H:%M)" > jack/outputs/t5b_retry_decision.log
if [ "$gate" = 0 ] && before_2300; then
    echo "launching T5b at $(TZ=Asia/Taipei date +%H:%M), prior_every $(grep prior_every jack/configs/ss2L_full_T5b.yaml)" >> jack/outputs/t5b_retry_decision.log
    cp jack/outputs/t5b_retry_decision.log jack/outputs/results/
    bash jack/run_job.sh T5b bash jack/train_and_score.sh T5b jack.run_sac_ppgd
fi
cp jack/outputs/t5b_retry_decision.log jack/outputs/t5b_smoke_gate_*.log jack/outputs/results/
