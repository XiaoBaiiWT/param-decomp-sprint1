#!/usr/bin/env bash
# Usage, from the repo root, on one GPU: CUDA_VISIBLE_DEVICES=<gpu> bash jack/t5b_chain.sh
# After F6: T1's 400-step reference smoke run, T5b's smoke run (kappa from F6), the gate; if the gate
# passes before 23:00 Taipei time, T5b's full run and its scoring.
source .venv/bin/activate
until ls jack/outputs/results/f6.DONE jack/outputs/results/f6.FAILED 2>/dev/null | grep -q .; do sleep 30; done
python -c "
import json, re
from pathlib import Path
kappa = json.loads(Path('jack/outputs/f6_sac_kappa_sweep.summary.json').read_text())['chosen_kappa']
for kind in ('full', 'smoke'):
    p = Path(f'jack/configs/ss2L_{kind}_T5b.yaml')
    p.write_text(re.sub(r'\n    kappa: .*\n', f'\n    kappa: {kappa}\n', p.read_text()))
print('kappa', kappa)
" > jack/outputs/t5b_kappa.log 2>&1
bash jack/run_job.sh smoke400_T1_seed0 bash -c 'python -m jack.run_multilevel_ppgd jack/configs/ss2L_smoke400_T1_seed0.yaml --min_checkpoints 5 > jack/outputs/smoke400_T1_seed0.log 2>&1'
bash jack/run_job.sh smoke_T5b bash -c 'python -m jack.run_sac_ppgd jack/configs/ss2L_smoke_T5b.yaml > jack/outputs/smoke_T5b.log 2>&1'
if python -m jack.sac_smoke_gate jack/outputs/smoke_T5b.log jack/outputs/smoke400_T1_seed0.log > jack/outputs/t5b_smoke_gate.log 2>&1 \
    && [ "$(TZ=Asia/Taipei date +%H%M)" -lt 2300 ]; then
    bash jack/run_job.sh T5b bash jack/train_and_score.sh T5b jack.run_sac_ppgd
fi
cp jack/outputs/t5b_smoke_gate.log jack/outputs/results/
