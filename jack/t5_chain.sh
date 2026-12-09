#!/usr/bin/env bash
# Usage, from the repo root, on one GPU: CUDA_VISIBLE_DEVICES=<gpu> bash jack/t5_chain.sh
# After F4: write its chosen temperature into T5's configs, T5's smoke run and check; if it passes,
# T5's full run and its scoring.
source .venv/bin/activate
until ls jack/outputs/results/f4.DONE jack/outputs/results/f4.FAILED 2>/dev/null | grep -q .; do sleep 30; done
python -c "
import json, re
from pathlib import Path
temp = json.loads(Path('jack/outputs/f4_temperature_sweep.summary.json').read_text())['chosen_T']
for kind in ('full', 'smoke'):
    p = Path(f'jack/configs/ss2L_{kind}_T5.yaml')
    p.write_text(re.sub(r'\n  langevin_T: .*\n', f'\n  langevin_T: {temp}\n', p.read_text()))
print('langevin_T', temp)
" > jack/outputs/t5_temperature.log 2>&1
bash jack/run_job.sh smoke_T5 bash -c 'python -m jack.run_multilevel_ppgd jack/configs/ss2L_smoke_T5.yaml > jack/outputs/smoke_T5.log 2>&1'
if python -m jack.t5_smoke_check jack/configs/ss2L_smoke_T5.yaml jack/outputs/smoke_T5.log > jack/outputs/t5_smoke_check.log 2>&1; then
    bash jack/run_job.sh T5 bash jack/train_and_score.sh T5
fi
cp jack/outputs/t5_smoke_check.log jack/outputs/t5_temperature.log jack/outputs/results/
