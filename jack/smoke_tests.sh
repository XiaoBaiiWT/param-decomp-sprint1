#!/usr/bin/env bash
# Usage, from the repo root: bash jack/smoke_tests.sh
set -euo pipefail
source .venv/bin/activate
for arm in T1_seed0 T2a T2b T2c; do
    start=$(date +%s)
    python -m jack.run_multilevel_ppgd "jack/configs/ss2L_smoke_${arm}.yaml" > "jack/outputs/smoke_${arm}.log" 2>&1
    echo "wall seconds: $(( $(date +%s) - start ))" >> "jack/outputs/smoke_${arm}.log"
    python -m jack.verify_multilevel_cpu_run "jack/configs/ss2L_smoke_${arm}.yaml" "jack/outputs/smoke_${arm}.log" > "jack/outputs/smoke_${arm}_verify.txt" 2>&1
done
