#!/usr/bin/env bash
# Usage, from the repo root: bash jack/run_job.sh <name> <command...>
# Runs the command, writes jack/outputs/results/<name>.DONE or .FAILED, and copies the small outputs into jack/outputs/results/.
name=$1; shift
mkdir -p jack/outputs/results
if "$@"; then status=DONE; else status=FAILED; fi
date > "jack/outputs/results/${name}.${status}"
cp jack/outputs/*.log jack/outputs/*.csv jack/outputs/*.json jack/outputs/*.jsonl jack/outputs/results/ 2>/dev/null
for d in "$HOME"/param_decomp_out/decompositions/*/; do
    mkdir -p "jack/outputs/results/runs/$(basename "$d")"
    cp "$d"metrics.jsonl "$d"final_config.yaml "jack/outputs/results/runs/$(basename "$d")/" 2>/dev/null
done
true
