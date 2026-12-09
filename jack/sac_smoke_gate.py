"""The gate for T5b: its 400-step smoke run against T1's 400-step reference smoke run.
Exits 0 if every condition holds."""

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import fire


def metrics(log_path: str) -> dict[int, dict[str, Any]]:
    run_id = next(
        line.split("Run ID: ")[1].split()[0]
        for line in Path(log_path).read_text(errors="replace").splitlines()
        if "Run ID: " in line
    )
    path = Path.home() / "param_decomp_out/decompositions" / run_id / "metrics.jsonl"
    out: dict[int, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        out.setdefault(record["step"], {}).update(record)
    return out


def main(sac_log: str, t1_log: str, steps: int = 400, window_start: int = 350) -> None:
    sac, t1 = metrics(sac_log), metrics(t1_log)
    window = [
        s for s in sorted(sac) if window_start <= s <= steps and "train/sac/log_alpha" in sac[s]
    ]
    log_alpha = [sac[s]["train/sac/log_alpha"] for s in window]
    kl_ratio = statistics.mean(sac[s]["train/sac/kl_bar_over_kappa"] for s in window)
    numbers = [v for record in sac.values() for v in record.values() if isinstance(v, float)]
    text = Path(sac_log).read_text(errors="replace")
    result: dict[str, Any] = dict(
        window_steps=window,
        log_alpha_range_in_window=max(log_alpha) - min(log_alpha),
        mean_kl_bar_over_kappa_in_window=kl_ratio,
        total_loss_step_0=sac[0]["train/loss/total"],
        total_loss_step_end=sac[steps]["train/loss/total"],
        l0_sac=sac[steps]["train/l0/mean"],
        l0_t1=t1[steps]["train/l0/mean"],
        n_nan=sum(math.isnan(v) for v in numbers),
        n_guard_errors=text.count("RunGuardError"),
        n_tracebacks=text.count("Traceback"),
    )
    checks = dict(
        log_alpha_settled=result["log_alpha_range_in_window"] < 0.1,
        kl_bar_near_kappa=0.8 <= kl_ratio <= 1.25,
        loss_fell=result["total_loss_step_end"] < result["total_loss_step_0"],
        l0_within_2x_of_t1=0.5 <= result["l0_sac"] / result["l0_t1"] <= 2,
        no_nan=result["n_nan"] == 0,
        no_guard_error=result["n_guard_errors"] == 0 and result["n_tracebacks"] == 0,
    )
    result["checks"] = checks
    result["passes"] = all(checks.values())
    print(json.dumps(result, indent=1))
    Path("jack/outputs/results").mkdir(parents=True, exist_ok=True)
    Path("jack/outputs/results/t5b_smoke_gate.json").write_text(json.dumps(result, indent=1))
    sys.exit(0 if result["passes"] else 1)


if __name__ == "__main__":
    fire.Fire(main)
