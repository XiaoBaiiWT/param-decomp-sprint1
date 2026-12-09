"""The gate for T5b's smoke run. Exits 0 if every condition holds, 2 if only the alpha condition
fails, 1 otherwise."""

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


def main(sac_log: str, steps: int, out_name: str = "t5b_smoke_gate") -> None:
    sac = metrics(sac_log)
    logged = [s for s in sorted(sac) if "train/sac/log_alpha" in sac[s]]
    early = [s for s in logged if steps - 100 <= s < steps - 50]
    late = [s for s in logged if steps - 50 <= s <= steps]
    window = early + late
    log_alpha_early = statistics.mean(sac[s]["train/sac/log_alpha"] for s in early)
    log_alpha_late = statistics.mean(sac[s]["train/sac/log_alpha"] for s in late)
    kl_ratio = statistics.mean(sac[s]["train/sac/kl_bar_over_kappa"] for s in window)
    numbers = [v for record in sac.values() for v in record.values() if isinstance(v, float)]
    text = Path(sac_log).read_text(errors="replace")
    l0_end = sac[steps]["train/l0/mean"]
    result: dict[str, Any] = dict(
        log_alpha_by_step={str(s): sac[s]["train/sac/log_alpha"] for s in window},
        kl_bar_over_kappa_by_step={str(s): sac[s]["train/sac/kl_bar_over_kappa"] for s in window},
        mean_log_alpha_early=log_alpha_early,
        mean_log_alpha_late=log_alpha_late,
        mean_kl_bar_over_kappa=kl_ratio,
        total_loss_step_0=sac[0]["train/loss/total"],
        total_loss_step_end=sac[steps]["train/loss/total"],
        l0_by_step={str(s): sac[s]["train/l0/mean"] for s in (steps // 2, steps)},
        n_prior_switched_by_step={
            str(s): sac[s]["train/sac/n_prior_switched"]
            for s in logged
            if sac[s]["train/sac/n_prior_switched"]
        },
        n_nan=sum(math.isnan(v) for v in numbers),
        n_guard_errors=text.count("RunGuardError"),
        n_tracebacks=text.count("Traceback"),
    )
    checks = dict(
        log_alpha_settled=abs(log_alpha_late - log_alpha_early) < 0.1,
        kl_bar_near_kappa=0.8 <= kl_ratio <= 1.25,
        loss_fell=result["total_loss_step_end"] < result["total_loss_step_0"],
        no_nan=result["n_nan"] == 0,
        no_guard_error=result["n_guard_errors"] == 0 and result["n_tracebacks"] == 0,
        l0_finite_positive=math.isfinite(l0_end) and l0_end > 0,
    )
    result["checks"] = checks
    result["passes"] = all(checks.values())
    result["only_alpha_failed"] = not checks["log_alpha_settled"] and all(
        v for k, v in checks.items() if k != "log_alpha_settled"
    )
    print(json.dumps(result, indent=1))
    Path("jack/outputs/results").mkdir(parents=True, exist_ok=True)
    Path(f"jack/outputs/results/{out_name}.json").write_text(json.dumps(result, indent=1))
    sys.exit(0 if result["passes"] else 2 if result["only_alpha_failed"] else 1)


if __name__ == "__main__":
    fire.Fire(main)
