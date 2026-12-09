"""Pick T5b's alpha controller from the 1,200-step smoke run (lambda_alpha 0.02) against the
1,600-step fallback run (lambda_alpha 0.1). Writes the pick into the full config when it is 0.02.
Exits 0 to launch, 1 to stop."""

import json
import math
import sys
from pathlib import Path
from typing import Any

import fire

from jack.sac_smoke_gate import metrics


def window_stats(run: dict[int, dict[str, Any]], start: int, end: int) -> tuple[float, float]:
    steps = [s for s in sorted(run) if start <= s <= end and "train/sac/log_alpha" in run[s]]
    log_alpha = [run[s]["train/sac/log_alpha"] for s in steps]
    kl = [run[s]["train/sac/kl_bar_over_kappa"] for s in steps]
    return max(log_alpha) - min(log_alpha), sum(kl) / len(kl)


def main(slow_log: str, fallback_log: str, full_config: str, alpha0: float) -> None:
    slow, fallback = metrics(slow_log), metrics(fallback_log)
    slow_p2p, slow_kl = window_stats(slow, 1000, 1200)
    fallback_p2p, fallback_kl = window_stats(fallback, 1400, 1600)
    numbers = [v for r in slow.values() for v in r.values() if isinstance(v, float)]
    text = Path(slow_log).read_text(errors="replace")
    stop = (
        any(math.isnan(v) for v in numbers)
        or "RunGuardError" in text
        or "Traceback" in text
        or not slow[1200]["train/loss/total"] < slow[0]["train/loss/total"]
    )
    use_slow = slow_p2p < fallback_p2p and 0.8 <= slow_kl <= 1.25
    result = dict(
        slow_log_alpha_peak_to_peak_1000_1200=slow_p2p,
        slow_mean_kl_bar_over_kappa_1000_1200=slow_kl,
        fallback_log_alpha_peak_to_peak_1400_1600=fallback_p2p,
        fallback_mean_kl_bar_over_kappa_1400_1600=fallback_kl,
        slow_by_step={
            str(s): dict(total_loss=slow[s]["train/loss/total"], l0=slow[s]["train/l0/mean"])
            for s in (0, 400, 800, 1200)
        },
        stop=stop,
        pick="lambda_alpha 0.02, alpha0 from the 800-step run"
        if use_slow
        else "lambda_alpha 0.1, alpha0 1",
    )
    if use_slow and not stop:
        config = Path(full_config).read_text()
        assert config.endswith("    prior_every: 1000\n")
        Path(full_config).write_text(config + f"    alpha_lr: 0.02\n    alpha0: {alpha0}\n")
    print(json.dumps(result, indent=1))
    Path("jack/outputs/results").mkdir(parents=True, exist_ok=True)
    Path("jack/outputs/results/t5b_pick.json").write_text(json.dumps(result, indent=1))
    sys.exit(1 if stop else 0)


if __name__ == "__main__":
    fire.Fire(main)
