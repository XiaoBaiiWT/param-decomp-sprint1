import json
import statistics
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

import param_decomp.run_param_decomp as rpd
from param_decomp.experiments.lm.lm_decomposition import main


@dataclass
class EvalTiming:
    fn: str
    step: int
    slow_step: bool
    seconds: float


original_tqdm = rpd.tqdm
step_ends: list[float] = []
evals: list[EvalTiming] = []


class TimedTqdm(original_tqdm):
    def __iter__(self) -> Iterator[Any]:
        for item in super().__iter__():
            yield item
            torch.cuda.synchronize()
            step_ends.append(time.perf_counter())


def timed(fn: Callable[..., Any], name: str) -> Callable[..., Any]:
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = fn(*args, **kwargs)
        torch.cuda.synchronize()
        evals.append(
            EvalTiming(
                fn=name,
                step=len(step_ends),
                slow_step=kwargs.get("slow_step", False),
                seconds=time.perf_counter() - start,
            )
        )
        return out

    return wrapper


if __name__ == "__main__":
    config_path, out_path = sys.argv[1], sys.argv[2]
    rpd.tqdm = TimedTqdm
    rpd.evaluate = timed(rpd.evaluate, "evaluate")
    rpd.evaluate_multibatch_pgd = timed(rpd.evaluate_multibatch_pgd, "evaluate_multibatch_pgd")

    start = time.perf_counter()
    main(config_path)
    wall = time.perf_counter() - start

    eval_seconds = [0.0] * len(step_ends)
    for e in evals:
        eval_seconds[e.step] += e.seconds
    step_seconds = [
        step_ends[s] - step_ends[s - 1] - eval_seconds[s] for s in range(1, len(step_ends))
    ]
    result = {
        "config": config_path,
        "gpu": torch.cuda.get_device_name(),
        "wall_seconds": wall,
        "seconds_until_step_0_done": step_ends[0] - start,
        "median_step_seconds_200_999": statistics.median(step_seconds[199:999]),
        "evals": [asdict(e) for e in evals],
        "peak_memory_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_memory_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "step_seconds": step_seconds,
    }
    Path(out_path).write_text(json.dumps(result, indent=1))
    print({k: v for k, v in result.items() if k != "step_seconds"})
