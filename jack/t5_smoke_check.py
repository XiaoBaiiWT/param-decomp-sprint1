"""T5's smoke check: no NaN or guard error, saved sources in [0, 1], and the logged mean |noise| per
update equal to sqrt(2 lr T) * sqrt(2 / pi) once the learning-rate warm-up is over. Exits 0 if all hold."""

import json
import math
import sys
from pathlib import Path

import fire
import torch
import yaml

from jack.sac_smoke_gate import metrics


def main(config_path: str, log_path: str) -> None:
    config = yaml.safe_load(Path(config_path).read_text())
    temp = config["multilevel_ppgd"]["langevin_T"]
    (ppgd,) = [
        c for c in config["loss_metric_configs"] if c["classname"] == "PersistentPGDReconLoss"
    ]
    lr = ppgd["optimizer"]["lr_schedule"]["start_val"]
    ramp_end = ppgd["optimizer"]["lr_schedule"]["warmup_pct"] * config["steps"]
    expected = math.sqrt(2 * lr * temp) * math.sqrt(2 / math.pi)
    records = metrics(log_path)
    noise = {
        s: r["train/ppgd/doc/mean_abs_noise_per_update/mean"]
        for s, r in records.items()
        if s > ramp_end and "train/ppgd/doc/mean_abs_noise_per_update/mean" in r
    }
    run_id = next(
        line.split("Run ID: ")[1].split()[0]
        for line in Path(log_path).read_text(errors="replace").splitlines()
        if "Run ID: " in line
    )
    run_dir = Path.home() / "param_decomp_out/decompositions" / run_id
    sources = [
        r
        for f in sorted(run_dir.glob("ppgd_levels_*.pt"))
        for r in torch.load(f)["doc"]["r"].values()
    ]
    text = Path(log_path).read_text(errors="replace")
    numbers = [v for r in records.values() for v in r.values() if isinstance(v, float)]
    result = dict(
        langevin_T=temp,
        expected_mean_abs_noise=expected,
        logged_mean_abs_noise={str(s): v for s, v in sorted(noise.items())},
        max_relative_error=max(abs(v / expected - 1) for v in noise.values()),
        n_levels_files=len(list(run_dir.glob("ppgd_levels_*.pt"))),
        source_min=min(r.min().item() for r in sources),
        source_max=max(r.max().item() for r in sources),
        n_nan=sum(math.isnan(v) for v in numbers),
        n_tracebacks=text.count("Traceback"),
    )
    result["passes"] = (
        bool(noise)
        and result["max_relative_error"] < 0.05
        and result["source_min"] >= 0
        and result["source_max"] <= 1
        and result["n_nan"] == 0
        and result["n_tracebacks"] == 0
    )
    print(json.dumps(result, indent=1))
    sys.exit(0 if result["passes"] else 1)


if __name__ == "__main__":
    fire.Fire(main)
