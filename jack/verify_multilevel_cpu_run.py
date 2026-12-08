import functools
import json
import math
import operator
import re
from pathlib import Path

import fire
import torch
import yaml

import jack.run_multilevel_ppgd as ml
from param_decomp.configs import Config, LMTaskConfig, PersistentPGDReconLossConfig
from param_decomp.models.batch_and_loss_fns import recon_loss_kl
from param_decomp.settings import PARAM_DECOMP_OUT_DIR

LOG_KEYS = [
    "train/ppgd/frac_in_0.875_1/mean",
    "train/ppgd/frac_exactly_0/mean",
    "train/ppgd/frac_exactly_1/mean",
    "train/ppgd/grad_snr_all_tokens/mean",
    "train/ppgd/grad_snr_per_doc/mean",
    "train/l0/mean",
    "train/ppgd/grad_snr_all_tokens_k",
    "train/ppgd/grad_snr_all_tokens_floor",
    "train/ppgd/grad_snr_per_doc_k",
    "train/ppgd/grad_snr_per_doc_floor",
]


def main(config_path: str, log_path: str) -> None:
    raw = yaml.safe_load(Path(config_path).read_text())
    multilevel = raw.pop("multilevel_ppgd")
    config = Config(**raw)
    (ppgd_cfg,) = [
        c for c in config.loss_metric_configs if isinstance(c, PersistentPGDReconLossConfig)
    ]
    assert isinstance(config.task_config, LMTaskConfig)
    overrides = multilevel.get("level_settings", {})
    settings = {
        lv: {**ml.DEFAULT_LEVEL_SETTINGS[lv], **overrides.get(lv, {})}
        for lv in multilevel["levels"]
    }
    log_text = Path(log_path).read_text()
    match = re.search(r"Run ID: (\S+)", log_text)
    assert match is not None
    run_dir = PARAM_DECOMP_OUT_DIR / "decompositions" / match.group(1)
    print(f"run dir: {run_dir}")

    for ckpt_path in sorted(run_dir.glob("ppgd_levels_*.pt")):
        saved = torch.load(ckpt_path)
        first_level = next(iter(saved.values()))["r"]
        module_to_c = {k: t.shape[-1] - 1 for k, t in first_level.items()}
        fresh = ml.MultiLevelPPGDState(
            levels=multilevel["levels"],
            level_settings=settings,
            log_freq=1,
            module_to_c=module_to_c,
            batch_dims=(config.batch_size, config.task_config.max_seq_len),
            device="cpu",
            use_delta_component=True,
            cfg=ppgd_cfg,
            reconstruction_loss=recon_loss_kl,
        )
        fresh.load_checkpoint(saved)
        diffs = [
            (fresh.r[lv][k] - saved[lv]["r"][k]).abs().max().item()
            for lv in saved
            for k in saved[lv]["r"]
        ]
        diffs += [
            (fresh.optimizers[lv]._m[k] - saved[lv]["adam_m"][k]).abs().max().item()
            + (fresh.optimizers[lv]._v[k] - saved[lv]["adam_v"][k]).abs().max().item()
            for lv in saved
            for k in saved[lv]["r"]
        ]
        effective = {
            k: functools.reduce(operator.add, [saved[lv]["r"][k] for lv in saved])
            for k in saved[next(iter(saved))]["r"]
        }
        lo = min(v.min().item() for v in effective.values())
        hi = max(v.max().item() for v in effective.values())
        print(f"{ckpt_path.name}: saved levels' effective source range [{lo:.4f}, {hi:.4f}]")
        assert lo >= 0 and hi <= 1
        steps = {
            lv: fresh.optimizers[lv]._step_count == saved[lv]["adam_step_count"] for lv in saved
        }
        print(
            f"{ckpt_path.name}: levels {list(saved)}, adam step counts "
            f"{ {lv: saved[lv]['adam_step_count'] for lv in saved} }, reload max abs diff "
            f"{max(diffs):.1e}, step counts equal {all(steps.values())}"
        )

    n_nan = 0
    for line in (run_dir / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        n_nan += sum(isinstance(v, float) and math.isnan(v) for v in row.values())
        if "train/loss/total" not in row:
            continue
        straightness = {
            k.split("/")[2]: (
                round(v, 4),
                round(row[k.replace("straightness/mean", "straightness_floor")], 4),
            )
            for k, v in row.items()
            if k.endswith("/straightness/mean")
        }
        change_keys = [k for k in row if k.endswith("mean_abs_change_per_update/mean")]
        missing = [k for k in LOG_KEYS if k not in row]
        print(
            f"step {row['step']}: warm-up updates {row['train/ppgd/n_warmup_updates']}, main "
            f"{row['train/ppgd/n_main_updates']}, PPGD loss "
            f"{row['train/loss/PersistentPGDReconLoss']:.4f}, change keys "
            f"{[k.split('/')[2] for k in change_keys]}, missing log keys {missing}, total loss "
            f"{row['train/loss/total']:.4f}, L0 mean {row['train/l0/mean']:.2f}"
            + (f", straightness (value, floor) {straightness}" if straightness else "")
        )
    print(f"NaN values in metrics.jsonl: {n_nan}")
    print(
        f"guard errors in log: {log_text.count('RunGuardError')}, tracebacks: "
        f"{log_text.count('Traceback')}"
    )


if __name__ == "__main__":
    fire.Fire(main)
