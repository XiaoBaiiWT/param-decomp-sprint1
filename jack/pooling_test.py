import json
import statistics
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import fire
import torch
import yaml
from torch import Tensor

import jack.run_multilevel_ppgd as ml
from jack.pgd_check import load_model
from jack.score_scopes import (
    DEFAULT_BATCHES,
    DEFAULT_CHECKPOINT,
    Prepared,
    adv_kl,
    load_batches,
    prepare,
    set_ci_rmsnorm,
)
from param_decomp.configs import Config, LMTaskConfig, PersistentPGDReconLossConfig
from param_decomp.data import (
    DatasetConfig,
    create_data_loader,
    input_ids_collate_fn,
    loop_dataloader,
)
from param_decomp.models.batch_and_loss_fns import recon_loss_kl
from param_decomp.models.component_model import ComponentModel
from param_decomp.utils.distributed_utils import get_device
from param_decomp.utils.general_utils import bf16_autocast

T1_CONFIG = "jack/configs/ss2L_multilevel_T1.yaml"
ARMS: dict[str, tuple[list[str], int | None]] = {
    "per_document": (["doc"], None),
    "batch_wide_zero_start": (["batch"], None),
    "batch_wide_f3_seed0_start": (["batch"], 0),
    "batch_wide_f3_seed2_start": (["batch"], 2),
    "combined": (["batch", "doc"], None),
}


def ppgd_config() -> PersistentPGDReconLossConfig:
    raw = yaml.safe_load(Path(T1_CONFIG).read_text())
    raw.pop("multilevel_ppgd")
    (cfg,) = [
        c for c in Config(**raw).loss_metric_configs if isinstance(c, PersistentPGDReconLossConfig)
    ]
    return cfg


def train_batches(config: Config, batch_size: int, split: str, device: str) -> Iterator[Tensor]:
    """A new batch from the training split every step, built as lm_decomposition.py builds it."""
    task_config = config.task_config
    assert isinstance(task_config, LMTaskConfig)
    loader, _ = create_data_loader(
        dataset_config=DatasetConfig(
            name=task_config.dataset_name,
            hf_tokenizer_path=config.tokenizer_name,
            split=split,
            n_ctx=task_config.max_seq_len,
            is_tokenized=task_config.is_tokenized,
            streaming=task_config.streaming,
            column_name=task_config.column_name,
            shuffle_each_epoch=task_config.shuffle_each_epoch,
            seed=task_config.dataset_seed,
        ),
        batch_size=batch_size,
        buffer_size=task_config.buffer_size,
        global_seed=config.seed,
        collate_fn=input_ids_collate_fn,
    )
    return (b.to(device) for b in loop_dataloader(loader))


def rho_summary(
    sums: dict[str, Tensor], sq_sums: dict[str, Tensor], n: int, horizon: int
) -> dict[str, float]:
    """rho = |mean| / std over steps, per entry; entries whose gradient never varies are left out."""
    mean = torch.cat([s.flatten() for s in sums.values()]) / n
    var = (torch.cat([s.flatten() for s in sq_sums.values()]) - n * mean**2) / (n - 1)
    valid = var > 0
    rho = mean.abs()[valid] / var[valid].sqrt()
    return dict(
        median=rho.median().item(),
        p90=rho.quantile(0.9).item(),
        frac_drift_beats_noise=(4 / rho**2 < horizon).float().mean().item(),
        n_entries=int(valid.sum().item()),
        n_entries_zero_variance=int((~valid).sum().item()),
    )


def make_state(
    model: ComponentModel,
    config: Config,
    levels: list[str],
    batch_dims: tuple[int, int],
    log_every: int,
    seed: int,
    batch_start_seed: int | None,
) -> ml.MultiLevelPPGDState:
    """The training adversary's state. With batch_start_seed, the batch level starts at the same
    torch.rand draws as F3's batch-wide scope for that seed (score_scopes.random_sources)."""
    device = next(model.parameters()).device
    torch.manual_seed(seed)
    state = ml.MultiLevelPPGDState(
        levels=levels,
        level_settings={level: dict(ml.DEFAULT_LEVEL_SETTINGS[level]) for level in levels},
        log_freq=log_every,
        module_to_c=model.module_to_c,
        batch_dims=batch_dims,
        device=device,
        use_delta_component=config.use_delta_component,
        cfg=ppgd_config(),
        reconstruction_loss=recon_loss_kl,
    )
    if batch_start_seed is not None:
        torch.manual_seed(batch_start_seed)
        extra = 1 if config.use_delta_component else 0
        with torch.no_grad():
            for k in model.target_module_paths:
                state.r["batch"][k].copy_(
                    torch.rand(1, 1, model.module_to_c[k] + extra, device=device)
                )
    return state


def run_scope(
    model: ComponentModel,
    config: Config,
    arm: str,
    state: ml.MultiLevelPPGDState,
    batches: Iterator[Tensor],
    unseen: list[Prepared],
    n_steps: int,
    batch_dims: tuple[int, int],
    bf16: bool,
    log_every: int,
    carry_every: int,
    rho_start: int,
    out: Path | None,
) -> dict[str, Any]:
    """The training adversary against the frozen decomposition, in the training loop's order
    (param_decomp/run_param_decomp.py:277-336) with each level's lr held at its post-warm-up value."""
    levels = state.active_levels
    lrs = {level: cfg.lr_schedule.start_val for level, cfg in state._optimizer_cfgs.items()}
    sums: dict[str, Tensor] = {}
    sq_sums: dict[str, Tensor] = {}
    harms: list[tuple[int, float]] = []
    records: list[dict[str, object]] = []
    start = time.time()
    for step in range(n_steps + 1):
        state.update_lr(step, n_steps)
        for level, optimizer in state.optimizers.items():
            optimizer.set_lr(lrs[level])
        with bf16_autocast(enabled=bf16):
            p = prepare(model, config, next(batches))
            assert p.batch.shape == batch_dims
            state.warmup(model, p.batch, p.target_out, p.ci, p.weight_deltas)
            loss = state.compute_recon_loss(model, p.batch, p.target_out, p.ci, p.weight_deltas)
        harms.append((step, loss.item() - p.ci_kl))
        grads = state.get_grads(loss, retain_graph=True)
        assert (state._n_warmup_updates, state._n_main_updates) == (state._n_warmup_steps, 1)
        if step >= rho_start:
            for k, g in grads.items():
                g64 = g.detach().double()
                sums[k] = sums.get(k, 0) + g64
                sq_sums[k] = sq_sums.get(k, 0) + g64**2
        state.step(grads)

        if step % log_every == 0:
            record: dict[str, object] = dict(
                step=step, harm=harms[-1][1], ci_kl=p.ci_kl, adv_kl=loss.item()
            )
            record.update(state.pop_log())
            record.update(ml.with_mean("train/l0", p.l0))
            record["seconds"] = time.time() - start
            if step % carry_every == 0:
                sources = {k: v.detach() for k, v in state.get_effective_sources().items()}
                with torch.no_grad(), bf16_autocast(enabled=bf16):
                    record["carry_over_harm_unseen"] = [
                        adv_kl(model, u, sources).item() - u.ci_kl for u in unseen
                    ]
            records.append(record)
            print(
                {
                    k: round(v, 4) if isinstance(v, float) else v
                    for k, v in record.items()
                    if "/h." not in k
                }
            )
            if out is not None:
                with out.open("a") as fh:
                    fh.write(json.dumps({"arm": arm, "levels": levels, **record}) + "\n")

    with torch.no_grad():
        effective = [v for v in state.get_effective_sources().values()]
    state.check_last_step_complete()
    late = [h for s, h in harms if s >= rho_start]
    n_rho = n_steps + 1 - rho_start
    summary: dict[str, Any] = dict(
        arm=arm,
        levels=levels,
        mean_harm_from_rho_start=statistics.mean(late) if late else None,
        rho={
            level: rho_summary(
                {k: v for k, v in sums.items() if k.startswith(f"{level}/")},
                {k: v for k, v in sq_sums.items() if k.startswith(f"{level}/")},
                n_rho,
                n_steps - rho_start,
            )
            for level in levels
        }
        if n_rho > 1
        else None,
        effective_min=min(v.min().item() for v in effective),
        effective_max=max(v.max().item() for v in effective),
        seconds=time.time() - start,
    )
    return summary


def main(
    checkpoint: str = DEFAULT_CHECKPOINT,
    ci_rmsnorm: bool = False,
    n_steps: int = 2000,
    batch_size: int = 24,
    m_unseen: int = 4,
    arms: str = ",".join(ARMS),
    bf16: bool = True,
    train_split: str = "train",
    batches_path: str = DEFAULT_BATCHES,
    out_path: str = "jack/outputs/pooling_test.jsonl",
    log_every: int = 50,
    carry_every: int = 250,
    rho_start: int = 230,
    seed: int = 0,
    device: str | None = None,
) -> dict[str, dict[str, object]]:
    """F5 pooling test against a frozen decomposition (`checkpoint`: a model_{step}.pth)."""
    set_ci_rmsnorm(ci_rmsnorm)
    device = device or get_device()
    model, config = load_model(checkpoint, device)
    model.requires_grad_(False)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    assert isinstance(config.task_config, LMTaskConfig)
    seq_len = config.task_config.max_seq_len
    _, unseen_batches = load_batches(batches_path, m_unseen)
    with bf16_autocast(enabled=bf16):
        unseen = [prepare(model, config, b[:batch_size].to(device)) for b in unseen_batches]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("")

    summaries = {}
    for name in arms.split(","):
        levels, batch_start_seed = ARMS[name]
        state = make_state(
            model, config, levels, (batch_size, seq_len), log_every, seed, batch_start_seed
        )
        batches = train_batches(config, batch_size, train_split, device)
        summaries[name] = run_scope(
            model,
            config,
            name,
            state,
            batches,
            unseen,
            n_steps,
            (batch_size, seq_len),
            bf16,
            log_every,
            carry_every,
            rho_start,
            out,
        )
        print(name, json.dumps(summaries[name], indent=1))
    after = model.state_dict()
    max_change = max((after[k] - v).abs().max().item() for k, v in before.items())
    assert max_change == 0, f"decomposition changed by {max_change}"
    summaries["decomposition_max_abs_change"] = {"value": max_change}
    out.with_suffix(".summary.json").write_text(json.dumps(summaries, indent=1))
    if torch.cuda.is_available():
        print(f"peak GPU memory allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    return summaries


if __name__ == "__main__":
    fire.Fire(main)
