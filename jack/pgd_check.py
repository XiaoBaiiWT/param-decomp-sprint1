import itertools
import time

import fire
import torch
from torch import Tensor

from param_decomp.configs import CEandKLLossesConfig, Config, LMTaskConfig, PGDReconLossConfig
from param_decomp.data import (
    DatasetConfig,
    create_data_loader,
    input_ids_collate_fn,
    loop_dataloader,
)
from param_decomp.eval import evaluate
from param_decomp.metrics.pgd_masked_recon_loss import pgd_recon_loss
from param_decomp.models.batch_and_loss_fns import recon_loss_kl
from param_decomp.models.component_model import ComponentModel, ParamDecompRunInfo
from param_decomp.utils.distributed_utils import get_device
from param_decomp.utils.general_utils import bf16_autocast

N_STEPS = [20, 40, 80, 160, 320]
SEEDS = [0, 1, 2]
LOGGED_PGD_RECON_LOSS = 0.4428784251213074
LOGGED_DETERMINISTIC_KL = {
    "ce_kl/kl_unmasked": 0.0015728561207652091,
    "ce_kl/kl_ci_masked": 0.39056103229522704,
    "ce_kl/kl_rounded_masked": 0.38845980167388916,
    "ce_kl/kl_zero_masked": 31.074237060546874,
}


def pgd_recon_kl(
    model: ComponentModel,
    run_config: Config,
    batch: Tensor,
    n_steps: int,
    step_size: float,
    seed: int,
) -> float:
    """PGD reconstruction loss (KL) of `model` on `batch`, with `init: random` and
    `mask_scope: shared_across_batch`.

    See `PGDReconLoss` (param_decomp/metrics/pgd_masked_recon_loss.py), `PGDConfig`
    (param_decomp/configs.py) and `evaluate` (param_decomp/eval.py).
    """
    torch.manual_seed(seed)
    pgd_config = PGDReconLossConfig(
        init="random", step_size=step_size, n_steps=n_steps, mask_scope="shared_across_batch"
    )
    with torch.no_grad():
        target = model(batch, cache_type="input")
        ci = model.calc_causal_importances(
            pre_weight_acts=target.cache, detach_inputs=False, sampling=run_config.sampling
        )
        weight_deltas = model.calc_weight_deltas() if run_config.use_delta_component else None
        loss = pgd_recon_loss(
            model=model,
            batch=batch,
            target_out=target.output,
            ci=ci.lower_leaky,
            weight_deltas=weight_deltas,
            pgd_config=pgd_config,
            reconstruction_loss=recon_loss_kl,
        )
    return loss.item()


def load_model(checkpoint: str, device: str) -> tuple[ComponentModel, Config]:
    run_info = ParamDecompRunInfo.from_path(checkpoint)
    model = ComponentModel.from_run_info(run_info).to(device).eval()
    return model, run_info.config


def final_eval_batches(config: Config) -> list[Tensor]:
    task_config = config.task_config
    assert isinstance(task_config, LMTaskConfig)
    eval_data_config = DatasetConfig(
        name=task_config.dataset_name,
        hf_tokenizer_path=config.tokenizer_name,
        split=task_config.eval_data_split,
        n_ctx=task_config.max_seq_len,
        is_tokenized=task_config.is_tokenized,
        streaming=task_config.streaming,
        column_name=task_config.column_name,
        shuffle_each_epoch=task_config.shuffle_each_epoch,
        seed=task_config.dataset_seed,
    )
    eval_loader, _ = create_data_loader(
        dataset_config=eval_data_config,
        batch_size=config.eval_batch_size,
        buffer_size=task_config.buffer_size,
        global_seed=config.seed + 1,
        collate_fn=input_ids_collate_fn,
    )
    n_evals = config.steps // config.eval_freq + 1
    n_skip = (n_evals - 1) * config.n_eval_steps
    batches = list(
        itertools.islice(loop_dataloader(eval_loader), n_skip, n_skip + config.n_eval_steps)
    )
    assert all(b.shape == (config.eval_batch_size, task_config.max_seq_len) for b in batches)
    return batches


def check_batches(
    model: ComponentModel, config: Config, batches: list[Tensor], device: str
) -> None:
    [ce_kl_config] = [c for c in config.eval_metric_configs if isinstance(c, CEandKLLossesConfig)]
    with torch.no_grad(), bf16_autocast(enabled=config.autocast_bf16):
        out = evaluate(
            eval_metric_configs=[ce_kl_config],
            model=model,
            eval_iterator=iter(batches),
            device=device,
            run_config=config,
            slow_step=True,
            n_eval_steps=len(batches),
            current_frac_of_training=1.0,
            reconstruction_loss=recon_loss_kl,
            ppgd_states={},
        )
    print("metric | ours | logged | relative difference")
    for key, logged in LOGGED_DETERMINISTIC_KL.items():
        ours = out[key]
        assert isinstance(ours, float)
        print(f"{key} | {ours:.6g} | {logged:.6g} | {abs(ours - logged) / logged:.2%}")


def main(checkpoint: str, check_only: bool = False) -> None:
    device = get_device()
    model, config = load_model(checkpoint, device)
    batches = [b.to(device) for b in final_eval_batches(config)]
    print(f"device {device}, autocast_bf16 {config.autocast_bf16}, {len(batches)} batches")
    if check_only:
        check_batches(model, config, batches, device)
        return

    print("n_steps | step_size | KL mean | KL min | KL max | wall time (s)")
    for n_steps in N_STEPS:
        step_size = 2 / n_steps
        start = time.time()
        with bf16_autocast(enabled=config.autocast_bf16):
            kls = [
                sum(pgd_recon_kl(model, config, b, n_steps, step_size, seed) for b in batches)
                / len(batches)
                for seed in SEEDS
            ]
        wall = time.time() - start
        mean = sum(kls) / len(kls)
        print(
            f"{n_steps} | {step_size:.4f} | {mean:.6f} | {min(kls):.6f} | {max(kls):.6f} | {wall:.1f}"
        )
        if n_steps == 20:
            assert abs(mean - LOGGED_PGD_RECON_LOSS) / LOGGED_PGD_RECON_LOSS <= 0.1, (
                f"sanity check failed: {mean:.6f} vs logged {LOGGED_PGD_RECON_LOSS:.6f}"
            )


if __name__ == "__main__":
    fire.Fire(main)
