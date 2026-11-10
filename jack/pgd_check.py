import time

import fire
from torch import Tensor

from param_decomp.configs import Config, LMTaskConfig
from param_decomp.data import DatasetConfig, create_data_loader, input_ids_collate_fn
from param_decomp.models.component_model import ComponentModel, ParamDecompRunInfo
from param_decomp.utils.distributed_utils import get_device
from param_decomp.utils.general_utils import bf16_autocast

N_STEPS = [20, 40, 80, 160, 320]
SEEDS = [0, 1, 2]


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
    raise NotImplementedError("Jack writes this")


def load_model(checkpoint: str, device: str) -> tuple[ComponentModel, Config]:
    run_info = ParamDecompRunInfo.from_path(checkpoint)
    model = ComponentModel.from_run_info(run_info).to(device).eval()
    return model, run_info.config


def eval_batch(config: Config) -> Tensor:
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
    batch = next(iter(eval_loader))
    assert batch.shape == (128, 512), batch.shape
    return batch


def main(checkpoint: str, check_only: bool = False) -> None:
    device = get_device()
    model, config = load_model(checkpoint, device)
    batch = eval_batch(config).to(device)
    print(f"device {device}, autocast_bf16 {config.autocast_bf16}, batch {tuple(batch.shape)}")
    if check_only:
        return

    print("n_steps | step_size | KL mean | KL min | KL max | wall time (s)")
    for n_steps in N_STEPS:
        step_size = 2 / n_steps
        start = time.time()
        with bf16_autocast(enabled=config.autocast_bf16):
            kls = [pgd_recon_kl(model, config, batch, n_steps, step_size, seed) for seed in SEEDS]
        wall = time.time() - start
        print(
            f"{n_steps} | {step_size:.4f} | {sum(kls) / len(kls):.6f} | {min(kls):.6f} | "
            f"{max(kls):.6f} | {wall:.1f}"
        )


if __name__ == "__main__":
    fire.Fire(main)
