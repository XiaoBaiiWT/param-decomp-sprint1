"""F6: the SAC adversary against frozen s-eab2ace8, set up as F5's per-document arm, with the
prior's top quarter fixed from the decomposition's mean causal importance, at several kappa."""

import json
import statistics
import time
from pathlib import Path
from typing import Any

import fire
import torch

from jack.pgd_check import load_model
from jack.pooling_test import ppgd_config, train_batches
from jack.run_multilevel_ppgd import DEFAULT_LEVEL_SETTINGS
from jack.run_sac_ppgd import SACPPGDState
from jack.score_scopes import (
    DEFAULT_BATCHES,
    DEFAULT_CHECKPOINT,
    adv_kl,
    load_batches,
    prepare,
    set_ci_rmsnorm,
)
from param_decomp.configs import LMTaskConfig
from param_decomp.models.batch_and_loss_fns import recon_loss_kl
from param_decomp.utils.distributed_utils import get_device
from param_decomp.utils.general_utils import bf16_autocast

KAPPAS = (0.02, 0.05, 0.1)
SAC_LR = 0.05


def choose_kappa(arms: dict[float, dict[str, Any]]) -> tuple[float, str]:
    """Highest harm at the most likely sources among kappa whose log alpha moved < 0.1 over the
    last 500 steps; otherwise 0.05."""
    settled = {k: a for k, a in arms.items() if abs(a["log_alpha_change_last_500"]) < 0.1}
    if not settled:
        return 0.05, "no kappa had log alpha settled (< 0.1 over the last 500 steps): default 0.05"
    chosen = max(settled, key=lambda k: settled[k]["harm_most_likely_sources_end"])
    return chosen, f"settled kappa: {sorted(settled)}"


def run_arm(
    model: Any,
    config: Any,
    kappa: float,
    fixed_ema: dict[str, torch.Tensor],
    n_steps: int,
    batch_dims: tuple[int, int],
    bf16: bool,
    seed: int,
    harm_start: int,
    log_every: int,
    out: Path,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    torch.manual_seed(seed)
    state = SACPPGDState(
        kappa=kappa,
        fixed_prior=fixed_ema,
        levels=["doc"],
        level_settings={"doc": {**DEFAULT_LEVEL_SETTINGS["doc"], "lr": SAC_LR}},
        log_freq=log_every,
        noise_seed=seed,
        module_to_c=model.module_to_c,
        batch_dims=batch_dims,
        device=device,
        use_delta_component=config.use_delta_component,
        cfg=ppgd_config(),
        reconstruction_loss=recon_loss_kl,
    )
    batches = train_batches(config, batch_dims[0], "train", str(device))
    harms: list[float] = []
    start = time.time()
    p = None
    for step in range(n_steps + 1):
        state.update_lr(step, n_steps)
        state.optimizers["doc"].set_lr(SAC_LR)
        with bf16_autocast(enabled=bf16):
            p = prepare(model, config, next(batches))
            state.warmup(model, p.batch, p.target_out, p.ci, p.weight_deltas)
            loss = state.compute_recon_loss(model, p.batch, p.target_out, p.ci, p.weight_deltas)
        harms.append(loss.item() - p.ci_kl)
        state.step(state.get_grads(loss, retain_graph=True))
        if step % log_every == 0:
            record = dict(kappa=kappa, step=step, harm=harms[-1], seconds=time.time() - start)
            record.update({k: v for k, v in state.pop_log().items() if "/h." not in k})
            print({k: round(v, 5) if isinstance(v, float) else v for k, v in record.items()})
            with out.open("a") as fh:
                fh.write(json.dumps(record) + "\n")
    state.check_last_step_complete()
    assert p is not None
    q = {k: torch.sigmoid(h.detach()) for k, h in state.h.items()}
    most_likely = {k: (v > 0.5).float() for k, v in q.items()}
    with torch.no_grad(), bf16_autocast(enabled=bf16):
        harm_most_likely = adv_kl(model, p, most_likely).item() - p.ci_kl
    pi_top, pi_rest, _ = state.pi_values
    groups = state.groups()
    log_alpha = {s: la for s, la, _ in state.history}
    return dict(
        kappa=kappa,
        mean_forward_harm=statistics.mean(harms[harm_start:]),
        harm_most_likely_sources_end=harm_most_likely,
        kl_bar_over_kappa_last_50=statistics.mean(kl for _, _, kl in state.history[-50:]) / kappa,
        log_alpha_end=state.log_alpha,
        log_alpha_change_last_500=state.log_alpha - log_alpha[max(0, n_steps - 500)],
        n_rest_entries_q_above_half=int(
            sum((q[k][..., m] > 0.5).sum().item() for k, m in groups["rest"].items())
        ),
        n_top_entries_q_below_half=int(
            sum((q[k][..., m] < 0.5).sum().item() for k, m in groups["top"].items())
        ),
        n_rest_entries=int(sum(q[k][..., m].numel() for k, m in groups["rest"].items())),
        n_top_entries=int(sum(q[k][..., m].numel() for k, m in groups["top"].items())),
        pi_values=[pi_top, pi_rest],
        seconds=time.time() - start,
    )


def main(
    checkpoint: str = DEFAULT_CHECKPOINT,
    ci_rmsnorm: bool = False,
    n_steps: int = 2000,
    batch_size: int = 24,
    kappas: tuple[float, ...] = KAPPAS,
    bf16: bool = True,
    batches_path: str = DEFAULT_BATCHES,
    m_unseen: int = 4,
    out_path: str = "jack/outputs/f6_sac_kappa_sweep.jsonl",
    harm_start: int = 230,
    log_every: int = 50,
    seed: int = 0,
) -> dict[str, Any]:
    set_ci_rmsnorm(ci_rmsnorm)
    device = get_device()
    model, config = load_model(checkpoint, device)
    model.requires_grad_(False)
    assert isinstance(config.task_config, LMTaskConfig)
    batch_dims = (batch_size, config.task_config.max_seq_len)
    _, unseen_batches = load_batches(batches_path, m_unseen)
    with bf16_autocast(enabled=bf16):
        cis = [prepare(model, config, b[:batch_size].to(device)).ci for b in unseen_batches]
    fixed_ema = {
        k: torch.stack([c[k].float().flatten(0, -2).mean(0) for c in cis]).mean(0) for k in cis[0]
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("")
    arms = {}
    for kappa in kappas:
        arms[kappa] = run_arm(
            model,
            config,
            kappa,
            fixed_ema,
            n_steps,
            batch_dims,
            bf16,
            seed,
            harm_start,
            log_every,
            out,
        )
        print(json.dumps(arms[kappa], indent=1))
    chosen, reason = choose_kappa(arms)
    summary = dict(arms={str(k): a for k, a in arms.items()}, chosen_kappa=chosen, reason=reason)
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if torch.cuda.is_available():
        print(f"peak GPU memory allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    return summary


if __name__ == "__main__":
    fire.Fire(main)
