"""F4: the T1 training adversary (per-document) against frozen s-eab2ace8 at several Langevin
temperatures, each arm quenched to T = 0 for its last steps, with the null prediction."""

import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import fire
import torch
from torch import Tensor

from jack.pgd_check import load_model
from jack.pooling_test import make_state, train_batches
from jack.score_scopes import (
    DEFAULT_BATCHES,
    DEFAULT_CHECKPOINT,
    adv_kl,
    load_batches,
    prepare,
    set_ci_rmsnorm,
)
from param_decomp.configs import LMTaskConfig
from param_decomp.utils.distributed_utils import get_device
from param_decomp.utils.general_utils import bf16_autocast

TEMPS = (0.0, 0.005, 0.015, 0.05, 0.15)
RHO_ROWS = (0.1, 0.3, 1.0, 3.0)
# Predicted forward-pass harm lost per entry, in units of sigma_c, for T = 0.005, 0.015, 0.05, 0.15.
HARM_LOST = {
    0.005: (0.005, 0.005, 0.005, 0.005),
    0.015: (0.012, 0.016, 0.017, 0.025),
    0.05: (0.024, 0.048, 0.059, 0.112),
    0.15: (0.032, 0.094, 0.180, 0.384),
}
# Predicted fraction of sources on a bound, for T = 0, 0.005, 0.015, 0.05, 0.15.
ON_BOUND = {
    0.0: (0.13, 0.37, 0.85, 1.00),
    0.005: (0.09, 0.25, 0.59, 0.77),
    0.015: (0.07, 0.18, 0.42, 0.56),
    0.05: (0.05, 0.12, 0.27, 0.36),
    0.15: (0.05, 0.08, 0.17, 0.22),
}


def lookup(rho: Tensor, row_values: tuple[float, ...], scale_below: bool = True) -> Tensor:
    """Piecewise linear in log rho between the rows; below 0.1 the 0.1 row times rho / 0.1; above 3
    the 3 row."""
    x = torch.tensor([math.log(r) for r in RHO_ROWS], dtype=rho.dtype, device=rho.device)
    y = torch.tensor(row_values, dtype=rho.dtype, device=rho.device)
    log_rho = rho.clamp(RHO_ROWS[0], RHO_ROWS[-1]).log()
    i = torch.searchsorted(x, log_rho).clamp(1, len(x) - 1)
    w = (log_rho - x[i - 1]) / (x[i] - x[i - 1])
    out = y[i - 1] + w * (y[i] - y[i - 1])
    return torch.where(rho < RHO_ROWS[0], y[0] * rho / RHO_ROWS[0], out) if scale_below else out


def choose_temperature(quench: dict[float, float]) -> tuple[float, str]:
    """Among T > 0 with quench harm >= 1.2 x T = 0's, the smallest T within 10% of the best of them;
    otherwise 0.015."""
    good = {t: h for t, h in quench.items() if t > 0 and h >= 1.2 * quench[0.0]}
    if not good:
        return 0.015, "no T > 0 reached 1.2 x T = 0's quench harm: default 0.015"
    best = max(good.values())
    chosen = min(t for t, h in good.items() if h >= 0.9 * best)
    return chosen, f"T > 0 with quench harm >= 1.2 x T = 0's: {sorted(good)}; best {best:.4f}"


def run_arm(
    model: Any,
    config: Any,
    temp: float,
    unseen: list[Any],
    n_steps: int,
    quench_step: int,
    batch_dims: tuple[int, int],
    bf16: bool,
    seed: int,
    rho_window: tuple[int, int],
    log_every: int,
    out: Path,
) -> tuple[dict[str, Any], Tensor, Tensor]:
    state = make_state(model, config, ["doc"], batch_dims, log_every, seed, None)
    state.langevin_T = temp
    lr = state._optimizer_cfgs["doc"].lr_schedule.start_val
    batches = train_batches(config, batch_dims[0], "train", str(next(model.parameters()).device))
    harms: list[float] = []
    on_bound: list[float] = []
    sums: dict[str, Tensor] = {}
    sq_sums: dict[str, Tensor] = {}
    n_rho = 0
    start = time.time()
    for step in range(n_steps + 1):
        if step == quench_step:
            state.langevin_T = 0.0
        state.update_lr(step, n_steps)
        state.optimizers["doc"].set_lr(lr)
        with bf16_autocast(enabled=bf16):
            p = prepare(model, config, next(batches))
            state.warmup(model, p.batch, p.target_out, p.ci, p.weight_deltas)
            loss = state.compute_recon_loss(model, p.batch, p.target_out, p.ci, p.weight_deltas)
        harms.append(loss.item() - p.ci_kl)
        grads = state.get_grads(loss, retain_graph=True)
        if rho_window[0] <= step < rho_window[1]:
            n_rho += 1
            for k, g in grads.items():
                per_slot = batch_dims[0] * g.detach().double()  # d L_b / d r_b
                sums[k] = sums.get(k, 0) + per_slot
                sq_sums[k] = sq_sums.get(k, 0) + per_slot**2
        state.step(grads)
        r = state.r["doc"]
        on_bound.append(
            sum(((v == 0) | (v == 1)).sum().item() for v in r.values())
            / sum(v.numel() for v in r.values())
        )
        if step % log_every == 0:
            record = dict(T=temp, step=step, harm=harms[-1], on_bound=on_bound[-1])
            record.update({k: v for k, v in state.pop_log().items() if "/h." not in k})
            record["seconds"] = time.time() - start
            print({k: round(v, 5) if isinstance(v, float) else v for k, v in record.items()})
            with out.open("a") as fh:
                fh.write(json.dumps(record) + "\n")
    state.check_last_step_complete()
    sources = {k: v.detach() for k, v in state.get_effective_sources().items()}
    with torch.no_grad(), bf16_autocast(enabled=bf16):
        unseen_harm = statistics.mean(adv_kl(model, u, sources).item() - u.ci_kl for u in unseen)
    mean = torch.cat([s.flatten(1) for s in sums.values()], dim=1) / n_rho  # (B, entries)
    var = (torch.cat([s.flatten(1) for s in sq_sums.values()], dim=1) - n_rho * mean**2) / (
        n_rho - 1
    )
    sigma = var.clamp(min=0).sqrt()
    rho = torch.where(sigma > 0, mean.abs() / sigma, torch.zeros_like(sigma))
    valid = sigma > 0
    final_harm = statistics.mean(harms[-50:])
    summary = dict(
        T=temp,
        forward_harm_230_1500=statistics.mean(harms[rho_window[0] : quench_step]),
        forward_harm_230_end=statistics.mean(harms[rho_window[0] :]),
        quench_harm_1950_2000=statistics.mean(harms[n_steps - 50 :]),
        carry_over_unseen_harm=unseen_harm,
        carry_over_ratio=unseen_harm / final_harm,
        on_bound_1000_1500=statistics.mean(on_bound[max(0, quench_step - 500) : quench_step]),
        rho_median=rho[valid].median().item(),
        rho_p90=rho[valid].quantile(0.9).item(),
        seconds=time.time() - start,
    )
    return summary, rho, sigma


def main(
    checkpoint: str = DEFAULT_CHECKPOINT,
    ci_rmsnorm: bool = False,
    n_steps: int = 2000,
    quench_step: int = 1500,
    batch_size: int = 24,
    m_unseen: int = 4,
    temps: tuple[float, ...] = TEMPS,
    bf16: bool = True,
    batches_path: str = DEFAULT_BATCHES,
    out_path: str = "jack/outputs/f4_temperature_sweep.jsonl",
    rho_start: int = 230,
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
        unseen = [prepare(model, config, b[:batch_size].to(device)) for b in unseen_batches]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("")
    assert temps[0] == 0.0
    arms: dict[float, dict[str, Any]] = {}
    null_rho = null_sigma = None
    for temp in temps:
        arms[temp], rho, sigma = run_arm(
            model,
            config,
            temp,
            unseen,
            n_steps,
            quench_step,
            batch_dims,
            bf16,
            seed,
            (rho_start, quench_step),
            log_every,
            out,
        )
        if temp == 0.0:
            null_rho, null_sigma = rho, sigma
        assert null_rho is not None and null_sigma is not None
        if temp > 0:
            arms[temp]["predicted_drop"] = (
                (null_sigma * lookup(null_rho, HARM_LOST[temp])).sum(1).mean().item()
            )
            arms[temp]["measured_drop"] = (
                arms[0.0]["forward_harm_230_1500"] - arms[temp]["forward_harm_230_1500"]
            )
        arms[temp]["predicted_on_bound"] = (
            lookup(null_rho, ON_BOUND[temp]).clamp(max=1).mean().item()
        )
        print(json.dumps(arms[temp], indent=1))
    assert null_rho is not None
    null_on_bound = {
        str(t): dict(
            lower=lookup(null_rho, ON_BOUND[t]).clamp(max=1).mean().item(),
            upper=lookup(null_rho, ON_BOUND[t], scale_below=False).clamp(max=1).mean().item(),
        )
        for t in TEMPS
    }
    chosen, reason = choose_temperature({t: a["quench_harm_1950_2000"] for t, a in arms.items()})
    summary = dict(
        arms={str(t): a for t, a in arms.items()},
        predicted_on_bound_from_T0_arm=null_on_bound,
        chosen_T=chosen,
        reason=reason,
    )
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if torch.cuda.is_available():
        print(f"peak GPU memory allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    return summary


if __name__ == "__main__":
    fire.Fire(main)
