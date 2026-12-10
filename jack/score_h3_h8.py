import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

import fire
import torch
from torch import Tensor

from jack.pgd_check import load_model
from jack.score_scopes import (
    DEFAULT_BATCHES,
    Prepared,
    adv_kl,
    carry_over_harm,
    load_batches,
    prepare,
    random_sources,
    set_ci_rmsnorm,
)
from param_decomp.models.component_model import ComponentModel
from param_decomp.utils.distributed_utils import get_device
from param_decomp.utils.general_utils import bf16_autocast


def pgd_batch_wide(
    model: ComponentModel,
    p: Prepared,
    r_dict: dict[str, Tensor],
    n_steps: int,
    step_size: float,
    freeze_delta: bool = False,
) -> tuple[float, float, dict[str, Tensor]]:
    """score_scopes.pgd on one (1, 1, C+1) level; with freeze_delta the weight-delta source stays 0."""
    leaves = list(r_dict.values())
    first = None
    for _ in range(n_steps):
        with torch.enable_grad():
            loss = adv_kl(model, p, r_dict)
        first = loss.item() if first is None else first
        grads = torch.autograd.grad(loss, leaves)
        with torch.no_grad():
            for r, g in zip(leaves, grads, strict=True):
                r.add_(step_size * g.sign())
                r.clamp_(0.0, 1.0)
                if freeze_delta:
                    r[..., -1] = 0.0
    assert first is not None
    with torch.no_grad():
        final = adv_kl(model, p, r_dict).item()
    return first, final, {k: v.detach() for k, v in r_dict.items()}


def start_sources(
    model: ComponentModel, p: Prepared, start_type: str, seed: int, sparse_p: float
) -> dict[str, Tensor]:
    if start_type == "uniform":
        return random_sources(model, p, (1, 1), seed)
    assert p.weight_deltas is not None
    sizes = {k: model.module_to_c[k] + 1 for k in model.target_module_paths}
    device = p.batch.device
    if start_type == "sparse":
        torch.manual_seed(seed)
        r = {k: (torch.rand(1, 1, n, device=device) < sparse_p).float() for k, n in sizes.items()}
    else:
        r = {k: torch.zeros(1, 1, n, device=device) for k, n in sizes.items()}
    return {k: v.requires_grad_(True) for k, v in r.items()}


def summarise(rows: list[dict[str, Any]], start_types: list[str]) -> dict[str, dict[str, float]]:
    summary = {}
    for start_type in start_types:
        mine = [r for r in rows if r["start_type"] == start_type]
        batches = [[r for r in mine if r["batch"] == b] for b in sorted({r["batch"] for r in mine})]
        worst = [max(rs, key=lambda r: r["harm"]) for rs in batches]
        summary[start_type] = dict(
            median_max_harm=statistics.median(w["harm"] for w in worst),
            median_median_harm=statistics.median(
                statistics.median(r["harm"] for r in rs) for rs in batches
            ),
            mean_carry_over_worst_start=statistics.mean(w["carry_over"] for w in worst),
        )
        if start_type == "uniform":
            for bar in (10, 15):
                summary[start_type][f"frac_starts_gt_{bar}"] = sum(
                    r["harm"] > bar for r in mine
                ) / len(mine)
    return summary


def main(
    checkpoint: str,
    ci_rmsnorm: bool = True,
    k_uniform: int = 32,
    k_sparse: int = 4,
    sparse_p: float = 0.05,
    n_steps: int = 640,
    step_size: float = 0.1,
    m_unseen: int = 4,
    bf16: bool = True,
    batches_path: str = DEFAULT_BATCHES,
    out_path: str = "jack/outputs/h3_h8.csv",
    device: str | None = None,
) -> dict[str, dict[str, float]]:
    """Batch-wide PGD from uniform, sparse, zero and zero-without-weight-delta starts."""
    set_ci_rmsnorm(ci_rmsnorm)
    device = device or get_device()
    model, config = load_model(checkpoint, device)
    model.requires_grad_(False)
    eval_batches, unseen_batches = load_batches(batches_path, m_unseen)
    with bf16_autocast(enabled=bf16):
        prepared = [prepare(model, config, b.to(device)) for b in eval_batches]
        unseen = [prepare(model, config, b.to(device)) for b in unseen_batches]

    starts = (
        [("uniform", s) for s in range(k_uniform)]
        + [("sparse", 100 + s) for s in range(k_sparse)]
        + [("zero", 0), ("zero_no_delta", 0)]
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for b, p in enumerate(prepared):
        for start_type, seed in starts:
            t = time.time()
            with bf16_autocast(enabled=bf16):
                r = start_sources(model, p, start_type, seed, sparse_p)
                _, kl, r = pgd_batch_wide(
                    model, p, r, n_steps, step_size, start_type == "zero_no_delta"
                )
                harm = kl - p.ci_kl
                unseen_harms = [carry_over_harm(model, u, r) for u in unseen]
            entries = torch.cat([v.flatten() for v in r.values()])
            rows.append(
                dict(
                    start_type=start_type,
                    seed=seed,
                    batch=b,
                    ci_kl=p.ci_kl,
                    adv_kl=kl,
                    harm=harm,
                    harm_unseen_mean=statistics.mean(unseen_harms),
                    carry_over=statistics.mean(h / harm for h in unseen_harms),
                    final_frac_0=(entries <= 1e-6).float().mean().item(),
                    final_frac_1=(entries >= 1 - 1e-6).float().mean().item(),
                    final_mean_r_delta=statistics.mean(
                        v[..., -1].mean().item() for v in r.values()
                    ),
                    seconds=time.time() - t,
                )
            )
            print({k: round(v, 5) if isinstance(v, float) else v for k, v in rows[-1].items()})
            with out.open("w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    summary = summarise(rows, list(dict.fromkeys(s for s, _ in starts)))
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    fire.Fire(main)
