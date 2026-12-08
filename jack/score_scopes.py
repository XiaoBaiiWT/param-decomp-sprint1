import csv
import itertools
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import fire
import torch
from torch import Tensor

from jack.check_without_ci_rmsnorm import forward_without_rmsnorm
from jack.pgd_check import load_model
from param_decomp.configs import Config, LMTaskConfig
from param_decomp.data import (
    DatasetConfig,
    create_data_loader,
    input_ids_collate_fn,
    loop_dataloader,
)
from param_decomp.metrics.pgd_utils import _forward_with_adv_sources
from param_decomp.models.batch_and_loss_fns import recon_loss_kl
from param_decomp.models.component_model import ComponentModel
from param_decomp.models.components import GlobalSharedTransformerCiFn, make_mask_infos
from param_decomp.routing import AllLayersRouter
from param_decomp.utils.component_utils import calc_ci_l_zero
from param_decomp.utils.distributed_utils import get_device
from param_decomp.utils.general_utils import bf16_autocast

DEFAULT_CHECKPOINT = str(Path.home() / "goodfire/s-eab2ace8_local/model_400000.pth")
DEFAULT_BATCHES = "jack/outputs/scoring_batches.pt"
SWEEP_JSONL = "jack/outputs/task3_pgd_constant_step.jsonl"
N_EVAL_BATCHES = 5
SCOPES = ("per_position", "per_document", "batch_wide", "combined", "staged")
STAGED_FRACTIONS = (0.25, 0.5, 0.75)


def set_ci_rmsnorm(ci_rmsnorm: bool) -> None:
    if not ci_rmsnorm:
        GlobalSharedTransformerCiFn.forward = forward_without_rmsnorm


def build_batches(config: Config, n: int) -> list[Tensor]:
    """The final-evaluation batches of `config`'s run (as jack/pgd_check.py) and the ones after them."""
    task_config = config.task_config
    assert isinstance(task_config, LMTaskConfig)
    eval_loader, _ = create_data_loader(
        dataset_config=DatasetConfig(
            name=task_config.dataset_name,
            hf_tokenizer_path=config.tokenizer_name,
            split=task_config.eval_data_split,
            n_ctx=task_config.max_seq_len,
            is_tokenized=task_config.is_tokenized,
            streaming=task_config.streaming,
            column_name=task_config.column_name,
            shuffle_each_epoch=task_config.shuffle_each_epoch,
            seed=task_config.dataset_seed,
        ),
        batch_size=config.eval_batch_size,
        buffer_size=task_config.buffer_size,
        global_seed=config.seed + 1,
        collate_fn=input_ids_collate_fn,
    )
    n_skip = (config.steps // config.eval_freq) * config.n_eval_steps
    return list(itertools.islice(loop_dataloader(eval_loader), n_skip, n_skip + n))


def load_batches(path: str, n_unseen: int) -> tuple[list[Tensor], list[Tensor]]:
    """Evaluation and carry-over batches, built from s-eab2ace8's run the first time, then reused."""
    if not Path(path).exists():
        _, config = load_model(DEFAULT_CHECKPOINT, "cpu")
        batches = build_batches(config, N_EVAL_BATCHES + n_unseen)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"eval": batches[:N_EVAL_BATCHES], "unseen": batches[N_EVAL_BATCHES:]}, path)
    saved = torch.load(path)
    assert len(saved["unseen"]) >= n_unseen, f"{path} holds {len(saved['unseen'])} unseen batches"
    return saved["eval"], saved["unseen"][:n_unseen]


@dataclass
class Prepared:
    batch: Tensor
    target_out: Tensor
    ci: dict[str, Tensor]
    weight_deltas: dict[str, Tensor] | None
    ci_kl: float
    l0: dict[str, float]


def prepare(model: ComponentModel, config: Config, batch: Tensor) -> Prepared:
    with torch.no_grad():
        target = model(batch, cache_type="input")
        ci = model.calc_causal_importances(
            pre_weight_acts=target.cache, detach_inputs=False, sampling=config.sampling
        ).lower_leaky
        weight_deltas = model.calc_weight_deltas() if config.use_delta_component else None
        ci_sum, ci_n = recon_loss_kl(model(batch, mask_infos=make_mask_infos(ci)), target.output)
    return Prepared(
        batch=batch,
        target_out=target.output,
        ci=ci,
        weight_deltas=weight_deltas,
        ci_kl=(ci_sum / ci_n).item(),
        l0={k: calc_ci_l_zero(v, config.ci_alive_threshold) for k, v in ci.items()},
    )


def adv_kl(model: ComponentModel, p: Prepared, sources: dict[str, Tensor]) -> Tensor:
    batch_dims = next(iter(p.ci.values())).shape[:-1]
    sum_loss, n = _forward_with_adv_sources(
        model=model,
        batch=p.batch,
        adv_sources=sources,
        ci=p.ci,
        weight_deltas=p.weight_deltas,
        routing_masks=AllLayersRouter().get_masks(
            module_names=model.target_module_paths, mask_shape=batch_dims
        ),
        target_out=p.target_out,
        batch_dims=batch_dims,
        reconstruction_loss=recon_loss_kl,
    )
    return sum_loss / n


def effective(levels: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    return {k: sum(level[k] for level in levels) for k in levels[0]}  # pyright: ignore[reportReturnType]


def project(levels: list[dict[str, Tensor]]) -> None:
    """Step 2's nested projection: each level within [-(sum below), 1 - (sum below)]."""
    below: dict[str, Tensor] = {}
    for level in levels:
        for k, r in level.items():
            if k in below:
                r.clamp_(min=-below[k], max=1 - below[k])
                below[k] = below[k] + r
            else:
                r.clamp_(0.0, 1.0)
                below[k] = r.clone()


def pgd(
    model: ComponentModel,
    p: Prepared,
    levels: list[dict[str, Tensor]],
    n_steps: int,
    step_sizes: list[float],
) -> tuple[float | None, float]:
    """Sign-gradient PGD as in param_decomp/metrics/pgd_utils.py:_run_pgd_loop, one step per level,
    then the nested projection. Returns (KL before the first step, KL after the last step)."""
    leaves = [r for level in levels for r in level.values()]
    sizes = [s for level, s in zip(levels, step_sizes, strict=True) for _ in level]
    first = None
    for _ in range(n_steps):
        with torch.enable_grad():
            loss = adv_kl(model, p, effective(levels))
        first = loss.item() if first is None else first
        grads = torch.autograd.grad(loss, leaves)
        with torch.no_grad():
            for r, g, s in zip(leaves, grads, sizes, strict=True):
                r.add_(s * g.sign())
            project(levels)
    with torch.no_grad():
        final = adv_kl(model, p, effective(levels)).item()
    return first, final


def random_sources(
    model: ComponentModel, p: Prepared, shape: tuple[int, int], seed: int
) -> dict[str, Tensor]:
    """As pgd_utils._init_adv_sources with init 'random': torch.rand per matrix, in order."""
    torch.manual_seed(seed)
    extra = 0 if p.weight_deltas is None else 1
    return {
        k: torch.rand(*shape, model.module_to_c[k] + extra, device=p.batch.device).requires_grad_(
            True
        )
        for k in model.target_module_paths
    }


def run_scope(
    model: ComponentModel,
    p: Prepared,
    scope: str,
    seed: int,
    n_steps: int,
    step_size: float,
    f: float | None = None,
) -> tuple[float, dict[str, Tensor]]:
    """Fresh PGD at one scope from one random start. Returns (final KL, final effective sources)."""
    B, T = p.batch.shape
    shapes = {"per_position": (B, T), "per_document": (B, 1), "batch_wide": (1, 1)}
    match scope:
        case "per_position" | "per_document" | "batch_wide":
            levels = [random_sources(model, p, shapes[scope], seed)]
            _, kl = pgd(model, p, levels, n_steps, [step_size])
        case "combined":
            r_batch = random_sources(model, p, (1, 1), seed)
            r_doc = {
                k: torch.zeros(B, 1, v.shape[-1], device=v.device).requires_grad_(True)
                for k, v in r_batch.items()
            }
            levels = [r_batch, r_doc]
            _, kl = pgd(model, p, levels, n_steps, [step_size, step_size])
        case "staged":
            assert f is not None
            n_doc = round(f * n_steps)
            doc = [random_sources(model, p, (B, 1), seed)]
            pgd(model, p, doc, n_doc, [step_size])
            levels = [
                {
                    k: v.detach().expand(B, T, -1).clone().requires_grad_(True)
                    for k, v in doc[0].items()
                }
            ]
            _, kl = pgd(model, p, levels, n_steps - n_doc, [step_size])
        case _:
            raise ValueError(scope)
    return kl, {k: v.detach() for k, v in effective(levels).items()}


def carry_over_harm(model: ComponentModel, p: Prepared, sources: dict[str, Tensor]) -> float:
    with torch.no_grad():
        return adv_kl(model, p, sources).item() - p.ci_kl


def scorer_check(
    model: ComponentModel,
    config: Config,
    eval_batches: list[Tensor],
    n_steps: int,
    step_size: float,
    bf16: bool,
) -> None:
    sweep = {
        (r["seed"], r["batch"]): r["kl"]
        for r in map(json.loads, Path(SWEEP_JSONL).read_text().splitlines())
        if r["n_steps"] == n_steps
    }
    ours = {}
    print("seed | batch | KL ours | KL 14 Nov | difference")
    for seed in (0, 1, 2):
        for b, batch in enumerate(eval_batches):
            with bf16_autocast(enabled=bf16):
                p = prepare(model, config, batch)
                ours[seed, b], _ = run_scope(model, p, "batch_wide", seed, n_steps, step_size)
            print(
                f"{seed} | {b} | {ours[seed, b]:.6f} | {sweep[seed, b]:.6f} | {ours[seed, b] - sweep[seed, b]:+.2e}"
            )
    for name, kls in (("ours", list(ours.values())), ("14 Nov", list(sweep.values()))):
        print(
            f"{name}: {sum(k > 0.6 for k in kls)} of {len(kls)} above 0.6, median {statistics.median(kls):.6f}"
        )


def main(
    checkpoint: str = DEFAULT_CHECKPOINT,
    ci_rmsnorm: bool = False,
    k_starts: int = 8,
    n_steps: int = 640,
    step_size: float = 0.1,
    m_unseen: int = 4,
    scopes: str = ",".join(SCOPES),
    staged_fractions: str = ",".join(map(str, STAGED_FRACTIONS)),
    bf16: bool = True,
    batches_path: str = DEFAULT_BATCHES,
    out_path: str = "jack/outputs/score_scopes.csv",
    check: bool = False,
    device: str | None = None,
) -> dict[str, dict[str, object]]:
    """F3 five-scope evaluation of a fixed decomposition (`checkpoint`: a model_{step}.pth).
    With --check, the scorer check: batch-wide, seeds 0-2, compared with the 14 Nov sweep."""
    set_ci_rmsnorm(ci_rmsnorm)
    device = device or get_device()
    model, config = load_model(checkpoint, device)
    model.requires_grad_(False)
    eval_batches, unseen_batches = load_batches(batches_path, m_unseen)
    eval_batches = [b.to(device) for b in eval_batches]
    if check:
        scorer_check(model, config, eval_batches, n_steps, step_size, bf16)
        return {}

    with bf16_autocast(enabled=bf16):
        prepared = [prepare(model, config, b) for b in eval_batches]
        unseen = [prepare(model, config, b.to(device)) for b in unseen_batches]
    l0 = {k: statistics.mean(p.l0[k] for p in prepared) for k in model.target_module_paths}
    print("L0 per matrix (mean over evaluation batches):", {k: round(v, 2) for k, v in l0.items()})
    print(
        f"L0 total over matrices: {sum(l0.values()):.2f}; CI-masked KL per batch: {[round(p.ci_kl, 4) for p in prepared]}"
    )

    runs = [(s, None) for s in scopes.split(",") if s != "staged"]
    if "staged" in scopes.split(","):
        runs += [("staged", float(f)) for f in str(staged_fractions).split(",")]
    rows = []
    for (scope, f), (b, p) in itertools.product(runs, enumerate(prepared)):
        for seed in range(k_starts):
            t = time.time()
            with bf16_autocast(enabled=bf16):
                kl, sources = run_scope(model, p, scope, seed, n_steps, step_size, f)
                harm = kl - p.ci_kl
                unseen_harms = [carry_over_harm(model, u, sources) for u in unseen]
            rows.append(
                dict(
                    scope=scope,
                    f=f,
                    batch=b,
                    start=seed,
                    ci_kl=p.ci_kl,
                    adv_kl=kl,
                    harm=harm,
                    harm_unseen_mean=statistics.mean(unseen_harms) if unseen else None,
                    carry_over=statistics.mean(h / harm for h in unseen_harms) if unseen else None,
                    seconds=time.time() - t,
                )
            )
            print({k: round(v, 5) if isinstance(v, float) else v for k, v in rows[-1].items()})

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, dict[str, object]] = {}
    for scope, f in runs:
        name = scope if f is None else f"{scope}_f{f}"
        per_batch = [
            [r for r in rows if (r["scope"], r["f"], r["batch"]) == (scope, f, b)]
            for b in range(len(prepared))
        ]
        worst = [max(rs, key=lambda r: r["harm"]) for rs in per_batch]
        summary[name] = dict(
            worst_harm_per_batch=[w["harm"] for w in worst],
            median_worst_harm=statistics.median(w["harm"] for w in worst),
            carry_over_worst_start=statistics.mean(w["carry_over"] for w in worst)
            if unseen
            else None,
            carry_over_mean_over_starts=statistics.mean(
                r["carry_over"] for rs in per_batch for r in rs
            )
            if unseen
            else None,
        )
    summary["l0"] = dict(per_matrix=l0, total=sum(l0.values()))
    Path(out_path).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if torch.cuda.is_available():
        print(f"peak GPU memory allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    return summary


if __name__ == "__main__":
    fire.Fire(main)
