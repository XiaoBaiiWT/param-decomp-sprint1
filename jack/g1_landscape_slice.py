"""1D slices of the harm landscape (adversarial KL minus CI-masked KL) for two decompositions,
and the transfer and overlap of their worst batch-wide sparse-start masks."""

import json
from functools import partial
from pathlib import Path
from typing import Any

import fire
import matplotlib
import torch
from torch import Tensor

from jack.pgd_check import load_model
from jack.score_h3_h8 import pgd_batch_wide, start_sources
from jack.score_scopes import (
    DEFAULT_BATCHES,
    Prepared,
    adv_kl,
    load_batches,
    prepare,
    set_ci_rmsnorm,
)
from param_decomp.models.component_model import ComponentModel
from param_decomp.utils.distributed_utils import get_device
from param_decomp.utils.general_utils import bf16_autocast

matplotlib.use("Agg")
import matplotlib.pyplot as plt

Sources = dict[str, Tensor]
ARMS = {"B_T1": "#2a78d6", "B_Pool4": "#eb6834"}
TABLE_ALPHAS = (0.0, 0.1, 0.2, 0.5, 0.8, 1.0)


def harm(model: ComponentModel, p: Prepared, r: Sources, bf16: bool) -> float:
    with torch.no_grad(), bf16_autocast(enabled=bf16):
        return adv_kl(model, p, r).item() - p.ci_kl


def line(a: Sources, b: Sources, alpha: float) -> Sources:
    return {k: (1 - alpha) * a[k] + alpha * b[k] for k in a}


def overlap(a: Sources, b: Sources) -> dict[str, float]:
    x, y = (torch.cat([r[k].flatten().float() for k in r]) for r in (a, b))
    on_x, on_y = x > 0.5, y > 0.5
    return dict(
        cosine=torch.nn.functional.cosine_similarity(x, y, dim=0).item(),
        mean_l1=(x - y).abs().mean().item(),
        jaccard=((on_x & on_y).sum() / (on_x | on_y).sum()).item(),
    )


def worst_mask(
    name: str,
    model: ComponentModel,
    p: Prepared,
    start: str,
    seed: int,
    *,
    sparse_p: float,
    n_steps: int,
    step_size: float,
    bf16: bool,
) -> Sources:
    with bf16_autocast(enabled=bf16):
        r = start_sources(model, p, start, seed, sparse_p)
        _, kl, r = pgd_batch_wide(model, p, r, n_steps, step_size)
    print(f"{name} {start} start, seed {seed}: harm {kl - p.ci_kl:.3f}")
    return r


def live_particle(
    levels: str, model: ComponentModel, p: Prepared, device: str, bf16: bool
) -> tuple[Sources, dict[str, Any]]:
    """The saved training source as one (1, 1, C+1) particle: the mean over document slots, or the
    Pool-4 particle with the highest harm on `p`."""
    ckpt = torch.load(levels, map_location=device)
    if "doc" in ckpt:
        r = ckpt["doc"]["r"]
        slot0 = harm(model, p, {k: v[:1] for k, v in r.items()}, bf16)
        mean = {k: v.mean(0, keepdim=True) for k, v in r.items()}
        return mean, {"kind": "mean over document slots", "slot0_harm": slot0}
    particles = ckpt["pool4"]["particles"]
    harms = [harm(model, p, r, bf16) for r in particles]
    best = max(range(len(harms)), key=harms.__getitem__)
    return particles[best], {"kind": "pool4 particle", "index": best, "particle_harms": harms}


def plot(arms: dict[str, Any], cross: dict[str, Any], alphas: list[float], out_png: str) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for name, color in ARMS.items():
        curves = arms[name]["curves"]["unseen"]
        left.plot(
            alphas,
            curves["origin_to_sparse"],
            color=color,
            lw=2,
            label=f"{name}, to sparse-start mask",
        )
        left.plot(
            alphas,
            curves["origin_to_zero"],
            color=color,
            lw=2,
            ls="--",
            label=f"{name}, to zero-start mask",
        )
        y = curves["live_to_sparse"]
        right.plot(
            alphas, y, color=color, lw=2, label=f"{name}: live {y[0]:.1f}, peak {max(y):.1f}"
        )
    left.set(title="From all-zero sources to the worst mask found", xlabel="alpha")
    right.set(title="From the live training source to the worst sparse-start mask", xlabel="alpha")
    left.set_ylabel("harm on an unseen batch (KL above CI-masked)")
    note = (
        f"B_T1 mask on B_Pool4: {cross['B_T1_mask_on_B_Pool4']['unseen']:.1f}\n"
        f"B_Pool4 mask on B_T1: {cross['B_Pool4_mask_on_B_T1']['unseen']:.1f}\n"
        f"Jaccard overlap of the two masks: {cross['overlap']['jaccard']:.2f}"
    )
    right.text(0.02, 0.98, note, transform=right.transAxes, va="top", fontsize=8)
    for ax in (left, right):
        ax.grid(alpha=0.2, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    left.legend(frameon=False, fontsize=8)
    right.legend(frameon=False, fontsize=8, loc="center left")
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main(
    ckpt_t1: str,
    levels_t1: str,
    ckpt_pool4: str,
    levels_pool4: str,
    ci_rmsnorm: bool = True,
    n_steps: int = 640,
    step_size: float = 0.1,
    n_alphas: int = 51,
    k_sparse: int = 4,
    sparse_p: float = 0.05,
    bf16: bool = True,
    batches_path: str = DEFAULT_BATCHES,
    out_json: str = "jack/outputs/g1_landscape_slice.json",
    out_png: str = "jack/outputs/g1_landscape_slice.png",
    device: str | None = None,
) -> None:
    set_ci_rmsnorm(ci_rmsnorm)
    device = device or get_device()
    eval_batches, unseen_batches = load_batches(batches_path, 1)
    batches = {"eval": eval_batches[0], "unseen": unseen_batches[0]}
    alphas = [i / (n_alphas - 1) for i in range(n_alphas)]
    arms: dict[str, Any] = {}
    kept = {}
    for name, ckpt, levels in (
        ("B_T1", ckpt_t1, levels_t1),
        ("B_Pool4", ckpt_pool4, levels_pool4),
    ):
        model, config = load_model(ckpt, device)
        model.requires_grad_(False)
        with bf16_autocast(enabled=bf16):
            prepared = {k: prepare(model, config, b.to(device)) for k, b in batches.items()}
        p = prepared["eval"]

        search = partial(
            worst_mask,
            name,
            model,
            p,
            sparse_p=sparse_p,
            n_steps=n_steps,
            step_size=step_size,
            bf16=bf16,
        )

        sparse = [search("sparse", 100 + s) for s in range(k_sparse)]
        r_sparse = max(sparse, key=lambda r: harm(model, p, r, bf16))
        r_zero = search("zero", 0)
        r_live, live_info = live_particle(levels, model, p, device, bf16)
        origin = {k: torch.zeros_like(v) for k, v in r_sparse.items()}
        lines = {
            "origin_to_sparse": (origin, r_sparse),
            "origin_to_zero": (origin, r_zero),
            "live_to_sparse": (r_live, r_sparse),
        }
        arms[name] = {
            "checkpoint": ckpt,
            "ci_kl": {k: q.ci_kl for k, q in prepared.items()},
            "live": live_info,
            "curves": {
                k: {
                    label: [harm(model, q, line(a, b, x), bf16) for x in alphas]
                    for label, (a, b) in lines.items()
                }
                for k, q in prepared.items()
            },
        }
        kept[name] = (model, prepared, r_sparse)

    cross: dict[str, Any] = {"overlap": overlap(kept["B_T1"][2], kept["B_Pool4"][2])}
    for source, target in (("B_T1", "B_Pool4"), ("B_Pool4", "B_T1")):
        model, prepared, _ = kept[target]
        cross[f"{source}_mask_on_{target}"] = {
            k: harm(model, q, kept[source][2], bf16) for k, q in prepared.items()
        }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(dict(alphas=alphas, arms=arms, cross=cross), indent=1))
    plot(arms, cross, alphas, out_png)

    print("harm by alpha (nearest grid point)")
    print(f"{'arm, batch, line':<36}" + "".join(f"{a:>8}" for a in TABLE_ALPHAS))
    for name, arm in arms.items():
        for batch, curves in arm["curves"].items():
            for label, y in curves.items():
                cells = "".join(f"{y[round(a * (n_alphas - 1))]:8.2f}" for a in TABLE_ALPHAS)
                print(f"{f'{name}, {batch}, {label}':<36}" + cells)
    print(json.dumps(cross, indent=1))


if __name__ == "__main__":
    fire.Fire(main)
