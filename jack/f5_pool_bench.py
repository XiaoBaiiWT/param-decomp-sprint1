import itertools
import json
import statistics
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, override

import fire
import torch
from torch import Tensor

import jack.run_multilevel_ppgd as ml
from jack.pgd_check import load_model
from jack.pooling_test import ppgd_config, rho_summary, train_batches
from jack.score_scopes import (
    DEFAULT_BATCHES,
    Prepared,
    adv_kl,
    load_batches,
    prepare,
    set_ci_rmsnorm,
)
from param_decomp.configs import Config, LMTaskConfig
from param_decomp.models.batch_and_loss_fns import recon_loss_kl
from param_decomp.models.component_model import ComponentModel
from param_decomp.persistent_pgd import AdamPGDOptimizer
from param_decomp.utils.distributed_utils import get_device
from param_decomp.utils.general_utils import bf16_autocast

DEFAULT_T1 = "~/param_decomp_out/decompositions/p-ecb4b4a3/model_100000.pth"
K = 4
PARTICLE_P = 0.05


def initial_particles(state: ml.MultiLevelPPGDState, seed: int) -> list[dict[str, Tensor]]:
    """Particle 0 is all zeros; particles 1..K-1 are Bernoulli(PARTICLE_P), from seed + 10."""
    template = state.r[state.active_levels[0]]
    generator = torch.Generator().manual_seed(seed + 10)
    particles = [{k: torch.zeros(1, 1, r.shape[-1], device=r.device) for k, r in template.items()}]
    for _ in range(K - 1):
        particles.append(
            {
                k: (torch.rand(1, 1, r.shape[-1], generator=generator) < PARTICLE_P)
                .float()
                .to(r.device)
                for k, r in template.items()
            }
        )
    return [{k: v.requires_grad_(True) for k, v in p.items()} for p in particles]


class NoDeltaState(ml.MultiLevelPPGDState):
    @override
    def step(self, grads: dict[str, Tensor]) -> None:
        super().step(grads)
        with torch.no_grad():
            for r in self.r["batch"].values():
                r[..., -1] = 0.0


class Pool4Disjoint(ml.MultiLevelPPGDState):
    """K particles (K, 1, C+1), each attacking its own batch_size // K documents."""

    docs_per_particle: int = 1

    def init_particles(self, batch_size: int, seed: int) -> None:
        assert batch_size % K == 0
        self.docs_per_particle = batch_size // K
        particles = initial_particles(self, seed)
        with torch.no_grad():
            self.r["doc"] = {
                k: torch.cat([p[k] for p in particles]).requires_grad_(True) for k in particles[0]
            }
        self.optimizers["doc"] = self._new_optimizer("doc")
        self._reset_window()

    @override
    def get_effective_sources(self) -> dict[str, Tensor]:
        effective = {
            k: r.repeat_interleave(self.docs_per_particle, dim=0) for k, r in self.r["doc"].items()
        }
        self._last_effective = {k: v.detach() for k, v in effective.items()}
        if self._probe:
            return {k: v + self._probe[k] for k, v in effective.items()}
        return effective


class Pool4Sample1(ml.MultiLevelPPGDState):
    """K batch-wide particles with separate Adam states; step s uses and updates particle s % K."""

    particles: list[dict[str, Tensor]] = []  # noqa: RUF012
    particle_optimizers: list[AdamPGDOptimizer] = []  # noqa: RUF012

    def init_particles(self, seed: int) -> None:
        self.particles = initial_particles(self, seed)
        self.particle_optimizers = []
        for particle in self.particles:
            self.r["batch"] = particle
            self.particle_optimizers.append(self._new_optimizer("batch"))
        self.select(0)
        self._reset_window()

    def select(self, i: int) -> None:
        self.r["batch"] = self.particles[i]
        self.optimizers["batch"] = self.particle_optimizers[i]

    @override
    def update_lr(self, step: int, total_steps: int) -> None:
        self.select(step % K)
        super().update_lr(step, total_steps)


ARMS: dict[str, tuple[type[ml.MultiLevelPPGDState], str]] = {
    "per_document": (ml.MultiLevelPPGDState, "doc"),
    "batch_wide_zero": (ml.MultiLevelPPGDState, "batch"),
    "batch_wide_zero_no_delta": (NoDeltaState, "batch"),
    "pool4_disjoint": (Pool4Disjoint, "doc"),
    "pool4_sample1": (Pool4Sample1, "batch"),
}


def make_state(
    arm: str, model: ComponentModel, config: Config, batch_dims: tuple[int, int], seed: int
) -> ml.MultiLevelPPGDState:
    state_cls, level = ARMS[arm]
    torch.manual_seed(seed)
    state = state_cls(
        levels=[level],
        level_settings={level: dict(ml.DEFAULT_LEVEL_SETTINGS[level])},
        log_freq=10**9,
        module_to_c=model.module_to_c,
        batch_dims=batch_dims,
        device=next(model.parameters()).device,
        use_delta_component=config.use_delta_component,
        cfg=ppgd_config(),
        reconstruction_loss=recon_loss_kl,
    )
    if isinstance(state, Pool4Disjoint):
        state.init_particles(batch_dims[0], seed)
    if isinstance(state, Pool4Sample1):
        state.init_particles(seed)
    return state


def train_step(
    model: ComponentModel,
    state: ml.MultiLevelPPGDState,
    p: Prepared,
    step: int,
    n_steps: int,
) -> tuple[float, dict[str, Tensor], dict[str, Tensor]]:
    """One step in the training loop's order, lr held at its post-warm-up value. Returns the
    main-pass KL and the main update's sources and gradients."""
    state.update_lr(step, n_steps)
    for level, optimizer in state.optimizers.items():
        optimizer.set_lr(state._optimizer_cfgs[level].lr_schedule.start_val)
    state.warmup(model, p.batch, p.target_out, p.ci, p.weight_deltas)
    loss = state.compute_recon_loss(model, p.batch, p.target_out, p.ci, p.weight_deltas)
    grads = state.get_grads(loss, retain_graph=True)
    [level] = state.active_levels
    sources = {k: v.detach().clone() for k, v in state.r[level].items()}
    main_grads = {k: grads[f"{level}/{k}"].detach() for k in sources}
    state.step(grads)
    return loss.item(), sources, main_grads


def source_diagnostics(
    final: list[tuple[dict[str, Tensor], dict[str, Tensor]]],
) -> dict[str, float]:
    r = torch.cat([v.flatten() for sources, _ in final for v in sources.values()])
    g = torch.cat([v.flatten() for _, grads in final for v in grads.values()])
    at_0, at_1 = r <= 1e-6, r >= 1 - 1e-6
    return dict(
        frac_at_0=at_0.float().mean().item(),
        frac_at_1=at_1.float().mean().item(),
        frac_mid=(~at_0 & ~at_1).float().mean().item(),
        mean_r_delta=statistics.mean(
            v[..., -1].float().mean().item() for sources, _ in final for v in sources.values()
        ),
        frac_outward_locked=((at_0 & (g < 0)) | (at_1 & (g > 0))).float().mean().item(),
    )


def mean_particle_l1(particles: list[dict[str, Tensor]]) -> float:
    flat = [torch.cat([v.detach().flatten() for v in p.values()]) for p in particles]
    return statistics.mean((a - b).abs().sum().item() for a, b in itertools.combinations(flat, 2))


def run_arm(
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
    rho_start: int,
    out: Path,
) -> dict[str, Any]:
    n_groups = K if isinstance(state, Pool4Sample1) else 1
    sums: list[dict[str, Tensor]] = [{} for _ in range(n_groups)]
    sq_sums: list[dict[str, Tensor]] = [{} for _ in range(n_groups)]
    counts = [0] * n_groups
    final: dict[int, tuple[dict[str, Tensor], dict[str, Tensor]]] = {}
    harms: list[float] = []
    start = time.time()
    for step in range(n_steps + 1):
        group = step % n_groups
        with bf16_autocast(enabled=bf16):
            p = prepare(model, config, next(batches))
            assert p.batch.shape == batch_dims
            kl, sources, grads = train_step(model, state, p, step, n_steps)
        final[group] = (sources, grads)
        if step >= rho_start:
            harms.append(kl - p.ci_kl)
            counts[group] += 1
            for k, g in grads.items():
                g64 = g.double()
                sums[group][k] = sums[group].get(k, 0) + g64
                sq_sums[group][k] = sq_sums[group].get(k, 0) + g64**2
        if step % log_every == 0:
            record = dict(arm=arm, step=step, harm=kl - p.ci_kl, ci_kl=p.ci_kl, adv_kl=kl)
            record["seconds"] = time.time() - start
            print(record)
            with out.open("a") as fh:
                fh.write(json.dumps(record) + "\n")
    state.check_last_step_complete()

    def unseen_harm(sources: dict[str, Tensor]) -> float:
        with torch.no_grad(), bf16_autocast(enabled=bf16):
            return statistics.mean(adv_kl(model, u, sources).item() - u.ci_kl for u in unseen)

    summary: dict[str, Any] = dict(
        arm=arm,
        mean_harm_from_rho_start=statistics.mean(harms) if harms else None,
        rho=[
            rho_summary(s, sq, n, (n_steps - rho_start) // n_groups) if n > 1 else None
            for s, sq, n in zip(sums, sq_sums, counts, strict=True)
        ],
        sources=source_diagnostics(list(final.values())),
    )
    if isinstance(state, Pool4Sample1):
        per_particle = [unseen_harm(particle) for particle in state.particles]
        summary["carry_over_harm_unseen_per_particle"] = per_particle
        summary["carry_over_harm_unseen_mean"] = statistics.mean(per_particle)
        summary["carry_over_harm_unseen_max"] = max(per_particle)
        summary["particle_mean_pairwise_l1"] = mean_particle_l1(state.particles)
    else:
        sources = {k: v.detach() for k, v in state.get_effective_sources().items()}
        summary["carry_over_harm_unseen"] = unseen_harm(sources)
    if isinstance(state, Pool4Disjoint):
        summary["particle_mean_pairwise_l1"] = mean_particle_l1(
            [{k: v[i] for k, v in state.r["doc"].items()} for i in range(K)]
        )
    summary["seconds"] = time.time() - start
    return summary


def main(
    checkpoint: str = DEFAULT_T1,
    ci_rmsnorm: bool = True,
    n_steps: int = 2000,
    batch_size: int = 24,
    m_unseen: int = 4,
    arms: str = ",".join(ARMS),
    bf16: bool = True,
    train_split: str = "train",
    batches_path: str = DEFAULT_BATCHES,
    out_path: str = "jack/outputs/f5_pool_T1s0.jsonl",
    log_every: int = 50,
    rho_start: int = 230,
    seed: int = 0,
    device: str | None = None,
) -> dict[str, Any]:
    """F5 against a frozen decomposition, with the Pool-4 arms."""
    set_ci_rmsnorm(ci_rmsnorm)
    device = device or get_device()
    model, config = load_model(str(Path(checkpoint).expanduser()), device)
    model.requires_grad_(False)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    assert isinstance(config.task_config, LMTaskConfig)
    batch_dims = (batch_size, config.task_config.max_seq_len)
    _, unseen_batches = load_batches(batches_path, m_unseen)
    with bf16_autocast(enabled=bf16):
        unseen = [prepare(model, config, b[:batch_size].to(device)) for b in unseen_batches]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("")

    summaries: dict[str, Any] = {}
    for arm in arms.split(","):
        state = make_state(arm, model, config, batch_dims, seed)
        batches = train_batches(config, batch_size, train_split, device)
        summaries[arm] = run_arm(
            model,
            config,
            arm,
            state,
            batches,
            unseen,
            n_steps,
            batch_dims,
            bf16,
            log_every,
            rho_start,
            out,
        )
        print(arm, json.dumps(summaries[arm], indent=1))
        out.with_suffix(".summary.json").write_text(json.dumps(summaries, indent=1))
    after = model.state_dict()
    max_change = max((after[k] - v).abs().max().item() for k, v in before.items())
    assert max_change == 0, f"decomposition changed by {max_change}"
    summaries["decomposition_max_abs_change"] = max_change
    out.with_suffix(".summary.json").write_text(json.dumps(summaries, indent=1))
    if torch.cuda.is_available():
        print(f"peak GPU memory allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    return summaries


if __name__ == "__main__":
    fire.Fire(main)
