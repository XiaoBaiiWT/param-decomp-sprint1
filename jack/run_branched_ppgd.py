import json
import math
import statistics
from itertools import combinations
from pathlib import Path
from typing import Any, ClassVar, override

import fire
import torch
import yaml
from torch import Tensor

import jack.run_multilevel_ppgd as ml
import param_decomp.persistent_pgd as persistent_pgd
import param_decomp.run_param_decomp as rpd
from param_decomp.configs import AdamPGDConfig
from param_decomp.metrics.pgd_utils import _forward_with_adv_sources
from param_decomp.models.batch_and_loss_fns import recon_loss_kl
from param_decomp.models.component_model import ComponentModel
from param_decomp.routing import AllLayersRouter
from param_decomp.utils.general_utils import get_scheduled_value


def max_abs_diff(a: dict[str, Tensor], b: dict[str, Tensor]) -> float:
    assert a.keys() == b.keys()
    return max((a[k].float() - b[k].float()).abs().max().item() for k in a)


class ResumedComponentModel(ComponentModel):
    """ComponentModel that loads `checkpoint` right after construction."""

    checkpoint: ClassVar[Path]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        saved = torch.load(self.checkpoint, map_location="cpu")
        self.load_state_dict(saved, strict=True)
        diff = max_abs_diff(self.state_dict(), saved)
        assert diff == 0, f"loaded weights differ from {self.checkpoint} by {diff}"
        print(f"resumed decomposition from {self.checkpoint}")


class ResumedPPGDState(ml.MultiLevelPPGDState):
    """The multi-level state, optionally starting from a saved ppgd_levels file."""

    ppgd_checkpoint: ClassVar[Path | None] = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.ppgd_checkpoint is not None:
            self.load_checkpoint(torch.load(self.ppgd_checkpoint, map_location="cpu"))
            print(f"resumed persistent sources from {self.ppgd_checkpoint}")


class Pool4DisjointPPGDState(ml.MultiLevelPPGDState):
    """K batch-wide particles (1, 1, C+1), each with its own Adam state, attacking its own
    batch_size // K documents. Every `reset_every` steps the particle with the lowest mean main-pass
    KL on its documents is redrawn. With `burst_steps` > 0, the redrawn particle first takes that
    many sign-PGD steps on the whole next batch, with the model frozen."""

    settings: ClassVar[dict[str, float]]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        s = self.settings
        self.k_particles = int(s["k_particles"])
        self.sparse_p = s["sparse_p"]
        self.reset_every = int(s["reset_every"])
        batch_size = kwargs["batch_dims"][0]
        assert batch_size % self.k_particles == 0
        self.batch_size = batch_size
        self.docs_per_particle = batch_size // self.k_particles
        cfg = kwargs["cfg"]
        self._particle_cfg = AdamPGDConfig(
            beta1=s["beta1"],
            beta2=s["beta2"],
            eps=cfg.optimizer.eps,
            lr_schedule=cfg.optimizer.lr_schedule.model_copy(update={"start_val": s["lr"]}),
        )
        self.generator = torch.Generator().manual_seed(kwargs.get("noise_seed", 0) + 10)
        self._device = kwargs["device"]
        self._sizes = {k: shape[-1] for k, shape in self._per_position_shape.items()}
        self.r, self.optimizers, self._window = {}, {}, {}
        zeros = {
            k: torch.zeros(1, 1, n, device=self._device, requires_grad=True)
            for k, n in self._sizes.items()
        }
        self.particles = [zeros] + [self._sparse_particle() for _ in range(self.k_particles - 1)]
        self._lr = s["lr"]
        self.particle_optimizers = [self._particle_optimizer(p) for p in self.particles]
        self._base_loss = self._reconstruction_loss
        self._reconstruction_loss = self._loss_recording_particle_kl
        self._last_particle_kl: Tensor | None = None
        self._kl_sum = torch.zeros(self.k_particles, dtype=torch.float64)
        self._kl_count = 0
        self._window_kl: list[float] = []
        self.n_resets = 0
        self.last_reset_idx = -1
        self._step = 0
        self.burst_steps = int(s.get("burst_steps", 0))
        self.burst_step_size = s.get("burst_step_size", 0.1)
        self._pending_burst_idx: int | None = None
        self._n_bursts = 0
        self._last_burst_kl_before = math.nan
        self._last_burst_kl_after = math.nan

    def _sparse_particle(self) -> dict[str, Tensor]:
        return {
            k: (torch.rand(1, 1, n, generator=self.generator) < self.sparse_p)
            .float()
            .to(self._device)
            .requires_grad_(True)
            for k, n in self._sizes.items()
        }

    def _particle_optimizer(self, particle: dict[str, Tensor]) -> persistent_pgd.AdamPGDOptimizer:
        optimizer = persistent_pgd.AdamPGDOptimizer(self._particle_cfg)
        optimizer.init_state(particle)
        optimizer.set_lr(self._lr)
        return optimizer

    def _loss_recording_particle_kl(self, pred: Tensor, target: Tensor) -> tuple[Tensor, int]:
        if pred.shape[0] == self.batch_size:
            with torch.no_grad():
                d = self.docs_per_particle
                parts = [
                    self._base_loss(pred[i * d : (i + 1) * d], target[i * d : (i + 1) * d])
                    for i in range(self.k_particles)
                ]
                self._last_particle_kl = torch.stack([total / n for total, n in parts])
        return self._base_loss(pred, target)

    @override
    def update_lr(self, step: int, total_steps: int) -> None:
        if self._check_complete_steps:
            self.check_last_step_complete()
        self._step = step
        self._lr = get_scheduled_value(step, total_steps, self._particle_cfg.lr_schedule)
        for optimizer in self.particle_optimizers:
            optimizer.set_lr(self._lr)
        self._is_log_step = step % self._log_freq == 0
        self._updates_since_lr = 0
        self._n_warmup_updates = 0
        self._n_main_updates = 0
        self._probe = (
            {
                k: torch.zeros(shape, device=self._device, requires_grad=True)
                for k, shape in self._per_position_shape.items()
            }
            if self._is_log_step
            else {}
        )

    @override
    def warmup(
        self,
        model: ComponentModel,
        batch: Tensor,
        target_out: Tensor,
        ci: dict[str, Tensor],
        weight_deltas: dict[str, Tensor] | None,
    ) -> None:
        if self._pending_burst_idx is not None and self.burst_steps > 0:
            self._run_frozen_burst(
                self._pending_burst_idx, model, batch, target_out, ci, weight_deltas
            )
            self._pending_burst_idx = None
        super().warmup(model, batch, target_out, ci, weight_deltas)

    def _run_frozen_burst(
        self,
        idx: int,
        model: ComponentModel,
        batch: Tensor,
        target_out: Tensor,
        ci: dict[str, Tensor],
        weight_deltas: dict[str, Tensor] | None,
    ) -> None:
        particle = self.particles[idx]
        ci = {k: v.detach() for k, v in ci.items()}
        if weight_deltas is not None:
            weight_deltas = {k: v.detach() for k, v in weight_deltas.items()}
        batch_dims = next(iter(ci.values())).shape[:-1]
        routing_masks = AllLayersRouter().get_masks(
            module_names=model.target_module_paths, mask_shape=batch_dims
        )

        def loss_fn() -> Tensor:
            sum_loss, n = _forward_with_adv_sources(
                model=model,
                batch=batch,
                adv_sources=particle,
                ci=ci,
                weight_deltas=weight_deltas,
                routing_masks=routing_masks,
                target_out=target_out,
                batch_dims=batch_dims,
                reconstruction_loss=recon_loss_kl,
            )
            return sum_loss / n

        for i in range(self.burst_steps):
            with torch.enable_grad():
                loss = loss_fn()
            if i == 0:
                self._last_burst_kl_before = loss.item()
            grads = torch.autograd.grad(loss, list(particle.values()))
            with torch.no_grad():
                for r, g in zip(particle.values(), grads, strict=True):
                    r.add_(self.burst_step_size * g.sign()).clamp_(0.0, 1.0)
        with torch.no_grad():
            self._last_burst_kl_after = loss_fn().item()
        self._n_bursts += 1
        print(
            f"step {self._step}: burst {self._n_bursts} on particle {idx}; "
            f"KL {self._last_burst_kl_before:.4f} -> {self._last_burst_kl_after:.4f}"
        )

    @override
    def get_effective_sources(self) -> dict[str, Tensor]:
        effective = {
            k: torch.cat([p[k] for p in self.particles]).repeat_interleave(
                self.docs_per_particle, dim=0
            )
            for k in self._sizes
        }
        self._last_effective = {k: v.detach() for k, v in effective.items()}
        if self._probe:
            return {k: v + self._probe[k] for k, v in effective.items()}
        return effective

    @override
    def get_grads(self, loss: Tensor, retain_graph: bool = True) -> dict[str, Tensor]:
        keys = [(i, k) for i in range(self.k_particles) for k in self._sizes]
        inputs = [self.particles[i][k] for i, k in keys]
        is_main_update = self._classify_update(retain_graph)
        is_main_pass = is_main_update and bool(self._probe)
        if is_main_pass:
            inputs += list(self._probe.values())
        grads = torch.autograd.grad(loss, inputs, retain_graph=retain_graph)
        if is_main_pass:
            self._record_main_pass_stats(dict(zip(self._probe, grads[len(keys) :], strict=True)))
        if is_main_update:
            assert self._last_particle_kl is not None
            self._kl_sum += self._last_particle_kl.double().cpu()
            self._kl_count += 1
        return {f"{i}/{k}": g for (i, k), g in zip(keys, grads[: len(keys)], strict=True)}

    @override
    def step(self, grads: dict[str, Tensor]) -> None:
        with torch.no_grad():
            for i, (particle, optimizer) in enumerate(
                zip(self.particles, self.particle_optimizers, strict=True)
            ):
                optimizer.step(particle, {k: grads[f"{i}/{k}"] for k in particle})
                for r in particle.values():
                    r.clamp_(0.0, 1.0)
        is_main_update = self._updates_since_lr == self._n_warmup_steps + 1
        if is_main_update and self._step > 0 and self._step % self.reset_every == 0:
            self.reset_worst_particle()

    def reset_worst_particle(self) -> None:
        assert self._kl_count > 0
        self._window_kl = (self._kl_sum / self._kl_count).tolist()
        worst = int(self._kl_sum.argmin().item())
        self.particles[worst] = self._sparse_particle()
        self.particle_optimizers[worst] = self._particle_optimizer(self.particles[worst])
        self.n_resets += 1
        self.last_reset_idx = worst
        if self.burst_steps > 0:
            self._pending_burst_idx = worst
        self._kl_sum = torch.zeros_like(self._kl_sum)
        self._kl_count = 0
        print(f"step {self._step}: reset particle {worst}; window mean KL {self._window_kl}")

    @override
    def pop_log(self) -> dict[str, float]:
        flat = [torch.cat([v.detach().flatten() for v in p.values()]) for p in self.particles]
        entries = torch.stack(flat)
        at_0, at_1 = entries == 0, entries == 1
        kl = (self._kl_sum / self._kl_count).tolist() if self._kl_count else self._window_kl
        log, self._log = self._log, {}
        log.update(
            {
                "train/ppgd/n_warmup_updates": self._n_warmup_updates,
                "train/ppgd/n_main_updates": self._n_main_updates,
                "train/pool4/mean_r": entries.mean().item(),
                "train/pool4/frac_at_0": at_0.float().mean().item(),
                "train/pool4/frac_at_1": at_1.float().mean().item(),
                "train/pool4/frac_mid": (~at_0 & ~at_1).float().mean().item(),
                "train/pool4/pairwise_l1_mean": statistics.mean(
                    (a - b).abs().sum().item() for a, b in combinations(flat, 2)
                ),
                "train/pool4/particle_kl_min": min(kl),
                "train/pool4/particle_kl_max": max(kl),
                "train/pool4/n_resets": self.n_resets,
                "train/pool4/last_reset_idx": self.last_reset_idx,
                "train/pool4/n_bursts": self._n_bursts,
            }
        )
        if not math.isnan(self._last_burst_kl_after):
            log["train/pool4/last_burst_kl_before"] = self._last_burst_kl_before
            log["train/pool4/last_burst_kl_after"] = self._last_burst_kl_after
        return log

    @override
    def checkpoint(self) -> dict[str, Any]:
        def cpu(tensors: dict[str, Tensor]) -> dict[str, Tensor]:
            return {k: t.detach().cpu().clone() for k, t in tensors.items()}

        return {
            "pool4": {
                "particles": [cpu(p) for p in self.particles],
                "adam": [
                    {"m": cpu(o._m), "v": cpu(o._v), "step_count": o._step_count}
                    for o in self.particle_optimizers
                ],
                "n_resets": self.n_resets,
                "last_reset_idx": self.last_reset_idx,
                "n_bursts": self._n_bursts,
                "pending_burst_idx": self._pending_burst_idx,
                "kl_sum": self._kl_sum.clone(),
                "kl_count": self._kl_count,
                "rng_state": self.generator.get_state(),
            }
        }

    @override
    def load_checkpoint(self, ckpt: dict[str, Any]) -> None:
        saved = ckpt["pool4"]
        with torch.no_grad():
            for particle, optimizer, values, adam in zip(
                self.particles,
                self.particle_optimizers,
                saved["particles"],
                saved["adam"],
                strict=True,
            ):
                for k in particle:
                    particle[k].copy_(values[k])
                    optimizer._m[k].copy_(adam["m"][k])
                    optimizer._v[k].copy_(adam["v"][k])
                optimizer._step_count = adam["step_count"]
        self.n_resets = saved["n_resets"]
        self.last_reset_idx = saved["last_reset_idx"]
        self._n_bursts = saved["n_bursts"]
        self._pending_burst_idx = saved["pending_burst_idx"]
        self._kl_sum = saved["kl_sum"].clone()
        self._kl_count = saved["kl_count"]
        self.generator.set_state(saved["rng_state"])


def run(config_path: str) -> None:
    """jack/run_multilevel_ppgd.py's training run (same three guards), resumed from a saved
    decomposition. Extra YAML blocks: `branch_resume`, and `pool4` for the Pool-4 adversary."""
    config = yaml.safe_load(Path(config_path).read_text())
    resume = config.pop("branch_resume")
    pool4 = config.pop("pool4", None)
    ResumedComponentModel.checkpoint = Path(resume["model_checkpoint"]).expanduser()
    assert ResumedComponentModel.checkpoint.exists()
    assert config["faithfulness_warmup_steps"] == 0
    if pool4 is None:
        state_cls: type[ml.MultiLevelPPGDState] = ResumedPPGDState
        path = resume["ppgd_checkpoint"]
        ResumedPPGDState.ppgd_checkpoint = None if path is None else Path(path).expanduser()
    else:
        assert resume["ppgd_checkpoint"] is None
        state_cls = Pool4DisjointPPGDState
        Pool4DisjointPPGDState.settings = pool4
    stripped = Path("jack/outputs") / f"stripped_{Path(config_path).name}"
    stripped.parent.mkdir(parents=True, exist_ok=True)
    stripped.write_text(yaml.safe_dump(config, sort_keys=False))
    rpd.ComponentModel = ResumedComponentModel
    ml.run(str(stripped), config["steps"] // config["save_freq"], state_cls)
    print(json.dumps({"finished": config_path}))


if __name__ == "__main__":
    fire.Fire(run)
