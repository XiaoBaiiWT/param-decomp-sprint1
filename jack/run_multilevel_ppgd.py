import functools
import json
import math
import operator
from pathlib import Path
from typing import Any

import fire
import torch
import yaml
from torch import Tensor
from tqdm import tqdm

import param_decomp.persistent_pgd as persistent_pgd
import param_decomp.run_param_decomp as rpd
from param_decomp.configs import AdamPGDConfig, PerBatchPerPositionScope
from param_decomp.experiments.lm.lm_decomposition import main
from param_decomp.utils.distributed_utils import is_distributed
from param_decomp.utils.general_utils import get_scheduled_value

base_init = persistent_pgd.PersistentPGDState.__init__
assert base_init.__module__ == "param_decomp.persistent_pgd", "import before run_per_document_ppgd"

LEVEL_ORDER = ("batch", "doc", "pos")
PERSISTENT_LEVELS = ("batch", "doc")
DEFAULT_LEVEL_SETTINGS = {level: {"lr": 0.01, "beta1": 0.5, "beta2": 0.99} for level in LEVEL_ORDER}
HIGH_SOURCE_RANGE = (0.875, 1.0)
STRAIGHTNESS_WINDOW_STEPS = 100
STRAIGHTNESS_NOISE = 2.2
SNR_NOISE = 0.8


class RunGuardError(RuntimeError):
    pass


def snr(grads: Tensor, dims: tuple[int, ...]) -> float:
    mean, std = grads.mean(dims), grads.std(dims)
    valid = std > 0
    return (mean.abs()[valid] / std[valid]).mean().item()


def with_mean(prefix: str, per_matrix: dict[str, float]) -> dict[str, float]:
    out = {f"{prefix}/{name}": v for name, v in per_matrix.items()}
    out[f"{prefix}/mean"] = sum(per_matrix.values()) / len(per_matrix)
    return out


class MultiLevelPPGDState(persistent_pgd.PersistentPGDState):
    """Persistent PGD sources r = r_batch (1,1,C+1) + r_doc (B,1,C+1) + r_pos (B,T,C+1).

    Each active level has its own Adam state. r_pos and its Adam state are reset every step.
    """

    def __init__(  # pyright: ignore[reportMissingSuperCall]
        self,
        levels: list[str],
        level_settings: dict[str, dict[str, float]],
        log_freq: int,
        check_complete_steps: bool = True,
        langevin_T: float = 0.0,
        noise_seed: int = 0,
        **kwargs: Any,
    ) -> None:
        base_init(self, **kwargs)
        cfg = kwargs["cfg"]
        self.langevin_T = langevin_T
        self._noise_generator = torch.Generator(device=kwargs["device"]).manual_seed(noise_seed)
        assert isinstance(cfg.scope, PerBatchPerPositionScope), (
            "YAML scope must be per_batch_per_position"
        )
        assert isinstance(cfg.optimizer, AdamPGDConfig)
        assert not self._use_sigmoid_parameterization
        assert not is_distributed()
        assert set(levels) <= set(LEVEL_ORDER), levels
        self.active_levels = [level for level in LEVEL_ORDER if level in levels]
        self._log_freq = log_freq
        self._optimizer_cfgs = {
            level: AdamPGDConfig(
                beta1=level_settings[level]["beta1"],
                beta2=level_settings[level]["beta2"],
                eps=cfg.optimizer.eps,
                lr_schedule=cfg.optimizer.lr_schedule.model_copy(
                    update={"start_val": level_settings[level]["lr"]}
                ),
            )
            for level in self.active_levels
        }

        init_level = {
            "batch": lambda s: torch.zeros_like(s[:1, :1]),
            "doc": lambda s: s[:, :1].clone(),
            "pos": torch.zeros_like,
        }
        with torch.no_grad():
            self.r = {
                level: {
                    k: init_level[level](s).requires_grad_(True) for k, s in self.sources.items()
                }
                for level in self.active_levels
            }
        self._per_position_shape = {k: s.shape for k, s in self.sources.items()}
        del self.sources, self.optimizer
        self.optimizers = {level: self._new_optimizer(level) for level in self.active_levels}

        self._is_log_step = False
        self._probe: dict[str, Tensor] = {}
        self._last_effective: dict[str, Tensor] = {}
        self._abs_changes: dict[tuple[str, str], list[float]] = {}
        self._log: dict[str, float] = {}
        self._updates_since_lr: int | None = None
        self._n_warmup_updates = 0
        self._n_main_updates = 0
        self._check_complete_steps = check_complete_steps
        self._window_steps = 0
        self._window: dict[tuple[str, str], dict[str, Tensor]] = {}
        self._reset_window()

    def _reset_window(self) -> None:
        self._window_steps = 0
        self._window = {
            (level, k): {
                "sum": torch.zeros_like(r),
                "abs": torch.zeros_like(r),
                "held": torch.zeros_like(r, dtype=torch.bool),
            }
            for level in self.active_levels
            if level in PERSISTENT_LEVELS
            for k, r in self.r[level].items()
        }

    def check_last_step_complete(self) -> None:
        """Guard c: every step since update_lr ends with n_warmup_steps warm-ups and 1 main update."""
        expected = self._n_warmup_steps + 1
        if self._updates_since_lr is not None and self._updates_since_lr != expected:
            raise RunGuardError(
                f"a step ended with {self._updates_since_lr} source updates; expected "
                f"{self._n_warmup_steps} warm-ups and 1 main update"
            )

    def _straightness_log(self) -> dict[str, float]:
        """Per entry |sum of updates| / sum of |updates| over the window, averaged over entries never
        held at a bound (and that moved); the floor is its value for pure noise."""
        n_updates = (self._n_warmup_steps + 1) * self._window_steps
        log: dict[str, float] = {}
        for level in {lv for lv, _ in self._window}:
            values: dict[str, float] = {}
            left_out: dict[str, float] = {}
            for (lv, k), acc in self._window.items():
                if lv != level:
                    continue
                kept = ~acc["held"] & (acc["abs"] > 0)
                left_out[k] = 1 - kept.float().mean().item()
                if kept.any():
                    values[k] = (acc["sum"].abs()[kept] / acc["abs"][kept]).mean().item()
            prefix = f"train/ppgd/{level}"
            log.update({f"{prefix}/straightness/{k}": v for k, v in values.items()})
            log[f"{prefix}/straightness/mean"] = (
                sum(values.values()) / len(values) if values else math.nan
            )
            log.update(with_mean(f"{prefix}/straightness_frac_left_out", left_out))
            log[f"{prefix}/straightness_floor"] = STRAIGHTNESS_NOISE / math.sqrt(n_updates)
            log[f"{prefix}/straightness_n_updates"] = n_updates
        return log

    def _new_optimizer(self, level: str) -> persistent_pgd.AdamPGDOptimizer:
        optimizer = persistent_pgd.AdamPGDOptimizer(self._optimizer_cfgs[level])
        optimizer.init_state(self.r[level])
        return optimizer

    def update_lr(self, step: int, total_steps: int) -> None:
        if self._check_complete_steps:
            self.check_last_step_complete()
        if self._window_steps == STRAIGHTNESS_WINDOW_STEPS:
            self._log.update(self._straightness_log())
            self._reset_window()
        self._window_steps += 1
        if "pos" in self.r:
            with torch.no_grad():
                for r_pos in self.r["pos"].values():
                    r_pos.zero_()
            self.optimizers["pos"] = self._new_optimizer("pos")
        for level, optimizer in self.optimizers.items():
            schedule = self._optimizer_cfgs[level].lr_schedule
            optimizer.set_lr(get_scheduled_value(step, total_steps, schedule))

        self._is_log_step = step % self._log_freq == 0
        self._updates_since_lr = 0
        self._n_warmup_updates = 0
        self._n_main_updates = 0
        self._abs_changes = {}
        self._probe = (
            {
                k: torch.zeros(
                    shape, device=self.r[self.active_levels[0]][k].device, requires_grad=True
                )
                for k, shape in self._per_position_shape.items()
            }
            if self._is_log_step
            else {}
        )

    def get_effective_sources(self) -> dict[str, Tensor]:
        effective = {
            k: functools.reduce(operator.add, [self.r[level][k] for level in self.active_levels])
            for k in self.r[self.active_levels[0]]
        }
        self._last_effective = {k: v.detach() for k, v in effective.items()}
        if self._probe:
            return {k: v + self._probe[k] for k, v in effective.items()}
        return effective

    def get_grads(self, loss: Tensor, retain_graph: bool = True) -> dict[str, Tensor]:
        keys = [(level, k) for level in self.active_levels for k in self.r[level]]
        inputs = [self.r[level][k] for level, k in keys]
        is_main_update = self._classify_update(retain_graph)
        is_main_pass = is_main_update and bool(self._probe)
        if is_main_pass:
            inputs += list(self._probe.values())
        grads = torch.autograd.grad(loss, inputs, retain_graph=retain_graph)
        if is_main_pass:
            self._record_main_pass_stats(dict(zip(self._probe, grads[len(keys) :], strict=True)))
        return {f"{level}/{k}": g for (level, k), g in zip(keys, grads[: len(keys)], strict=True)}

    def _classify_update(self, retain_graph: bool) -> bool:
        """After update_lr, updates 1..n_warmup_steps are warm-ups and the next is the main one."""
        position = self._updates_since_lr
        if position is None:
            raise RunGuardError("source update before the first update_lr call")
        if position > self._n_warmup_steps:
            raise RunGuardError(
                f"source update {position + 1} since update_lr; expected "
                f"{self._n_warmup_steps} warm-ups and 1 main update"
            )
        is_main_update = position == self._n_warmup_steps
        if is_main_update != retain_graph:
            raise RunGuardError(
                f"source update {position + 1} since update_lr is a "
                f"{'main update' if is_main_update else 'warm-up'} by position, but get_grads "
                f"was called with retain_graph={retain_graph}"
            )
        self._updates_since_lr = position + 1
        if is_main_update:
            self._n_main_updates += 1
        else:
            self._n_warmup_updates += 1
        return is_main_update

    def step(self, grads: dict[str, Tensor]) -> None:
        with torch.no_grad():
            tracked = [
                level
                for level in self.active_levels
                if level in PERSISTENT_LEVELS or self._is_log_step
            ]
            before = {(level, k): t.clone() for level in tracked for k, t in self.r[level].items()}
            for level in self.active_levels:
                pre_adam = (
                    {k: t.clone() for k, t in self.r[level].items()}
                    if level == "doc" and self._is_log_step
                    else {}
                )
                self.optimizers[level].step(
                    self.r[level], {k: grads[f"{level}/{k}"] for k in self.r[level]}
                )
                if pre_adam:
                    self._record_update_size(
                        "adam_step", {k: self.r[level][k] - pre_adam[k] for k in pre_adam}
                    )
                if level == "doc" and self.langevin_T > 0:
                    self._add_langevin_noise(self.r[level], self.optimizers[level]._lr)
            unprojected = {key: self.r[key[0]][key[1]].clone() for key in self._window}
            self._project()
            for (level, k), old in before.items():
                change = self.r[level][k] - old
                if self._is_log_step:
                    self._abs_changes.setdefault((level, k), []).append(change.abs().mean().item())
                if (level, k) in self._window:
                    acc = self._window[level, k]
                    acc["sum"] += change
                    acc["abs"] += change.abs()
                    acc["held"] |= self.r[level][k] != unprojected[level, k]

    def _add_langevin_noise(self, sources: dict[str, Tensor], lr: float) -> None:
        """Task 5b step 8 (T5): r += sqrt(2 * lr * T) * xi, xi ~ N(0, 1) per entry, before projection."""
        scale = math.sqrt(2 * lr * self.langevin_T)
        noise = {
            k: scale * torch.randn(r.shape, device=r.device, generator=self._noise_generator)
            for k, r in sources.items()
        }
        for k, r in sources.items():
            r.add_(noise[k])
        if self._is_log_step:
            self._record_update_size("noise", noise)

    def _record_update_size(self, name: str, per_matrix: dict[str, Tensor]) -> None:
        for k, v in per_matrix.items():
            self._abs_changes.setdefault((f"doc_{name}", k), []).append(v.abs().mean().item())

    def _project(self) -> None:
        lower_levels_sum: dict[str, Tensor] = {}
        for level in self.active_levels:
            for k, r in self.r[level].items():
                if k in lower_levels_sum:
                    r.clamp_(min=-lower_levels_sum[k], max=1 - lower_levels_sum[k])
                    lower_levels_sum[k] = lower_levels_sum[k] + r
                else:
                    r.clamp_(0.0, 1.0)
                    lower_levels_sum[k] = r.clone()

    def _record_main_pass_stats(self, per_token_grads: dict[str, Tensor]) -> None:
        lo, hi = HIGH_SOURCE_RANGE
        effective = self._last_effective
        self._log.update(
            with_mean(
                "train/ppgd/frac_in_0.875_1",
                {k: ((v >= lo) & (v <= hi)).float().mean().item() for k, v in effective.items()},
            )
        )
        self._log.update(
            with_mean(
                "train/ppgd/frac_exactly_0",
                {k: (v == 0).float().mean().item() for k, v in effective.items()},
            )
        )
        self._log.update(
            with_mean(
                "train/ppgd/frac_exactly_1",
                {k: (v == 1).float().mean().item() for k, v in effective.items()},
            )
        )
        self._log.update(
            with_mean(
                "train/ppgd/grad_snr_all_tokens",
                {k: snr(g, (0, 1)) for k, g in per_token_grads.items()},
            )
        )
        self._log.update(
            with_mean(
                "train/ppgd/grad_snr_per_doc", {k: snr(g, (1,)) for k, g in per_token_grads.items()}
            )
        )
        batch_size, seq_len = next(iter(per_token_grads.values())).shape[:2]
        for name, k in (("all_tokens", batch_size * seq_len), ("per_doc", seq_len)):
            self._log[f"train/ppgd/grad_snr_{name}_k"] = k
            self._log[f"train/ppgd/grad_snr_{name}_floor"] = SNR_NOISE / math.sqrt(k)

    def pop_log(self) -> dict[str, float]:
        for name in ("adam_step", "noise"):
            sizes = {
                k: sum(c) / len(c)
                for (lv, k), c in self._abs_changes.items()
                if lv == f"doc_{name}"
            }
            if sizes:
                self._log.update(with_mean(f"train/ppgd/doc/mean_abs_{name}_per_update", sizes))
        if "doc" in self.r:
            self._log.update(
                with_mean(
                    "train/ppgd/doc/frac_at_0_or_1",
                    {
                        k: ((r == 0) | (r == 1)).float().mean().item()
                        for k, r in self.r["doc"].items()
                    },
                )
            )
        for level in self.active_levels:
            self._log.update(
                with_mean(
                    f"train/ppgd/{level}/mean_abs_change_per_update",
                    {k: sum(c) / len(c) for (lv, k), c in self._abs_changes.items() if lv == level},
                )
            )
        self._log["train/ppgd/n_warmup_updates"] = self._n_warmup_updates
        self._log["train/ppgd/n_main_updates"] = self._n_main_updates
        log, self._log = self._log, {}
        return log

    def checkpoint(self) -> dict[str, Any]:
        levels = [level for level in self.active_levels if level in PERSISTENT_LEVELS]
        return {
            level: {
                "r": {k: t.detach().cpu().clone() for k, t in self.r[level].items()},
                "adam_m": {k: t.cpu().clone() for k, t in self.optimizers[level]._m.items()},
                "adam_v": {k: t.cpu().clone() for k, t in self.optimizers[level]._v.items()},
                "adam_step_count": self.optimizers[level]._step_count,
            }
            for level in levels
        }

    def load_checkpoint(self, ckpt: dict[str, Any]) -> None:
        assert set(ckpt) == {level for level in self.active_levels if level in PERSISTENT_LEVELS}
        with torch.no_grad():
            for level, saved in ckpt.items():
                optimizer = self.optimizers[level]
                for k in self.r[level]:
                    self.r[level][k].copy_(saved["r"][k])
                    optimizer._m[k].copy_(saved["adam_m"][k])
                    optimizer._v[k].copy_(saved["adam_v"][k])
                optimizer._step_count = saved["adam_step_count"]


def checkpoint_path(model_path: Path) -> Path:
    return model_path.with_name(
        model_path.name.replace("model_", "ppgd_levels_").replace(".pth", ".pt")
    )


def check_loop_states(ppgd_states: dict[Any, Any], cls: type = MultiLevelPPGDState) -> None:
    if not ppgd_states or not all(type(s) is cls for s in ppgd_states.values()):
        raise RunGuardError(
            "the training loop's persistent PGD states are "
            f"{[type(s).__name__ for s in ppgd_states.values()]}, not {cls.__name__}"
        )


def check_levels_file_written(model_path: Path) -> None:
    if not checkpoint_path(model_path).exists():
        raise RunGuardError(f"{checkpoint_path(model_path)} was not written next to {model_path}")


def run(config_path: str, min_checkpoints: int = 5, state_cls: type = MultiLevelPPGDState) -> None:
    config = yaml.safe_load(Path(config_path).read_text())
    multilevel = config.pop("multilevel_ppgd")
    levels = multilevel["levels"]
    overrides = multilevel.get("level_settings", {})
    level_settings = {
        level: {**DEFAULT_LEVEL_SETTINGS[level], **overrides.get(level, {})} for level in levels
    }
    assert config["save_freq"] is not None
    assert (
        config["steps"] % config["save_freq"] == 0
        and config["steps"] // config["save_freq"] >= min_checkpoints
    )

    states: list[MultiLevelPPGDState] = []

    def make_state(**kwargs: Any) -> MultiLevelPPGDState:
        state = state_cls(
            levels=levels,
            level_settings=level_settings,
            log_freq=config["train_log_freq"],
            langevin_T=multilevel.get("langevin_T", 0.0),
            noise_seed=config["seed"],
            **multilevel.get("sac", {}),
            **kwargs,
        )
        states.append(state)
        return state

    def the_state() -> MultiLevelPPGDState:
        if len(states) != 1:
            raise RunGuardError(f"{len(states)} MultiLevelPPGDState objects were built, expected 1")
        return states[0]

    save_file, local_log, compute_losses = rpd.save_file, rpd.local_log, rpd.compute_losses

    def compute_losses_checked(**kwargs: Any) -> Any:
        check_loop_states(kwargs["ppgd_states"], state_cls)
        return compute_losses(**kwargs)

    def save_file_with_levels(data: Any, path: Path | str, **kwargs: Any) -> None:
        save_file(data, path, **kwargs)
        if Path(path).name.startswith("model_"):
            torch.save(the_state().checkpoint(), checkpoint_path(Path(path)))
            check_levels_file_written(Path(path))

    def local_log_with_levels(data: dict[str, Any], step: int, out_dir: Path) -> None:
        if "train/loss/total" in data:
            extra = the_state().pop_log()
            l0 = [v for k, v in data.items() if k.startswith("train/l0/")]
            extra["train/l0/mean"] = sum(l0) / len(l0)
            for k, v in extra.items():
                tqdm.write(f"{k}: {v:.15f}")
            data.update(extra)
        local_log(data, step, out_dir)

    rpd.PersistentPGDState = make_state
    rpd.save_file = save_file_with_levels
    rpd.local_log = local_log_with_levels
    rpd.compute_losses = compute_losses_checked
    main(config_json=json.dumps(config))
    the_state().check_last_step_complete()
    if torch.cuda.is_available():
        print(f"peak GPU memory allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    fire.Fire(run)
