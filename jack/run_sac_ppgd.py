"""T5b: the SAC adversary. Persistent per-document logits h (B,1,C+1) per decomposed matrix; every
source update draws a relaxed Bernoulli sample r = sigmoid((h + log u - log(1 - u)) / tau) and Adam
ascends mean L - alpha * KLbar, KLbar = mean KL(Bern(sigmoid h) || Bern(pi)); alpha adapts to hold
KLbar near kappa. The prior pi comes from an EMA of each subcomponent's causal importance."""

import math
from collections import deque
from typing import Any

import fire
import torch
import torch.nn.functional as F
from torch import Tensor

import jack.run_multilevel_ppgd as ml

PRICE_WINDOW_STEPS = 20
H_STD_WINDOW_STEPS = 100
NEAR_BOUND = 0.05


def bernoulli_kl(h: Tensor, prior: Tensor) -> Tensor:
    """KL(Bern(sigmoid h) || Bern(prior)) per entry, from logits."""
    q = torch.sigmoid(h)
    log_q, log_1mq = -F.softplus(-h), -F.softplus(h)
    return q * (log_q - prior.log()) + (1 - q) * (log_1mq - (1 - prior).log())


class SACPPGDState(ml.MultiLevelPPGDState):
    def __init__(  # pyright: ignore[reportMissingSuperCall]
        self,
        kappa: float,
        alpha0: float = 1.0,
        alpha_lr: float = 0.1,
        tau: float = 0.5,
        ema_decay: float = 0.99,
        prior_every: int = 100,
        top_frac: float = 0.25,
        pi_top: float = 0.8,
        pi_rest: float = 0.05,
        pi_delta: float = 0.5,
        fixed_prior: dict[str, Tensor] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        assert self.active_levels == ["doc"] and self.langevin_T == 0
        self.kappa, self.tau, self.ema_decay, self.prior_every = kappa, tau, ema_decay, prior_every
        self.top_frac, self.pi_values = top_frac, (pi_top, pi_rest, pi_delta)
        self.log_alpha = math.log(alpha0)
        self.alpha_lr = alpha_lr
        device = kwargs["device"]
        seed = kwargs.get("noise_seed", 0)
        self._sample_generator = torch.Generator(device=device).manual_seed(seed + 1)
        self._log_generator = torch.Generator(device=device).manual_seed(seed + 2)
        self._fixed_ema = fixed_prior
        self.ema: dict[str, Tensor] | None = None
        self.prior: dict[str, Tensor] = {}
        self._step = 0
        self._sample: dict[str, Tensor] = {}
        self._price_grads: deque[dict[str, Tensor]] = deque(maxlen=PRICE_WINDOW_STEPS)
        self._h_sum: dict[str, Tensor] = {}
        self._h_sq: dict[str, Tensor] = {}
        self._h_n = 0
        self._kl_bar_main = math.nan
        self._n_switched = 0
        self.history: list[tuple[int, float, float]] = []  # (step, log alpha, KLbar)

    @property
    def alpha(self) -> float:
        return math.exp(self.log_alpha)

    @property
    def h(self) -> dict[str, Tensor]:
        return self.r["doc"]

    def _project(self) -> None:
        pass

    def update_lr(self, step: int, total_steps: int) -> None:
        super().update_lr(step, total_steps)
        self._probe = {}
        self._step = step

    def warmup(self, model: Any, batch: Any, target_out: Any, ci: Any, weight_deltas: Any) -> None:
        self.update_prior(ci)
        super().warmup(model, batch, target_out, ci, weight_deltas)

    def update_prior(self, ci: dict[str, Tensor]) -> None:
        """EMA of each subcomponent's mean causal importance; the prior is recomputed from it every
        prior_every steps (and set, with h = logit(pi), at the first call)."""
        with torch.no_grad():
            if self._fixed_ema is not None:
                if self.ema is None:
                    self.ema = self._fixed_ema
                    self.set_prior()
                return
            means = {k: v.detach().float().flatten(0, -2).mean(0) for k, v in ci.items()}
            if self.ema is None:
                self.ema = means
                self.set_prior()
                return
            for k, m in means.items():
                self.ema[k].mul_(self.ema_decay).add_(m, alpha=1 - self.ema_decay)
            if self._step > 0 and self._step % self.prior_every == 0:
                self.set_prior()

    def prior_from_ema(self) -> dict[str, Tensor]:
        assert self.ema is not None
        pi_top, pi_rest, pi_delta = self.pi_values
        out = {}
        for k, m in self.ema.items():
            pi = torch.full((m.numel() + 1,), pi_rest, device=m.device)
            pi[m.topk(int(m.numel() * self.top_frac)).indices] = pi_top
            pi[-1] = pi_delta
            out[k] = pi
        return out

    def set_prior(self) -> int:
        """Set the prior from the EMA; reset h to logit(pi) and its Adam state to 0 where pi changed."""
        new = self.prior_from_ema()
        optimizer = self.optimizers["doc"]
        n_switched = 0
        with torch.no_grad():
            for k, pi in new.items():
                changed = (
                    pi != self.prior[k] if self.prior else torch.ones_like(pi, dtype=torch.bool)
                )
                self.h[k][..., changed] = torch.logit(pi[changed])
                optimizer._m[k][..., changed] = 0
                optimizer._v[k][..., changed] = 0
                n_switched += int(changed.sum().item())
        if self.prior:
            self._n_switched += n_switched
        self.prior = new
        return n_switched

    def kl_bar(self) -> Tensor:
        kl = torch.cat([bernoulli_kl(h, self.prior[k]).flatten() for k, h in self.h.items()])
        return kl.mean()

    def get_effective_sources(self) -> dict[str, Tensor]:
        out = {}
        for k, h in self.h.items():
            u = torch.rand(h.shape, device=h.device, generator=self._sample_generator)
            u = u.clamp(1e-6, 1 - 1e-6)
            out[k] = torch.sigmoid((h + u.log() - (-u).log1p()) / self.tau)
        self._sample = out
        self._last_effective = {k: v.detach() for k, v in out.items()}
        return out

    def get_grads(self, loss: Tensor, retain_graph: bool = True) -> dict[str, Tensor]:
        is_main = self._classify_update(retain_graph)
        keys = list(self.h)
        inputs = [self.h[k] for k in keys] + ([self._sample[k] for k in keys] if is_main else [])
        grads = torch.autograd.grad(loss, inputs, retain_graph=retain_graph)
        n_total = sum(h.numel() for h in self.h.values())
        out = {}
        with torch.no_grad():
            for i, k in enumerate(keys):
                h = self.h[k]
                q = torch.sigmoid(h)
                kl_grad = q * (1 - q) * (h - torch.logit(self.prior[k])) / n_total
                out[f"doc/{k}"] = grads[i] - self.alpha * kl_grad
            if is_main:
                batch_size = self.h[keys[0]].shape[0]
                self._price_grads.append(
                    {k: batch_size * grads[len(keys) + i].float() for i, k in enumerate(keys)}
                )
                self._kl_bar_main = self.kl_bar().item()
        return out

    def step(self, grads: dict[str, Tensor]) -> None:
        super().step(grads)
        if self._updates_since_lr != self._n_warmup_steps + 1:
            return
        ratio = self._kl_bar_main / self.kappa
        self.history.append((self._step, self.log_alpha, self._kl_bar_main))
        self.log_alpha += self.alpha_lr * max(-1.0, min(1.0, ratio - 1))
        with torch.no_grad():
            if self._h_n == H_STD_WINDOW_STEPS:
                self._h_sum, self._h_sq, self._h_n = {}, {}, 0
            for k, h in self.h.items():
                self._h_sum[k] = self._h_sum.get(k, 0) + h.detach().double()
                self._h_sq[k] = self._h_sq.get(k, 0) + h.detach().double() ** 2
            self._h_n += 1
            if self._is_log_step:
                self._log.update(self.sac_log())

    def groups(self) -> dict[str, dict[str, Tensor]]:
        pi_top, pi_rest, _ = self.pi_values
        out: dict[str, dict[str, Tensor]] = {"top": {}, "rest": {}, "delta": {}}
        for k, pi in self.prior.items():
            delta = torch.zeros_like(pi, dtype=torch.bool)
            delta[-1] = True
            out["top"][k] = (pi == pi_top) & ~delta
            out["rest"][k] = (pi == pi_rest) & ~delta
            out["delta"][k] = delta
        return out

    def price(self) -> float:
        """sqrt(mean_c pi_c (1 - pi_c) mu_c^2 / (2 kappa)); mu_c is the mean over slots and the last
        steps of dL_b/dr_bc, with mu_c^2 reduced by its sampling variance and floored at 0."""
        terms = []
        for k, pi in self.prior.items():
            g = torch.stack([d[k] for d in self._price_grads]).flatten(0, 2)  # (steps * B, C+1)
            n = g.shape[0]
            mu = g.mean(0)
            mu2 = (mu**2 - (g.var(0) / n if n > 1 else 0)).clamp(min=0)
            terms.append(pi * (1 - pi) * mu2)
        return math.sqrt(torch.cat(terms).mean().item() / (2 * self.kappa))

    def sac_log(self) -> dict[str, float]:
        n_per_slot = sum(h.shape[-1] for h in self.h.values())
        q = {k: torch.sigmoid(h) for k, h in self.h.items()}
        all_q = torch.cat([v.flatten() for v in q.values()])
        entropy = -(
            all_q * all_q.clamp_min(1e-12).log() + (1 - all_q) * (1 - all_q).clamp_min(1e-12).log()
        )
        kl_bar = self.kl_bar().item()
        log: dict[str, float] = {
            "train/sac/alpha": self.alpha,
            "train/sac/log_alpha": self.log_alpha,
            "train/sac/alpha_over_N": self.alpha / n_per_slot,
            "train/sac/price": self.price(),
            "train/sac/kl_bar": kl_bar,
            "train/sac/kl_bar_over_kappa": kl_bar / self.kappa,
            "train/sac/entropy_per_entry": entropy.mean().item(),
            "train/sac/frac_q_in_0.1_0.9": ((all_q > 0.1) & (all_q < 0.9)).float().mean().item(),
            "train/sac/n_prior_switched": self._n_switched,
        }
        self._n_switched = 0
        for name, masks in self.groups().items():
            log[f"train/sac/mean_q/{name}"] = (
                torch.cat([q[k][..., m].flatten() for k, m in masks.items()]).mean().item()
            )
            if self._h_n > 1:
                std = torch.cat(
                    [
                        ((self._h_sq[k] - self._h_sum[k] ** 2 / self._h_n) / (self._h_n - 1))
                        .clamp(min=0)
                        .sqrt()[..., m]
                        .flatten()
                        for k, m in masks.items()
                    ]
                )
                log[f"train/sac/h_std/{name}"] = std.mean().item()
        hard = [
            torch.cat(
                [
                    (
                        torch.rand(v.shape, device=v.device, generator=self._log_generator) < v
                    ).flatten(1)
                    for v in q.values()
                ],
                dim=1,
            )
            for _ in range(2)
        ]
        log["train/sac/hamming_two_hard_samples_per_slot"] = (
            (hard[0] != hard[1]).sum(1).float().mean().item()
        )
        sample = torch.cat([v.flatten() for v in self._last_effective.values()])
        log["train/sac/frac_sample_within_0.05_of_0_or_1"] = (
            ((sample < NEAR_BOUND) | (sample > 1 - NEAR_BOUND)).float().mean().item()
        )
        return log

    def pop_log(self) -> dict[str, float]:
        log = super().pop_log()
        return {k: v for k, v in log.items() if "frac_at_0_or_1" not in k}

    def checkpoint(self) -> dict[str, Any]:
        out = super().checkpoint()
        out["sac"] = {
            "log_alpha": self.log_alpha,
            "prior": {k: v.cpu().clone() for k, v in self.prior.items()},
            "ema": {k: v.cpu().clone() for k, v in (self.ema or {}).items()},
        }
        return out

    def load_checkpoint(self, ckpt: dict[str, Any]) -> None:
        ckpt = dict(ckpt)
        sac = ckpt.pop("sac")
        super().load_checkpoint(ckpt)
        self.log_alpha = sac["log_alpha"]
        device = self.h[next(iter(self.h))].device
        self.prior = {k: v.to(device) for k, v in sac["prior"].items()}
        self.ema = {k: v.to(device) for k, v in sac["ema"].items()}


def run(config_path: str, min_checkpoints: int = 5) -> None:
    ml.run(config_path, min_checkpoints, state_cls=SACPPGDState)


if __name__ == "__main__":
    fire.Fire(run)
