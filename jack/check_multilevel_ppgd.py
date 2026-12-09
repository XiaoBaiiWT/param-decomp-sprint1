import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import yaml

import jack.run_multilevel_ppgd as ml
import jack.run_per_document_ppgd  # noqa: F401  (patches PersistentPGDState.__init__ to 5a)
import param_decomp.persistent_pgd as persistent_pgd
from jack.check_without_ci_rmsnorm import forward_without_rmsnorm
from param_decomp.configs import Config, PersistentPGDReconLossConfig
from param_decomp.models.batch_and_loss_fns import recon_loss_kl
from param_decomp.models.component_model import ComponentModel, ParamDecompRunInfo
from param_decomp.models.components import GlobalSharedTransformerCiFn
from param_decomp.routing import AllLayersRouter

CHECKPOINT = "/home/nus_founder/goodfire/s-eab2ace8_local/model_400000.pth"
CONFIGS = {t: f"jack/configs/ss2L_multilevel_{t}.yaml" for t in ("T1", "T2a", "T2b", "T2c")}
CKPT_DIR = Path("jack/outputs/check_multilevel_ppgd")
B, T = 2, 16
SEED = 0
N_UPDATES = 20
TOTAL_STEPS = 1000


def load_settings(
    name: str,
) -> tuple[PersistentPGDReconLossConfig, list[str], dict[str, dict[str, float]]]:
    raw = yaml.safe_load(Path(CONFIGS[name]).read_text())
    multilevel = raw.pop("multilevel_ppgd")
    (ppgd_cfg,) = [
        c for c in Config(**raw).loss_metric_configs if isinstance(c, PersistentPGDReconLossConfig)
    ]
    overrides = multilevel.get("level_settings", {})
    settings = {
        lv: {**ml.DEFAULT_LEVEL_SETTINGS[lv], **overrides.get(lv, {})}
        for lv in multilevel["levels"]
    }
    return ppgd_cfg, multilevel["levels"], settings


def max_diff(a: Mapping[Any, torch.Tensor], b: Mapping[Any, torch.Tensor]) -> float:
    assert a.keys() == b.keys()
    return max((a[k].float() - b[k].float()).abs().max().item() for k in a)


class Setup:
    def __init__(self) -> None:
        GlobalSharedTransformerCiFn.forward = forward_without_rmsnorm
        torch.manual_seed(SEED)
        self.model = ComponentModel.from_run_info(ParamDecompRunInfo.from_path(CHECKPOINT)).eval()
        self.batch = torch.randint(0, 4019, (B, T))
        target = self.model(self.batch, cache_type="input")
        self.target_out = target.output.detach()
        ci = self.model.calc_causal_importances(
            pre_weight_acts=target.cache, detach_inputs=False, sampling="continuous"
        ).lower_leaky
        self.ci = {k: v.detach() for k, v in ci.items()}
        self.weight_deltas = {k: v.detach() for k, v in self.model.calc_weight_deltas().items()}
        self.kwargs: dict[str, Any] = dict(
            module_to_c=self.model.module_to_c,
            batch_dims=(B, T),
            device="cpu",
            use_delta_component=True,
            reconstruction_loss=recon_loss_kl,
        )

    def state_5a(self) -> persistent_pgd.PersistentPGDState:
        ppgd_cfg, _, _ = load_settings("T1")
        torch.manual_seed(SEED)
        return persistent_pgd.PersistentPGDState(cfg=ppgd_cfg, **self.kwargs)

    def state(
        self,
        name: str,
        log_freq: int = TOTAL_STEPS,
        check_complete_steps: bool = False,
        settings_override: dict[str, dict[str, float]] | None = None,
    ) -> ml.MultiLevelPPGDState:
        ppgd_cfg, levels, settings = load_settings(name)
        torch.manual_seed(SEED)
        return ml.MultiLevelPPGDState(
            levels=levels,
            level_settings={**settings, **(settings_override or {})},
            log_freq=log_freq,
            check_complete_steps=check_complete_steps,
            cfg=ppgd_cfg,
            **self.kwargs,
        )

    def custom_state(
        self, levels: list[str], lr: float, check_complete_steps: bool = False
    ) -> ml.MultiLevelPPGDState:
        ppgd_cfg, _, _ = load_settings("T1")
        torch.manual_seed(SEED)
        return ml.MultiLevelPPGDState(
            levels=levels,
            level_settings={lv: {**ml.DEFAULT_LEVEL_SETTINGS[lv], "lr": lr} for lv in levels},
            log_freq=TOTAL_STEPS,
            check_complete_steps=check_complete_steps,
            cfg=ppgd_cfg,
            **self.kwargs,
        )

    def loss(self, state: persistent_pgd.PersistentPGDState) -> torch.Tensor:
        return state.compute_recon_loss(
            self.model, self.batch, self.target_out, self.ci, self.weight_deltas, AllLayersRouter()
        )

    def update(self, state: persistent_pgd.PersistentPGDState, n: int) -> None:
        for i in range(n):
            state.update_lr(i, TOTAL_STEPS)
            state.step(state.get_grads(self.loss(state), retain_graph=False))


def effective_bounds(state: ml.MultiLevelPPGDState) -> tuple[float, float]:
    effective = state.get_effective_sources()
    return min(v.min().item() for v in effective.values()), max(
        v.max().item() for v in effective.values()
    )


def main() -> None:
    s = Setup()
    rows: list[tuple[str, str]] = []

    # 1. T1 through the new code matches 5a
    a, t1 = s.state_5a(), s.state("T1")
    rows.append(("1a T1 vs 5a sources, step 0", f"{max_diff(a.sources, t1.r['doc']):.3e}"))
    s.update(a, N_UPDATES)
    s.update(t1, N_UPDATES)
    rows.append(
        (
            f"1b T1 vs 5a sources, after {N_UPDATES} updates",
            f"{max_diff(a.sources, t1.r['doc']):.3e}",
        )
    )
    loss_a, loss_t1 = s.loss(a).item(), s.loss(t1).item()
    rows.append(
        (
            f"1c T1 vs 5a loss, after {N_UPDATES} updates",
            f"{abs(loss_a - loss_t1):.3e} ({loss_a:.6f} vs {loss_t1:.6f})",
        )
    )

    # 2. T2a at step 0 equals T1
    t1, t2a = s.state("T1"), s.state("T2a")
    rows.append(
        (
            "2a T2a vs T1 effective source, step 0",
            f"{max_diff(t1.get_effective_sources(), t2a.get_effective_sources()):.3e}",
        )
    )
    loss_t1, loss_t2a = s.loss(t1).item(), s.loss(t2a).item()
    rows.append(
        (
            "2b T2a vs T1 loss, step 0",
            f"{abs(loss_t1 - loss_t2a):.3e} ({loss_t1:.6f} vs {loss_t2a:.6f})",
        )
    )

    # 2c. T2c ([doc, pos]) at step 0 equals T1; bounds after 20 updates
    t1, t2c = s.state("T1"), s.state("T2c")
    rows.append(
        (
            "2c T2c vs T1 effective source, step 0",
            f"{max_diff(t1.get_effective_sources(), t2c.get_effective_sources()):.3e}",
        )
    )
    loss_t1, loss_t2c = s.loss(t1).item(), s.loss(t2c).item()
    rows.append(
        (
            "2c T2c vs T1 loss, step 0",
            f"{abs(loss_t1 - loss_t2c):.3e} ({loss_t1:.6f} vs {loss_t2c:.6f})",
        )
    )
    s.update(t2c, N_UPDATES)
    lo, hi = effective_bounds(t2c)
    rows.append(
        (
            f"2c T2c effective source range after {N_UPDATES} updates",
            f"min {lo:.3e}, max - 1 = {hi - 1:.3e}",
        )
    )

    # 3. Level gradients are sums of per-token gradients (T2b after 3 updates)
    t2b = s.state("T2b", log_freq=1)
    s.update(t2b, 3)
    t2b.update_lr(3, TOTAL_STEPS)
    loss = s.loss(t2b)
    names = list(t2b.r["doc"])
    inputs = [t2b.r[lv][k] for lv in t2b.active_levels for k in names] + [
        t2b._probe[k] for k in names
    ]
    grads = torch.autograd.grad(loss, inputs)
    g = {
        (lv, k): grads[i * len(names) + j]
        for i, lv in enumerate(t2b.active_levels)
        for j, k in enumerate(names)
    }
    per_token = dict(zip(names, grads[len(t2b.active_levels) * len(names) :], strict=True))
    rows.append(
        (
            "3a r_doc grad vs per-token grad summed over each document",
            f"{max((g[('doc', k)] - per_token[k].sum(1, keepdim=True)).abs().max().item() for k in names):.3e}",
        )
    )
    rows.append(
        (
            "3b r_batch grad vs per-token grad summed over all tokens",
            f"{max((g[('batch', k)] - per_token[k].sum((0, 1), keepdim=True)).abs().max().item() for k in names):.3e}",
        )
    )
    rows.append(
        (
            "3c r_pos grad vs per-token grad",
            f"{max((g[('pos', k)] - per_token[k]).abs().max().item() for k in names):.3e}",
        )
    )
    for _ in range(t2b._n_warmup_steps):
        t2b.step(t2b.get_grads(s.loss(t2b), retain_graph=False))
    t2b.step(t2b.get_grads(s.loss(t2b), retain_graph=True))
    log = t2b.pop_log()
    print("log keys (means):", {k: round(v, 4) for k, v in log.items() if k.endswith("/mean")})

    # 4. Bounds after projection
    t2b = s.state("T2b")
    with torch.no_grad():
        for lv in t2b.active_levels:
            for r in t2b.r[lv].values():
                r.copy_(torch.randn_like(r) * 3)
        t2b._project()
    lo, hi = effective_bounds(t2b)
    rows.append(
        (
            "4a effective source range, random levels (N(0,9)) after projection",
            f"min {lo:.3e}, max - 1 = {hi - 1:.3e}",
        )
    )
    t2b = s.state("T2b")
    s.update(t2b, N_UPDATES)
    lo, hi = effective_bounds(t2b)
    rows.append(
        (
            f"4b effective source range, T2b after {N_UPDATES} updates",
            f"min {lo:.3e}, max - 1 = {hi - 1:.3e}",
        )
    )

    # 5. Checkpoint round trip
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for name in CONFIGS:
        st = s.state(name)
        s.update(st, 5)
        path = CKPT_DIR / f"ppgd_levels_{name}.pt"
        torch.save(st.checkpoint(), path)
        fresh = s.state(name)
        torch.manual_seed(SEED + 1)
        fresh.load_checkpoint(torch.load(path))
        diffs = []
        for lv in st.checkpoint():
            diffs.append(max_diff(st.r[lv], fresh.r[lv]))
            diffs.append(max_diff(st.optimizers[lv]._m, fresh.optimizers[lv]._m))
            diffs.append(max_diff(st.optimizers[lv]._v, fresh.optimizers[lv]._v))
            assert st.optimizers[lv]._step_count == fresh.optimizers[lv]._step_count
        rows.append(
            (
                f"5 checkpoint round trip {name} (levels {list(st.checkpoint())})",
                f"{max(diffs):.3e}",
            )
        )

    # 6. Run guards
    rows.append(
        (
            "6a guard a: loop holds an unswapped PersistentPGDState",
            guard_error(lambda: ml.check_loop_states({"cfg": s.state_5a()})),
        )
    )
    rows.append(
        (
            "6a' guard a: loop holds a MultiLevelPPGDState (control)",
            guard_error(lambda: ml.check_loop_states({"cfg": s.state("T1")})),
        )
    )
    missing = CKPT_DIR / "model_999.pth"
    rows.append(
        (
            "6b guard b: ppgd_levels file missing at a checkpoint",
            guard_error(lambda: ml.check_levels_file_written(missing)),
        )
    )
    rows.append(
        (
            "6c guard c: main update (retain_graph=True) in a warm-up position",
            guard_error(lambda: call_sequence(s, [True])),
        )
    )
    rows.append(
        (
            "6c guard c: warm-up (retain_graph=False) in the main position",
            guard_error(lambda: call_sequence(s, [False, False, False])),
        )
    )
    rows.append(
        (
            "6c guard c: an extra update after the main update",
            guard_error(lambda: call_sequence(s, [False, False, True, False])),
        )
    )
    rows.append(
        (
            "6c guard c: update before any update_lr",
            guard_error(lambda: call_sequence(s, [False], update_lr_first=False)),
        )
    )
    rows.append(
        (
            "6c' guard c: 2 warm-ups then 1 main, twice (control)",
            guard_error(lambda: call_sequence(s, [False, False, True], n_steps=2)),
        )
    )

    rows.append(
        (
            "6c guard c: a step with only 2 updates, caught at the next update_lr",
            guard_error(lambda: call_sequence(s, [False, False], n_steps=2, check_complete=True)),
        )
    )
    rows.append(
        (
            "6c guard c: a last step with only 2 updates, caught at the end of training",
            guard_error(
                lambda: call_sequence(
                    s, [False, False], check_complete=True
                ).check_last_step_complete()
            ),
        )
    )
    rows.append(
        (
            "6c' guard c: complete steps, end-of-training check (control)",
            guard_error(
                lambda: call_sequence(
                    s, [False, False, True], n_steps=2, check_complete=True
                ).check_last_step_complete()
            ),
        )
    )

    # 7. Straightness over a 100-step window (300 updates)
    n = 3 * ml.STRAIGHTNESS_WINDOW_STEPS
    floor = ml.STRAIGHTNESS_NOISE / math.sqrt(n)
    log = straightness_run(s, ["batch"], 1e-4, lambda r: torch.ones_like(r), start=0.0)
    rows.append(
        (
            "7a straightness, constant update (batch level)",
            f"{log['train/ppgd/batch/straightness/mean']:.6f}, left out {log['train/ppgd/batch/straightness_frac_left_out/mean']:.3f}",
        )
    )
    log = straightness_run(
        s,
        ["batch"],
        1e-4,
        lambda r: torch.randint(0, 2, r.shape).float() * 2 - 1,
        start=0.5,
        raw=True,
    )
    raw_value = log["train/ppgd/batch/straightness/mean"]
    rows.append(
        (
            "7b straightness, raw random-sign updates of fixed size",
            f"{raw_value:.4f} = {raw_value * math.sqrt(n):.2f}/sqrt(n); floor 2.2/sqrt(n) = {floor:.4f}",
        )
    )
    log = straightness_run(s, ["batch"], 1e-4, None, start=0.5)
    adam_value = log["train/ppgd/batch/straightness/mean"]
    rows.append(
        (
            "7c straightness, Adam on random-sign gradients repeated for a step's 3 updates",
            f"{adam_value:.4f} = {adam_value * math.sqrt(n):.2f}/sqrt(n); vs floor {floor:.4f}: {adam_value / floor - 1:+.1%}",
        )
    )
    assert abs(adam_value / floor - 1) < 0.1
    assert log["train/ppgd/batch/straightness_floor"] == floor
    state = s.custom_state(["doc"], 1e-3)
    log = straightness_run(s, ["doc"], 1e-3, lambda r: torch.ones_like(r), state=state)
    at_bound = sum((r == 1).float().mean().item() for r in state.r["doc"].values()) / len(
        state.r["doc"]
    )
    rows.append(
        (
            "7d constant push into the bound (doc level): fraction left out vs fraction at 1",
            f"{log['train/ppgd/doc/straightness_frac_left_out/mean']:.4f} vs {at_bound:.4f}; kept straightness {log['train/ppgd/doc/straightness/mean']:.6f}",
        )
    )

    # 8. Langevin noise (T5)
    t1, t5 = s.state("T1"), s.state("T1")
    t5.langevin_T = 0.0
    s.update(t1, N_UPDATES)
    s.update(t5, N_UPDATES)
    rows.append(
        (
            f"8a langevin_T = 0 vs T1, sources after {N_UPDATES} updates",
            f"{max_diff(t1.r['doc'], t5.r['doc']):.3e}",
        )
    )
    assert max_diff(t1.r["doc"], t5.r["doc"]) == 0
    for lr in (0.01, 0.05):
        for temp in (0.015, 0.15):
            state = s.state("T1")
            state.langevin_T = temp
            target = {k: torch.zeros(10_000) for k in ("x",)}
            state._add_langevin_noise(target, lr)
            std, expected = target["x"].std().item(), math.sqrt(2 * lr * temp)
            rows.append(
                (
                    f"8b noise std over 10,000 draws, lr {lr}, T {temp}",
                    f"{std:.5f} vs sqrt(2 lr T) {expected:.5f}: {std / expected - 1:+.2%}",
                )
            )
            assert abs(std / expected - 1) < 0.02
    t5 = s.state("T1")
    t5.langevin_T = 0.15
    for i in range(N_UPDATES):
        t5.update_lr(TOTAL_STEPS // 2 + i, TOTAL_STEPS)
        t5.step(t5.get_grads(s.loss(t5), retain_graph=False))
    lo, hi = effective_bounds(t5)
    rows.append(
        (
            f"8c langevin_T = 0.15: source range after {N_UPDATES} updates (lr 0.01)",
            f"min {lo:.3e}, max - 1 = {hi - 1:.3e}",
        )
    )
    assert lo >= 0 and hi <= 1

    for check, result in rows:
        print(f"{check:<75} {result}")


def straightness_run(
    s: Setup,
    levels: list[str],
    lr: float,
    grad_fn: Any,
    start: float | None = None,
    raw: bool = False,
    state: ml.MultiLevelPPGDState | None = None,
) -> dict[str, float]:
    """One straightness window of synthetic updates. grad_fn=None: a random sign per entry per step,
    repeated for the step's 3 updates. raw=True: the update is the gradient itself (no Adam)."""
    state = state or s.custom_state(levels, lr)
    if start is not None:
        with torch.no_grad():
            for lv in levels:
                for r in state.r[lv].values():
                    r.fill_(start)
    if raw:
        for lv in levels:
            state.optimizers[lv].step = lambda r, g: [r[k].add_(lr * g[k]) for k in r]  # pyright: ignore[reportAttributeAccessIssue]
    for step in range(ml.STRAIGHTNESS_WINDOW_STEPS + 1):
        state.update_lr(step, TOTAL_STEPS)
        step_grads = {
            f"{lv}/{k}": torch.randint(0, 2, r.shape).float() * 2 - 1
            for lv in levels
            for k, r in state.r[lv].items()
        }
        if step == ml.STRAIGHTNESS_WINDOW_STEPS:
            break
        for _ in range(3):
            if grad_fn is not None:
                step_grads = {
                    f"{lv}/{k}": grad_fn(r) for lv in levels for k, r in state.r[lv].items()
                }
            state.step(step_grads)
    return dict(state._log)


def guard_error(fn: Any) -> str:
    try:
        fn()
    except ml.RunGuardError as e:
        return f"RunGuardError: {e}"
    return "no error"


def call_sequence(
    s: Setup,
    retain_graphs: list[bool],
    update_lr_first: bool = True,
    n_steps: int = 1,
    check_complete: bool = False,
) -> ml.MultiLevelPPGDState:
    state = s.state("T2b", check_complete_steps=check_complete)
    for step in range(n_steps):
        if update_lr_first:
            state.update_lr(step, TOTAL_STEPS)
        for retain_graph in retain_graphs:
            state.step(state.get_grads(s.loss(state), retain_graph=retain_graph))
    return state


if __name__ == "__main__":
    main()
