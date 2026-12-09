import math

import torch

import jack.run_multilevel_ppgd as ml
from jack.check_multilevel_ppgd import SEED, TOTAL_STEPS, Setup, load_settings
from jack.run_sac_ppgd import SACPPGDState, bernoulli_kl

SAC_LR = 0.05


def sac_state(s: Setup, kappa: float = 0.05, alpha0: float = 1.0) -> SACPPGDState:
    ppgd_cfg, _, _ = load_settings("T1")
    torch.manual_seed(SEED)
    state = SACPPGDState(
        kappa=kappa,
        alpha0=alpha0,
        levels=["doc"],
        level_settings={"doc": {**ml.DEFAULT_LEVEL_SETTINGS["doc"], "lr": SAC_LR}},
        log_freq=TOTAL_STEPS,
        check_complete_steps=False,
        cfg=ppgd_cfg,
        noise_seed=SEED,
        **s.kwargs,
    )
    state.update_prior(s.ci)
    return state


def training_step(s: Setup, state: SACPPGDState, step: int, zero_loss: bool = False) -> float:
    """update_lr, 2 warm-ups and the main update, in the training loop's order."""
    state.update_lr(step, TOTAL_STEPS)
    for _ in range(state._n_warmup_steps):
        loss = s.loss(state)
        loss = 0 * loss if zero_loss else loss
        state.step(state.get_grads(loss, retain_graph=False))
    loss = s.loss(state)
    loss = 0 * loss if zero_loss else loss
    state.step(state.get_grads(loss, retain_graph=True))
    return loss.item()


def mean_loss(s: Setup, state: SACPPGDState, n: int = 16) -> float:
    with torch.no_grad():
        return sum(s.loss(state).item() for _ in range(n)) / n


def main() -> None:
    s = Setup()
    rows: list[tuple[str, str]] = []
    mid = TOTAL_STEPS // 2

    # a. analytic KL gradient
    state = sac_state(s)
    with torch.no_grad():
        for h in state.h.values():
            h.add_(torch.randn_like(h))
    kl = state.kl_bar()
    auto = torch.autograd.grad(kl, list(state.h.values()))
    n_total = sum(h.numel() for h in state.h.values())
    diff = max(
        (
            g
            - torch.sigmoid(h)
            * (1 - torch.sigmoid(h))
            * (h - torch.logit(state.prior[k]))
            / n_total
        )
        .abs()
        .max()
        .item()
        for g, (k, h) in zip(auto, state.h.items(), strict=True)
    )
    rows.append(("a analytic KL gradient q(1-q)(h - logit pi) vs autograd", f"{diff:.3e}"))
    assert diff < 1e-9

    # b. alpha = 0: the adversarial loss rises over the warm-ups on a fixed batch
    state = sac_state(s)
    state.log_alpha = -math.inf
    before = mean_loss(s, state)
    for i in range(20):
        state.update_lr(mid + i, TOTAL_STEPS)
        state.step(state.get_grads(s.loss(state), retain_graph=False))
    after = mean_loss(s, state)
    rows.append(
        (
            "b alpha = 0: mean loss over 16 samples, before vs after 20 warm-ups",
            f"{before:.4f} -> {after:.4f}",
        )
    )
    assert after > before

    # c. alpha = 100 N: KLbar stays near 0
    n_per_slot = sum(h.shape[-1] for h in state.h.values())
    state = sac_state(s, alpha0=100 * n_per_slot)
    for i in range(20):
        state.update_lr(mid + i, TOTAL_STEPS)
        state.step(state.get_grads(s.loss(state), retain_graph=False))
    kl_high = state.kl_bar().item()
    state0 = sac_state(s)
    state0.log_alpha = -math.inf
    for i in range(20):
        state0.update_lr(mid + i, TOTAL_STEPS)
        state0.step(state0.get_grads(s.loss(state0), retain_graph=False))
    rows.append(
        (
            "c KLbar after 20 warm-ups: alpha = 100 N vs alpha = 0",
            f"{kl_high:.3e} vs {state0.kl_bar().item():.3e}",
        )
    )
    assert kl_high < 0.01 * state0.kl_bar().item()

    # d. L = 0: h stays at logit pi, alpha decays
    state = sac_state(s)
    h0 = {k: h.detach().clone() for k, h in state.h.items()}
    for i in range(10):
        training_step(s, state, mid + i, zero_loss=True)
    moved = max((state.h[k] - h0[k]).abs().max().item() for k in h0)
    rows.append(
        (
            "d L = 0, 10 steps: max |h - logit pi|; log alpha",
            f"{moved:.3e}; 0 -> {state.log_alpha:.3f}",
        )
    )
    assert moved < 1e-6 and math.isclose(state.log_alpha, -1.0, abs_tol=1e-6)

    # e. kappa = 1e-4: alpha rises
    state = sac_state(s, kappa=1e-4)
    for i in range(10):
        training_step(s, state, mid + i)
    rows.append(("e kappa = 1e-4, 10 steps: log alpha", f"0 -> {state.log_alpha:.3f}"))
    assert state.log_alpha > 0

    # f. a prior recompute resets h and Adam state for switched entries only
    state = sac_state(s)
    for i in range(3):
        training_step(s, state, mid + i)
    assert state.ema is not None
    k = next(iter(state.ema))
    old_prior = {kk: v.clone() for kk, v in state.prior.items()}
    h_before = {kk: v.detach().clone() for kk, v in state.h.items()}
    m_before = {kk: v.clone() for kk, v in state.optimizers["doc"]._m.items()}
    state.ema[k] = state.ema[k].flip(0)
    n_switched = state.set_prior()
    errors = []
    for kk, pi in state.prior.items():
        changed = pi != old_prior[kk]
        h, m = state.h[kk].detach(), state.optimizers["doc"]._m[kk]
        errors.append(
            (h[..., changed] - torch.logit(pi[changed])).abs().max().item()
            if changed.any()
            else 0.0
        )
        errors.append(m[..., changed].abs().max().item() if changed.any() else 0.0)
        errors.append((h[..., ~changed] - h_before[kk][..., ~changed]).abs().max().item())
        errors.append((m[..., ~changed] - m_before[kk][..., ~changed]).abs().max().item())
    rows.append(
        (
            "f prior recompute: switched entries reset, others unchanged (max error)",
            f"{max(errors):.3e}; {n_switched} entries switched, all in {k}",
        )
    )
    assert max(errors) == 0 and n_switched > 0

    # g. step 0's global RNG state (data order, decomposition init) equals T1 seed 0's
    t1 = s.state("T1")
    rng_t1 = torch.get_rng_state()
    sac_state(s)
    rng_sac = torch.get_rng_state()
    rows.append(
        (
            "g global RNG state after building the state: SAC vs T1",
            f"equal: {torch.equal(rng_t1, rng_sac)}",
        )
    )
    assert torch.equal(rng_t1, rng_sac) and t1 is not None

    # h. checkpoint round trip
    state = sac_state(s)
    for i in range(3):
        training_step(s, state, mid + i)
    ckpt = state.checkpoint()
    fresh = sac_state(s)
    fresh.load_checkpoint(ckpt)
    diff = max(
        max((fresh.h[k] - state.h[k]).abs().max().item() for k in state.h),
        max(
            (fresh.optimizers["doc"]._v[k] - state.optimizers["doc"]._v[k]).abs().max().item()
            for k in state.h
        ),
        abs(fresh.log_alpha - state.log_alpha),
    )
    rows.append(("h checkpoint round trip: h, Adam state, log alpha", f"{diff:.3e}"))
    assert diff == 0

    # i. the KL per entry is 0 at h = logit pi
    pi = torch.tensor([0.05, 0.5, 0.8])
    rows.append(
        (
            "i KL(Bern(pi) || Bern(pi))",
            f"{bernoulli_kl(torch.logit(pi), pi).abs().max().item():.3e}",
        )
    )

    for check, result in rows:
        print(f"{check:<72} {result}")


if __name__ == "__main__":
    main()
