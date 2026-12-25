# Math notes

Sections 1, 2, 4 and 5 are checked against the code (file and line given). Section 3 mixes code-verified statements with two derived items, labelled there.

## 1. VPD parameterization, sources and masks

Each decomposed weight is `W = U Vᵀ + Δ` with `U Vᵀ = Σ_c u_c v_cᵀ` over C subcomponents and `Δ` the weight-delta component (`Δ = W_target − U Vᵀ`). A masked weight is

`W(m) = U diag(m) Vᵀ + r_Δ Δ`, with `m = g + (1 − g) r`,

where `g ∈ [0, 1]^C` is the causal importance and `r ∈ [0, 1]^C` the source; `r_Δ` is the source of the delta component itself (no causal importance). Per matrix there are C + 1 sources; over the 12 matrices of the 2-layer decomposition that is 7,116 coordinates. `r = 0` gives the CI-masked model (`m = g`), `r = 1` the unmasked one.

Under `r ~ U(0,1)`: `E[m] = g + (1 − g)/2 = (1 + g)/2`, `Var[m] = (1 − g)² / 12`. Under `r ~ Bern(0.5)`: the same mean, `Var[m] = (1 − g)² / 4`. So the two are equal in mean and differ in spread by 3×; the training adversary leaves both families and searches `[0, 1]^7116` by sign-gradient or Adam steps, clamped to the box.

## 2. Gradient SNR ρ (verified: `jack/pooling_test.py:79-91`)

For source entry i, with `g_i(t)` its main-update gradient at step t, over steps `t = 230 … 2,000` (n = 1,771 values):

`ρ_i = |mean_t g_i(t)| / sqrt( (Σ_t g_i(t)² − n · mean_t g_i(t)²) / (n − 1) )`.

Entries with zero variance are dropped (none occurred). `Frac drift > noise` = fraction of entries with `4 / ρ_i² < 1,770` (the number of steps after 230). Training Adam in F5: lr 0.01 held constant, β₁ = 0.5, β₂ = 0.99 (`jack/run_multilevel_ppgd.py:26`).

## 3. T5: Langevin-style source update (verified: `jack/run_multilevel_ppgd.py:265-294`)

After each Adam step on the document-level sources, with η the current source lr (0.01) and fixed T = 0.015:

`r ← r + sqrt(2 η T) ξ`, `ξ ~ N(0, I)`, then the projection onto [0, 1] (nested projection across levels). Noise std per entry per update = sqrt(2 × 0.01 × 0.015) ≈ 0.0173. T is constant (not annealed); η changes only during the 2.5% warm-up of the lr schedule. The noise is added to the source, not to the gradient or to Adam's moments, so the drift term is Adam's normalised step and the update is not exact Langevin dynamics.

- **Asymmetric clipping drift (derived, exact for the kick alone):** the projection removes the outward half of a kick at a bound. At `r_i = 0` a kick `ξ ~ N(0, 2ηT)` is clamped to `max(0, ·)`, so its mean displacement is
  `E[max(0, N(0, 2ηT))] = sqrt(2ηT) / sqrt(2π) = sqrt(ηT / π)`,
  about 0.0069 per kick at η = 0.01, T = 0.015 (a Monte Carlo check of 4 million draws gives 0.0069), ignoring Adam's drift. By symmetry the push at `r_i = 1` is the same size and points inward (`E[min(0, N)] = −sqrt(ηT/π)`).
- **Crossover temperature `T* = 1.5 η / (1 + ρ²)` is a rough back-of-the-envelope heuristic, not a derived or measured result.** It equates the variance of the reused-batch source update with the injected Langevin variance. The three source updates of a training step reuse one batch, so the sign-like Adam steps of size about η add coherently: variance about `(3η)² = 9η²`, scaled by `1/(1 + ρ²)` for the noise share of the gradient (ρ the gradient SNR of section 2). The Langevin noise per training step is three kicks of variance `2ηT` each, i.e. `6ηT`. Setting `9η² / (1 + ρ²) = 6ηT` gives `T* = 1.5 η / (1 + ρ²)`. It ignores Adam momentum and normalisation (β₁ = 0.5, β₂ = 0.99) and the clipping above. At η = 0.01 it gives T* = 0.0093 for ρ = 0.78 and 0.0018 for ρ = 2.7; it is not compared with the F4 sweep here.

## 4. T5b: mean-field SAC adversary (verified: `jack/run_sac_ppgd.py`)

State: a logit `h` per source coordinate (per document), not `r`. Each source update draws

`ε = log u − log(1 − u)`, `u ~ U(0,1)` (clamped to [1e-6, 1 − 1e-6]), `r = σ((h + ε) / τ)`, τ = 0.5,

so `r` is a relaxed Bernoulli sample with `q = σ(h)`. Worked example (inputs: logit `h = 0`, uniform draw `u = 0.7`, temperature `τ = 0.5`): `ε = ln(0.7/0.3) = 0.847` and `r = σ((0 + 0.847) / 0.5) = σ(1.695) = 0.845`.

Objective ascended by Adam on `h`: `mean L − α · KLbar`, where `KLbar` is the mean over coordinates of `KL(Bern(σ(h)) ‖ Bern(π))` (gradient `q(1 − q)(h − logit π) / N` per coordinate). Worked example (inputs: logit `h = 0`, so `q = σ(0) = 0.5`; prior `π = 0.8`): `0.5 ln(0.5/0.8) + 0.5 ln(0.5/0.2) = −0.235 + 0.458 = 0.223` nats.

Prior π: from an EMA (decay 0.99) of each subcomponent's mean causal importance, recomputed every `prior_every` steps (1,000 in T5b): the top 25% by EMA get π = 0.8, the rest 0.05, and the delta slot 0.5. Where π changes, `h` is reset to `logit π` and its Adam state to zero.

Entropy coefficient: auto-tuned, not fixed, once per training step on the main update: `log α ← log α + α_lr · clip(KLbar / κ − 1, −1, 1)`, κ = 0.1, `α_lr` = 0.02, α₀ = 33.697. α rises when KLbar exceeds κ. This is a clipped log-space controller, not SAC's gradient-based dual update.

## 5. Weight-Gram matrix and the H1 audit (verified: `jack/audit_cancellation.py:30-60`)

`G = (UᵀU) ∘ (VᵀV)` (Hadamard product, C × C). Its entries are the Frobenius inner products `G_ij = ⟨u_i v_iᵀ, u_j v_jᵀ⟩`, so `Σ_ij G_ij = ‖U Vᵀ‖_F²` (the script asserts this to 1e-4). With `total = Σ_ij G_ij`:

- `R2 = Σ_i G_ii / total`; `R1 = Σ_i sqrt(G_ii) / sqrt(total)`.
- `cancel_frac = Σ_{i≠j} max(−G_ij, 0) / total`.
- `delta_rel = ‖Δ‖_F / ‖W‖_F`.

## 6. Random-mask baselines (for overlap statistics on 7,116 coordinates)

Let a, b be independent 50%-dense binary masks (each coordinate Bernoulli(0.5)). Per coordinate: `P(a=b=1) = 1/4`, `P(a=1 or b=1) = 3/4`, `E|a − b| = 1/2`, `E[a²] = 1/2`.

- Jaccard: `(1/4) / (3/4) = 1/3 ≈ 0.33`.
- Cosine: `E[ab] / E[a²] = (1/4)/(1/2) = 0.50`.
- Total pairwise L1: `7,116 × 1/2 = 3,558`.

For independent `U(0,1)` sources: `E|U₁ − U₂| = 1/3` per coordinate (total 7,116 / 3 = 2,372), `E[U] = 1/2`, cosine `E[U₁U₂]/E[U²] = (1/4)/(1/3) = 0.75`. (The values 0.50 and 1/3 therefore also appear as `E[U]` and `E|U₁ − U₂|`; the Jaccard and cosine baselines above are the binary-mask ones.)
