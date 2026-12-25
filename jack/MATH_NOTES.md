# Math Notes

Sections 1, 2, 4, and 5 are verified against code (paths and line numbers cited). Section 3 mixes code-verified update rules with two analytical items, labeled inline. Section 6 gives exact random-mask baselines. Throughout, $\log$ denotes the natural logarithm (nats) and $\odot$ denotes the elementwise (Hadamard) product.

## 1. VPD Parameterization, Sources, and Masks

Each decomposed target weight matrix $W \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$ is written as $W = U V^\top + \Delta$, where $U \in \mathbb{R}^{d_{\mathrm{out}} \times C}$, $V \in \mathbb{R}^{d_{\mathrm{in}} \times C}$, $U V^\top = \sum_{c=1}^{C} u_c v_c^\top$, and $\Delta := W - U V^\top$ is the residual. The masked weight (abbreviated $W(m)$) is

$$
W(m) = U \mathrm{diag}(m) V^\top + r_\Delta \Delta, \qquad m = g + (1 - g) \odot r,
$$

where $g \in [0, 1]^C$ is the causal importance, $r \in [0, 1]^C$ is the subcomponent source, and $r_\Delta \in [0, 1]$ is the delta source (no causal importance). Each matrix has $C + 1$ sources; across all 12 matrices of the 2-layer decomposition, this totals $N = 7{,}116$ coordinates ($7{,}104$ rank-1 subcomponents plus $12$ residual sources). Setting $r = \mathbf{0}$ yields the CI mask $m = g$ (with $r_\Delta$ still controlling $\Delta$); setting $(r, r_\Delta) = (\mathbf{1}, 1)$ recovers the unmasked weight $W$.

Conditioned on $g_i$, the two reference initialization families share the same mean but differ by $3\times$ in variance ($\sqrt{3}\times$ in standard deviation):

| Source distribution | $\mathbb{E}[m_i \mid g_i]$ | $\mathrm{Var}(m_i \mid g_i)$ |
| :--- | :---: | :---: |
| $r_i \sim \mathrm{Uniform}(0, 1)$ | $\dfrac{1 + g_i}{2}$ | $\dfrac{(1 - g_i)^2}{12}$ |
| $r_i \sim \mathrm{Bernoulli}(0.5)$ | $\dfrac{1 + g_i}{2}$ | $\dfrac{(1 - g_i)^2}{4}$ |

During optimization, the adversary leaves both families and searches $[0, 1]^N$ via Adam or sign-gradient steps projected onto the box.

## 2. Gradient SNR $\rho$ (`jack/pooling_test.py:79-91`)

For coordinate $i$, let $g_i(t)$ denote its main-update gradient at step $t$ *(distinct from causal importance $g$ in §1)*. Over $t \in \{230, \dots, 2{,}000\}$ ($n = 1{,}771$ steps):

$$
\bar{g}_i = \frac{1}{n}\sum_{t=230}^{2000} g_i(t), \qquad s_i^2 = \frac{1}{n - 1}\!\left(\sum_{t=230}^{2000} g_i(t)^2 - n\bar{g}_i^2\right), \qquad \rho_i = \frac{\lvert \bar{g}_i \rvert}{s_i}.
$$

- **Zero-variance filter:** entries with $s_i^2 = 0$ are dropped (none occurred).
- **Frac drift > noise:** fraction of entries with $4 / \rho_i^2 < 1{,}770$ (equivalently $\rho_i > 2/\sqrt{1{,}770} \approx 0.0475$, where $K = 1{,}770$ is the number of steps after $t = 230$—the threshold where cumulative drift $K\lvert \bar{g}_i \rvert$ exceeds $2\sqrt{K}\,s_i$).
- **F5 optimizer** (`jack/run_multilevel_ppgd.py:26`): Adam with constant $\eta = 0.01$, $\beta_1 = 0.5$, $\beta_2 = 0.99$.

## 3. T5: Langevin-Style Source Update (`jack/run_multilevel_ppgd.py:265-294`)

After each Adam step on document-level sources, with current source learning rate $\eta$ ($0.01$) and fixed $T = 0.015$:

$$
r \leftarrow \Pi_{[0, 1]}\!\left(r_{\mathrm{Adam}} + \sqrt{2\eta T}\,\xi\right), \qquad \xi \sim \mathcal{N}(0, I),
$$

where $\Pi_{[0, 1]}$ is nested projection onto $[0, 1]$ across levels. Per-coordinate noise std is $\sqrt{2\eta T} \approx 0.0173$. $T$ is unannealed; $\eta$ varies only during the $2.5\%$ warm-up. Because noise is added to $r$ rather than the gradient or Adam's moments, the drift term is Adam's normalized step, so this is not exact Langevin dynamics.

- **Asymmetric clipping drift *(derived; kick alone, ignoring Adam drift)*:** At a boundary, projection removes the outward half of a kick $z \sim \mathcal{N}(0, 2\eta T)$. By symmetry at $r_i = 0$ and $r_i = 1$, the mean inward displacement is

  In plain text, the expected inward displacement is:

  ```text
  E[max(0, z)] = -E[min(0, z)] = sqrt(2*eta*T)/sqrt(2*pi) = sqrt(eta*T/pi) ~= 0.0069 per kick
  ```

  Here, `E[...]` means expected value, `z` is a Gaussian kick with variance `2*eta*T`, and `~=` means approximately equal.

  (matching a $4 \times 10^6$-draw Monte Carlo check to $0.0069$).

- **Crossover temperature $T^*$ *(heuristic; not derived or measured)*:** Each training step runs 3 source updates on the same batch. Treating sign-like Adam steps of size $\approx \eta$ as adding coherently gives variance $\approx (3\eta)^2 = 9\eta^2$; scaling by the gradient's noise-variance share $1/(1 + \rho^2)$ yields $9\eta^2 / (1 + \rho^2)$. Three independent kicks add variance $3(2\eta T) = 6\eta T$. Equating the two gives

  $$
  T^* = \frac{1.5\,\eta}{1 + \rho^2}.
  $$

  At $\eta = 0.01$, $T^* \approx 0.0093$ for $\rho = 0.78$ and $T^* \approx 0.0018$ for $\rho = 2.7$. This ignores Adam's momentum/normalization ($\beta_1 = 0.5, \beta_2 = 0.99$), how normalization alters the noise fraction, and boundary clipping; it is not compared with the F4 sweep here.

## 4. T5b: Mean-Field SAC Adversary (`jack/run_sac_ppgd.py`)

- **State and sampling:** Each document stores unconstrained logits $h \in \mathbb{R}^N$ (defining marginal probabilities $q_i = \sigma(h_i)$) rather than $r$. Each update draws a relaxed Bernoulli (Gumbel-sigmoid) sample with $\tau = 0.5$:

  $$
  \varepsilon_i = \log\frac{u_i}{1 - u_i}, \qquad u_i \sim \mathrm{Uniform}(0, 1) \text{ clamped to } [10^{-6}, 1 - 10^{-6}], \qquad r_i = \sigma\!\left(\frac{h_i + \varepsilon_i}{\tau}\right).
  $$

  *Check:* $h = 0$, $u = 0.7$, $\tau = 0.5 \implies \varepsilon = \log(0.7/0.3) \approx 0.847$, $r = \sigma(0.847/0.5) = \sigma(1.695) \approx 0.845$ (exact: $49/58$).

- **Optimizer for $h$:** Adam with `lr = 0.05` (`level_settings.doc.lr`, overriding default `0.01`), $\beta_1 = 0.5$, $\beta_2 = 0.99$, $\epsilon = 10^{-8}$, and a $2.5\%$ warm-up schedule.

- **Objective (ascended by Adam on $h$):**

  $$
  \mathcal{J}(h) = \bar{L} - \alpha\,\overline{\mathrm{KL}}, \qquad \overline{\mathrm{KL}} = \frac{1}{N}\sum_{i=1}^{N} D_{\mathrm{KL}}\!\big(\mathrm{Bern}(q_i) \,\|\, \mathrm{Bern}(\pi_i)\big),
  $$

  where $\dfrac{\partial \overline{\mathrm{KL}}}{\partial h_i} = \dfrac{1}{N}\,q_i(1 - q_i)\big(h_i - \mathrm{logit}(\pi_i)\big)$, so the penalty contributes $-\alpha\,\partial \overline{\mathrm{KL}}/\partial h_i$ to $\partial \mathcal{J}/\partial h_i$.

  *Check:* $h = 0$ ($q = 0.5$), $\pi = 0.8 \implies 0.5\log(0.5/0.8) + 0.5\log(0.5/0.2) \approx -0.235 + 0.458 = 0.223\text{ nats}$.

- **Sparse prior $\pi$:** Built from an EMA (decay $0.99$) of each subcomponent's mean causal importance, recomputed every `prior_every = 1,000` steps:

  $$
  \pi_i = \begin{cases} 0.8 & \text{top } 25\% \text{ by EMA,} \\ 0.05 & \text{bottom } 75\% \text{ by EMA,} \\ 0.5 & \text{delta slot.} \end{cases}
  $$

  Wherever $\pi_i$ changes, $h_i$ is reset to $\mathrm{logit}(\pi_i)$ and its Adam state is zeroed.

- **Entropy coefficient $\alpha$:** Updated once per training step on the main update with $\kappa = 0.1$, $\alpha_{\mathrm{lr}} = 0.02$, and $\alpha_0 = 33.697$:

  $$
  \log \alpha \leftarrow \log \alpha + \alpha_{\mathrm{lr}} \cdot \mathrm{clip}\!\left(\frac{\overline{\mathrm{KL}}}{\kappa} - 1,\; -1,\; 1\right).
  $$

  $\alpha$ rises whenever $\overline{\mathrm{KL}} > \kappa$. This is a clipped log-space multiplicative controller, not SAC's standard gradient-based dual update.

## 5. Weight-Gram Matrix and H1 Audit (`jack/audit_cancellation.py:30-60`)

Define $G := (U^\top U) \odot (V^\top V) \in \mathbb{R}^{C \times C}$, whose entries are the Frobenius inner products $G_{ij} = \langle u_i v_i^\top, u_j v_j^\top \rangle_F = (u_i^\top u_j)(v_i^\top v_j)$. With $S := \sum_{i,j} G_{ij} = \|U V^\top\|_F^2$ (asserted in code to $10^{-4}$):

$$
R_2 = \frac{1}{S}\sum_{i=1}^{C} G_{ii} = \frac{\sum_i \|u_i v_i^\top\|_F^2}{\|U V^\top\|_F^2}, \qquad R_1 = \frac{1}{\sqrt{S}}\sum_{i=1}^{C} \sqrt{G_{ii}} = \frac{\sum_i \|u_i v_i^\top\|_F}{\|U V^\top\|_F},
$$

$$
\texttt{cancel\_frac} = \frac{1}{S}\sum_{i \neq j} \max(-G_{ij}, 0), \qquad \texttt{delta\_rel} = \frac{\|\Delta\|_F}{\|W\|_F}.
$$

**Note:** `cancel_frac` sums over ordered off-diagonal pairs. The total Gram-matrix sum therefore decomposes as

$$
S = \sum_i G_{ii} + \sum_{i \neq j} G_{ij}.
$$

## 6. Random-Mask Baselines ($N = 7{,}116$ Coordinates)

For independent $a, b \in [0, 1]^N$ with i.i.d. coordinates, the per-coordinate and $L_1$ entries are exact expectations; Jaccard and cosine are the large-$N$ ratio-of-expectations limits:

| Quantity | $\mathrm{Bernoulli}(0.5)$ | $\mathrm{Uniform}(0, 1)$ |
| :--- | :---: | :---: |
| $\mathbb{E}[a_i]$ | $1/2$ | $1/2$ |
| $\mathbb{E}[a_i^2]$ | $1/2$ | $1/3$ |
| $\mathbb{E}[a_i b_i]$ | $1/4$ | $1/4$ |
| $\mathbb{E}\lvert a_i - b_i \rvert$ | $1/2$ | $1/3$ |
| Total $\mathbb{E}\lVert a - b \rVert_1$ | $3{,}558$ | $2{,}372$ |
| Jaccard $\dfrac{\mathbb{P}(a_i = b_i = 1)}{\mathbb{P}(a_i = 1 \lor b_i = 1)}$ | $1/3 \approx 0.33$ | — |
| Cosine $\dfrac{\mathbb{E}[a_i b_i]}{\mathbb{E}[a_i^2]}$ | $0.50$ | $0.75$ |

**Note:** The Jaccard value uses the binary-set definition, so it is shown only for Bernoulli masks; a continuous-mask Jaccard would require a different definition. The cosine entries use the ratio of expectations shown in the table.
