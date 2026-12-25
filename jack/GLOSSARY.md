# Glossary

All coordinate counts use the $N = 7{,}116$ source coordinates of the 2-layer SimpleStories decomposition ($12$ decomposed matrices; $7{,}104$ rank-1 subcomponents plus $12$ weight-delta sources, matching `n_entries: 7116` in `jack/outputs/h200_run/f5_s-eab2ace8.summary.json`). Matrix dimensions $d_{\mathrm{in}}$ and $d_{\mathrm{out}}$ are not used here.

**Notation:** $g$ is a subcomponent's causal importance, $r$ is its source, and the mask is $m = g + (1 - g) \odot r$ (`param_decomp/persistent_pgd.py`; the weight-delta mask is $r_\Delta$ directly). $\mathrm{KL}$ denotes the mean per-position divergence $\mathrm{KL}(P_{\mathrm{target}} \,\Vert{}\, Q_{\mathrm{masked}})$ over next-token distributions (`recon_loss_kl`, `param_decomp/models/batch_and_loss_fns.py:74`), in nats.

| Term | Definition | Random baseline ($N = 7{,}116$) |
| :--- | :--- | :--- |
| **L0** | Mean active subcomponents per token ($g >$ `ci_alive_threshold = 0`) per matrix; "L0 total" sums over the 12 matrices (`l0/0.0_total`). | — |
| **Clean CI-KL** | $\mathrm{KL}$ of the CI-masked model ($r = 0$, so $m = g$) on the eval batch (`ce_kl/kl_ci_masked`; `p.ci_kl` in `jack/score_scopes.py`). | — |
| **Excess harm** | $\mathrm{KL}_{\mathrm{adv}} - \text{CI-KL}$ under adversarial sources $r$ on the same batch (nats). Used in F3, F5, H3, G1, and Pool-4 bench. | $0$ (at $r = 0$) |
| **Raw KL** | Unsubtracted adversary $\mathrm{KL}$: live `PersistentPGDReconLoss`, 20-step `loss/PGDReconLoss`, and pre/post-burst values. | — |
| **Carry-over** | Ratio of unseen-batch excess harm to searched-batch excess harm for a fixed source, averaged over 4 unseen batches (`jack/score_scopes.py:316`). `1.0` = full transfer. | — |
| **Live excess harm** | Unseen-batch excess harm of a run's final persistent sources (G1 key `arms.<arm>.live`: mean over 24 doc slots for `B_T1`; per-particle for `B_Pool4`). Distinct from `live_to_sparse` at $\alpha = 0$. | — |
| **Mean $r$ / frac on bounds** | Mean source value and fractions equal to $0$, equal to $1$, or strictly in $(0, 1)$ (`train/pool4/{mean_r,frac_at_0,frac_at_1,frac_mid}`; F5: `frac_exactly_{0,1}`). Sources are clamped to $[0, 1]$. | Mean: `0.50` for both. Exact $0$/$1$: `0` for $U(0,1)$; `0.5`/`0.5` for $\mathrm{Bern}(0.5)$. |
| **Gradient SNR ($\rho$)** | Per-coordinate $\lvert\text{mean}\rvert / \text{std}$ of the main-update gradient over steps $230\text{--}2{,}000$ (`jack/pooling_test.py:rho_summary`, lines 79–91); tables report median and p90. `Frac drift > noise` = share with $4/\rho^2 < 1{,}770$. *(Distinct from training-log `grad_snr_*`, computed across tokens within one step.)* | — |
| **Pairwise L1** | For the 4 Pool-4 particles, mean over the $\binom{4}{2} = 6$ pairs of $\sum_{i=1}^{N} \lvert a_i - b_i \rvert$ (`train/pool4/pairwise_l1_mean`). | $\mathrm{Bern}(0.5)$: `3,558` ($7{,}116/2$)<br>$U(0,1)$: `2,372` ($7{,}116/3$) |
| **Mean L1 (G1 overlap)** | Per-coordinate distance $\frac{1}{N}\sum_{i=1}^{N} \lvert x_i - y_i \rvert$ between two worst-corner sources (`overlap` in `jack/g1_landscape_slice.py`). | $\mathrm{Bern}(0.5)$: `0.50`<br>$U(0,1)$: `1/3 ≈ 0.33` |
| **Jaccard similarity** | Intersection over union of active coordinates ($r_i > 0.5$) for two sources. | $\mathrm{Bern}(0.5)$: `1/3 ≈ 0.33` |
| **Cosine similarity** | Cosine similarity between two source vectors over all $7{,}116$ coordinates. | $\mathrm{Bern}(0.5)$: `0.50`<br>$U(0,1)$: `0.75` |

**Observed in G1** (`B_T1` vs. `B_Pool4` worst corners, `g1_landscape_slice.json` key `cross.overlap`): Jaccard `0.400`, cosine `0.594`, mean L1 `0.455`.
