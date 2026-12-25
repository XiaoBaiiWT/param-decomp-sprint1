# Glossary

All coordinate counts use the 7,116 source coordinates of the 2-layer SimpleStories decomposition: for each of the 12 decomposed matrices, one source per subcomponent plus one for the weight-delta component, summed over matrices (`n_entries: 7116` in `jack/outputs/h200_run/f5_s-eab2ace8.summary.json`). Matrix dimensions `d_in` and `d_out` are not used here.

Notation: `g` is the causal importance of a subcomponent, `r` a source, and the mask is `m = g + (1 − g) r` (`param_decomp/persistent_pgd.py`; the weight-delta mask is the source `r_Δ` itself). KL means `KL(P_target ‖ Q_masked)` over next-token distributions, summed over positions and divided by the number of positions (`recon_loss_kl`, `param_decomp/models/batch_and_loss_fns.py:74`).

| Term | Definition | Random baseline on 7,116 coordinates |
|---|---|---|
| **L0** | Per decomposed matrix, the mean over tokens of the number of subcomponents with causal importance above `ci_alive_threshold = 0`; "L0 total" is the sum over the 12 matrices (`l0/0.0_total`). | none |
| **Clean CI-KL** | KL of the CI-masked model (`m = g`, i.e. `r = 0`) from the target model on the evaluation batch (`ce_kl/kl_ci_masked`, `p.ci_kl` in `jack/score_scopes.py`). | none |
| **Excess harm** | `KL_adv − CI-KL`: the KL of the model under adversarial sources `r` minus the clean CI-KL on the same batch, in nats. Used for F3, F5, H3, G1 and Pool-4 bench numbers. | 0 for `r = 0` |
| **Raw KL** | The adversary KL itself, with CI-KL not subtracted: training-log `PersistentPGDReconLoss` (live adversary KL), `loss/PGDReconLoss` (20-step PGD KL), and the burst before/after values. | none |
| **Carry-over** | A source found on one searched batch, applied unchanged to 4 unseen batches: mean over unseen batches of (unseen excess harm ÷ excess harm on the searched batch) (`jack/score_scopes.py:316`). 1.0 means the harm fully transfers. | none |
| **Live excess harm** | Excess harm of the training adversary's own persistent sources at the end of a run, evaluated on an unseen batch (G1 key `arms.<arm>.live`: mean over the 24 document slots for B_T1, per-particle harms for B_Pool4). It is not the `live_to_sparse` line at α = 0. | none |
| **Mean r / Frac on bounds** | Mean of all source entries, and the fraction of entries exactly 0, exactly 1, or strictly between (`train/pool4/mean_r`, `frac_at_0`, `frac_at_1`, `frac_mid`; in F5 logs `frac_exactly_0`, `frac_exactly_1`). Sources are clamped to [0, 1]. | mean r: 0.50 for `U(0,1)` and for Bernoulli(0.5); frac exactly 0 / 1: 0 for `U(0,1)`, 0.5 / 0.5 for Bernoulli(0.5) |
| **Gradient SNR (ρ)** | For one source entry, ρ = \|mean\| / std of its main-update gradient over steps 230 to 2,000 of the training adversary (`jack/pooling_test.py:rho_summary`, lines 79-91); the tables report the median and p90 over entries. `Frac drift > noise` is the fraction of entries with `4 / ρ² < 1,770`. (The training logs' `grad_snr_*` is a different quantity: \|mean\| / std across tokens within one step.) | none |
| **Pairwise L1** | For the 4 Pool-4 particles, the mean over the 6 pairs of Σ over all 7,116 coordinates of \|a − b\| (`train/pool4/pairwise_l1_mean`). | independent 50/50 binary {0,1} particles: 7,116 × ½ = **3,558**; independent `U(0,1)` particles: 7,116 / 3 = 2,372 |
| **Mean L1 (G1 overlap)** | The same distance per coordinate: mean of \|x − y\| between two worst-corner sources (`overlap` in `jack/g1_landscape_slice.py`). | 0.50 for 50/50 binary; 1/3 for `U(0,1)` |
| **Jaccard similarity** | Intersection over union of the active coordinates (source above 0.5) of two sources. | two independent 50%-dense masks: (¼)/(¾) = **1/3 ≈ 0.33** |
| **Cosine similarity** | Cosine of the two source vectors over all 7,116 coordinates. | two independent 50%-dense binary masks: ¼ / ½ = **0.50**; two independent `U(0,1)` vectors: 0.75 |

Observed in G1 (B_T1 against B_Pool4 worst corners, `g1_landscape_slice.json` key `cross.overlap`): Jaccard 0.400, cosine 0.594, mean L1 0.455.
