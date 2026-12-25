# TABLES

Every number is read by a script from the file named in its row (paths are relative to the repo root; `jack/outputs/` is excluded from git, and committed copies of most of these files are in `jack/results/`; the burst-arm files and the G1 files are in `jack/outputs/` only).

Harm (excess harm) = adversary KL minus CI-masked KL, in nats, in every table unless a column says "raw KL". Raw KL appears only in the A2 columns "20-step PGD KL" and "Live adversary KL" and in the burst figures (Fig 5).

## Code decoder

| Code | What it is |
|---|---|
| F3 | five-scope evaluation adversary (per-position, per-document, batch-wide, combined, staged) against a trained decomposition; 5 batches x 8 uniform starts, 640 steps (`jack/score_scopes.py`) |
| F4 | Langevin temperature sweep of the training adversary on Goodfire's frozen decomposition (`jack/temperature_sweep.py`) |
| F5 | pooling test: the training adversary (Adam on persistent sources) run for 2,000 steps on a frozen decomposition, with gradient SNR rho (`jack/pooling_test.py`); also the Pool-4 bench on frozen T1 seed 0 (`jack/f5_pool_bench.py`) |
| F6 | SAC kappa sweep on Goodfire's frozen decomposition (`jack/sac_kappa_sweep.py`) |
| H1 | weight-Gram audit: cancellation among subcomponents (R2, R1, cancel_frac) (`jack/audit_cancellation.py`) |
| H3 | batch-wide scoring with 4 sparse starts, one zero start and one zero start without the weight-delta source (`jack/score_h3_h8.py`) |
| G1 | harm along straight lines in source space between the all-zero source and the worst sparse corner, plus cross-transfer and overlap (`jack/g1_landscape_slice.py`) |
| T1 | 100k-step training run with per-document persistent sources (seeds 0 and 1) |
| T2a / T2b / T2c | 100k-step runs with batch + document sources / batch + document + position sources / document + position sources |
| T5 | T1 plus Langevin noise on the sources, T = 0.015 |
| T5b | mean-field SAC adversary (relaxed Bernoulli sources, entropy-regularised, kappa = 0.1) |
| B_T1 | 40k-step branch from T1 seed 0 at step 60,000, per-document sources (control) |
| B_Pool4 | same branch with 4 disjoint-document particles (one zero start, three sparse starts), the particle with the lowest window KL (the weakest adversary) is reset every 1,000 steps |
| B_Pool4_Burst | B_Pool4 plus 150 sign-gradient steps on the redrawn particle after each reset (39 bursts) |

## Evaluation protocols

| Protocol | Starts | Batches | Steps / step size | Reading |
|---|---|---|---|---|
| F3 | 8 uniform U(0,1) starts per scope (`--k_starts 8`) | 5 fixed evaluation batches; 4 unseen batches for carry-over | 640 / 0.1 | worst = median over batches of the per-batch maximum over starts; median = median over all 40 starts |
| H3 sparse | 4 sparse starts (each coordinate 1 with probability 0.05, seeds 100-103) | the same 5 | 640 / 0.1 | median / worst = median over batches of the per-batch median / maximum over the 4 starts |
| H3 zero | 1 start at r = 0 | the same 5 | 640 / 0.1 | median over batches |
| H3 zero, no delta (residual lock) | r = 0 with the weight-delta source held at 0 (r_Δ = 0) | the same 5 | 640 / 0.1 | median over batches |
| Carry-over | the searched source applied to unseen batches | 4 unseen batches | no search | mean over unseen batches of unseen harm divided by harm on the searched batch |
| F5 | one run per arm (seed 0) | one training batch of 24 sequences per step | 2,000 Adam steps, lr 0.01, betas 0.5 / 0.99 | rho and mean harm from step 230 on |

## A1. F3: five-scope evaluation of each decomposition (100k-step runs; Goodfire's released decomposition for reference)

Median over 5 batches of the worst harm among 8 random starts (640 steps, step size 0.1), and carry-over of the worst start (harm on 4 unseen batches over harm on the searched batch). Runs are scored with `--ci_rmsnorm True` except Goodfire's.

| Decomposition | Batch-wide | Per-document | Per-position | Combined | Staged f=0.5 | F3 L0 total | Source file |
|---|---|---|---|---|---|---|---|
| Goodfire released (400k) | 4.57 / 0.776 | 18.42 / 0.013 | 36.31 / -0.003 | 18.72 / 0.011 | 56.48 / -0.002 | 47.27 | `jack/outputs/h200_run/f3_s-eab2ace8.summary.json` (rows: `...f3_s-eab2ace8.csv`) |
| T1 seed 0 (per-document sources) | 15.43 / 0.964 | 19.42 / 0.031 | 38.60 / -0.004 | 22.19 / 0.030 | 55.42 / -0.003 | 53.24 | `jack/outputs/h200_run/f3_T1_seed0.summary.json` (rows: `...f3_T1_seed0.csv`) |
| T1 seed 1 | 9.88 / 0.964 | 17.60 / 0.047 | 36.88 / -0.003 | 23.11 / 0.027 | 51.11 / -0.002 | 52.38 | `jack/outputs/h200_run/f3_T1_seed1.summary.json` (rows: `...f3_T1_seed1.csv`) |
| T2a (batch + document levels) | 14.42 / 0.999 | 18.73 / 0.036 | 37.55 / -0.004 | 24.41 / 0.018 | 53.88 / -0.003 | 52.01 | `jack/outputs/h200_run/f3_T2a.summary.json` (rows: `...f3_T2a.csv`) |
| T2b (batch + document + position) | 39.62 / 0.996 | 27.30 / 0.741 | 47.01 / 0.006 | 38.56 / 0.857 | 53.84 / 0.009 | 62.96 | `jack/outputs/h200_run/f3_T2b.summary.json` (rows: `...f3_T2b.csv`) |
| T2c (document + position) | 34.71 / 0.996 | 13.51 / 0.834 | 37.30 / -0.119 | 20.43 / 0.721 | 42.48 / -0.102 | 74.27 | `jack/outputs/h200_run/f3_T2c.summary.json` (rows: `...f3_T2c.csv`) |
| T5 (Langevin noise T=0.015) | 14.72 / 0.960 | 18.20 / 0.035 | 36.57 / -0.004 | 19.68 / 0.034 | 53.03 / -0.002 | 51.90 | `jack/outputs/h200_run/f3_T5.summary.json` (rows: `...f3_T5.csv`) |
| T5b (SAC adversary) | 34.51 / 0.998 | 36.02 / 0.318 | 38.44 / 0.000 | 59.51 / 0.296 | 54.73 / 0.001 | 51.20 | `jack/outputs/h200_run/f3_T5b.summary.json` (rows: `...f3_T5b.csv`) |

## A2. Sprint 1 scoreboard: final evaluation at step 100,000

Last logged evaluation row and last logged training row of each run's `metrics.jsonl`. `Live adversary KL` is `train/loss/PersistentPGDReconLoss`, a RAW adversary KL on the persistent sources: the CI-masked KL is NOT subtracted (the harm tables elsewhere in this file are excess harm = adversary KL minus CI-masked KL). `20-step PGD KL` is `loss/PGDReconLoss`, also a raw KL. Batch size 24, 100,000 steps, seed 0 unless stated.

| Run | CI-masked KL | L0 total | 20-step PGD KL (raw KL, not subtracted) | Live adversary KL (raw KL, not subtracted) | Source file |
|---|---|---|---|---|---|
| T1 seed 0 | 0.5787 | 52.91 | 2.1406 | 0.5850 | `jack/outputs/h200_run/results/runs/p-ecb4b4a3/metrics.jsonl` |
| T1 seed 1 | 0.4983 | 52.93 | 2.4510 | 0.5305 | `jack/outputs/h200_run/results/runs/p-50605c9a/metrics.jsonl` |
| T2a | 0.5298 | 51.70 | 2.3277 | 0.5277 | `jack/outputs/h200_run/results/runs/p-b59e1b8e/metrics.jsonl` |
| T2b | 0.4225 | 62.78 | 24.9362 | 1.4424 | `jack/outputs/h200_run/results/runs/p-bec20e97/metrics.jsonl` |
| T2c | 4.8757 | 74.10 | 7.1030 | 2.4684 | `jack/outputs/h200_run/results/runs/p-a9b3d458/metrics.jsonl` |
| T5 | 0.4933 | 51.64 | 1.3704 | 0.5229 | `jack/outputs/h200_run/results/runs/p-c9576a4e/metrics.jsonl` |
| T5b | 0.4585 | 51.04 | 54.3430 | 0.3608 | `jack/outputs/h200_run/results/runs/p-90b00fa6/metrics.jsonl` |

## A3. Sprint 2: 40k-step branches from T1 seed 0 at step 60,000

Scoring: batch-wide adversary, 640 steps, 4 sparse starts, zero start, zero start without weight delta; 5 batches. Worst = median over batches of the largest harm; median = median over batches of the median sparse start; carry-over = mean over batches for the worst start.

| Arm | CI-masked KL | L0 total | Sparse worst / median | Zero start | Zero no delta | Carry-over sparse / zero / no delta | Source files |
|---|---|---|---|---|---|---|---|
| B_T1 (per-document control) | 0.5032 | 51.93 | 26.47 / 24.58 | 23.71 | 22.80 | 0.965 / 0.923 / 0.934 | `jack/outputs/phase2_branch/h3_h8_B_T1.summary.json`, `jack/outputs/phase2_branch/runs/B_T1/metrics.jsonl` |
| B_Pool4 | 0.4878 | 49.55 | 33.73 / 22.34 | 11.86 | 11.68 | 0.960 / 0.997 / 0.997 | `jack/outputs/phase2_branch/h3_h8_B_Pool4.summary.json`, `jack/outputs/phase2_branch/runs/B_Pool4/metrics.jsonl` |
| B_Pool4_Burst | 0.6169 | 50.60 | 26.26 / 19.77 | 19.48 | 23.13 | 0.984 / 0.990 / 0.984 | `jack/outputs/phase2_branch/h3_h8_B_Pool4_Burst.summary.json`, `jack/outputs/phase2_branch/runs/B_Pool4_Burst/metrics.jsonl` |

## A4. G1: harm along straight lines in source space (unseen batch)

Line from all-zero sources (alpha = 0) to the worst sparse-start source found by the adversary (alpha = 1). Script: `jack/g1_landscape_slice.py`. Burst arm not included in G1.

| Arm | Line | alpha 0.0 | 0.1 | 0.2 | 0.5 | 0.8 | 1.0 | Source file |
|---|---|---|---|---|---|---|---|---|
| B_T1 | origin_to_sparse | 0.00 | -0.04 | -0.07 | -0.13 | 0.30 | 24.20 | `jack/outputs/phase2_branch/g1_landscape_slice.json` (`arms.B_T1.curves.unseen.origin_to_sparse`) |
| B_T1 | origin_to_zero | 0.00 | -0.04 | -0.07 | -0.14 | 0.08 | 21.17 | `jack/outputs/phase2_branch/g1_landscape_slice.json` (`arms.B_T1.curves.unseen.origin_to_zero`) |
| B_T1 | live_to_sparse | -0.30 | -0.30 | -0.29 | -0.24 | 2.79 | 24.20 | `jack/outputs/phase2_branch/g1_landscape_slice.json` (`arms.B_T1.curves.unseen.live_to_sparse`) |
| B_Pool4 | origin_to_sparse | 0.00 | -0.03 | -0.06 | -0.09 | 0.91 | 31.31 | `jack/outputs/phase2_branch/g1_landscape_slice.json` (`arms.B_Pool4.curves.unseen.origin_to_sparse`) |
| B_Pool4 | origin_to_zero | 0.00 | -0.02 | -0.02 | 0.05 | 1.36 | 11.89 | `jack/outputs/phase2_branch/g1_landscape_slice.json` (`arms.B_Pool4.curves.unseen.origin_to_zero`) |
| B_Pool4 | live_to_sparse | 0.03 | -0.06 | -0.11 | -0.14 | 2.79 | 31.31 | `jack/outputs/phase2_branch/g1_landscape_slice.json` (`arms.B_Pool4.curves.unseen.live_to_sparse`) |

Cross-transfer and mask overlap (same file, key `cross`):

| Quantity | Eval batch | Unseen batch |
|---|---|---|
| B_T1_mask_on_B_Pool4 | 0.674 | 0.602 |
| B_Pool4_mask_on_B_T1 | -0.056 | -0.056 |

Overlap: Jaccard 0.400, cosine 0.594, mean L1 0.455.
Live-source entry in the file (key `arms.<arm>.live`, not the same quantity as the live_to_sparse line at alpha 0): B_T1 slot-0 harm 0.0016 (mean over document slots); B_Pool4 particle harms [0.0252, 0.0165, -0.013, -0.0459] (particle 0 used).

### A4b. H1: weight-Gram cancellation audit (mean over the 12 decomposed matrices)

R2 = sum of squared subcomponent norms / squared norm of their sum; R1 the same unsquared; cancel_frac = size of the negative cross terms / squared norm of the sum; delta_rel = relative size of the weight delta; cos_p01 and cos_min = 1st percentile and minimum pairwise cosine between subcomponents. Script: `jack/audit_cancellation.py`.

| Checkpoint | R2 | R1 | cancel_frac | delta_rel | cos_p01 | cos_min | Source file |
|---|---|---|---|---|---|---|---|
| s-eab2ace8_400k | 1.571 | 21.94 | 1.582 | 0.0014 | -0.0258 | -0.2705 | `jack/outputs/h1_cancellation_audit.json` (key `s-eab2ace8_400k.mean`) |
| T1_s0_20k | 1.197 | 23.18 | 1.110 | 0.0015 | -0.0187 | -0.0877 | `jack/outputs/h1_cancellation_audit.json` (key `T1_s0_20k.mean`) |
| T1_s0_40k | 1.075 | 20.36 | 0.848 | 0.0012 | -0.0178 | -0.1223 | `jack/outputs/h1_cancellation_audit.json` (key `T1_s0_40k.mean`) |
| T1_s0_60k | 1.089 | 20.06 | 0.857 | 0.0008 | -0.0183 | -0.1406 | `jack/outputs/h1_cancellation_audit.json` (key `T1_s0_60k.mean`) |
| T1_s0_80k | 1.108 | 20.06 | 0.897 | 0.0006 | -0.0190 | -0.1693 | `jack/outputs/h1_cancellation_audit.json` (key `T1_s0_80k.mean`) |
| T1_s0_100k | 1.112 | 20.01 | 0.919 | 0.0005 | -0.0194 | -0.1781 | `jack/outputs/h1_cancellation_audit.json` (key `T1_s0_100k.mean`) |
| T1_s1_20k | 1.196 | 23.17 | 1.113 | 0.0016 | -0.0189 | -0.0887 | `jack/outputs/h1_cancellation_audit.json` (key `T1_s1_20k.mean`) |
| T1_s1_40k | 1.071 | 20.33 | 0.846 | 0.0013 | -0.0178 | -0.1020 | `jack/outputs/h1_cancellation_audit.json` (key `T1_s1_40k.mean`) |
| T1_s1_60k | 1.082 | 20.02 | 0.851 | 0.0008 | -0.0182 | -0.1253 | `jack/outputs/h1_cancellation_audit.json` (key `T1_s1_60k.mean`) |
| T1_s1_80k | 1.099 | 20.01 | 0.886 | 0.0005 | -0.0190 | -0.1444 | `jack/outputs/h1_cancellation_audit.json` (key `T1_s1_80k.mean`) |
| T1_s1_100k | 1.106 | 20.00 | 0.913 | 0.0004 | -0.0196 | -0.1506 | `jack/outputs/h1_cancellation_audit.json` (key `T1_s1_100k.mean`) |

### A4c. Residual lock (`r_Δ = 0`, rows "no_delta") and `pool4_disjoint`: frozen T1 seed 0 at 100k steps, Pool-4 bench

| Arm | Mean harm 230-2,000 | Harm on unseen batches | rho median (per particle where several) | rho p90 | Frac drift > noise | Frac 0 / 1 / mid | Mean weight-delta source | Outward-locked | Pairwise L1 | Source file |
|---|---|---|---|---|---|---|---|---|---|---|
| per_document | 8.81 | 8.61 | 0.95 | 2.85 | 0.960 | 0.328 / 0.414 / 0.258 | 0.443 | 0.710 | - | `jack/outputs/phase2_diag/f5_pool_T1s0.summary.json` |
| batch_wide_zero | 26.46 | 26.64 | 1.55 | 3.56 | 0.974 | 0.349 / 0.520 / 0.131 | 0.500 | 0.855 | - | `jack/outputs/phase2_diag/f5_pool_T1s0.summary.json` |
| batch_wide_zero_no_delta | 25.65 | 26.44 | 1.41 | 3.35 | 0.977 | 0.351 / 0.520 / 0.129 | 0.000 | 0.857 | - | `jack/outputs/phase2_diag/f5_pool_T1s0.summary.json` |
| pool4_disjoint | 26.21 | 26.61 | 1.15 | 2.36 | 0.973 | 0.333 / 0.500 / 0.167 | 0.463 | 0.813 | 1606.1 | `jack/outputs/phase2_diag/f5_pool_T1s0.summary.json` |
| pool4_sample1 | 18.59 | 22.77 mean, 25.13 max over particles | 1.34 / 1.10 / 1.29 / 1.16 | 2.80 / 2.28 / 2.69 / 2.39 | 0.965 / 0.961 / 0.963 / 0.958 | 0.341 / 0.513 / 0.147 | 0.583 | 0.845 | 1422.9 | `jack/outputs/phase2_diag/f5_pool_T1s0.summary.json` |

## S1. F5: pooling test, training adversary against a frozen decomposition (2,000 steps, 24 sequences per step)

Gradient SNR rho = |mean| / std over steps 230 to 2,000 of each source entry's main-update gradient (`jack/pooling_test.py:rho_summary`). `Frac drift > noise` = fraction of entries with 4/rho^2 < 1,770 steps.

### Goodfire's released decomposition

| Arm | Mean harm, steps 230-2,000 | rho median | rho p90 | Frac drift > noise | Entries | Source file |
|---|---|---|---|---|---|---|
| per_document | 0.492 | 0.408 | 1.030 | 0.940 | 170784 | `jack/outputs/h200_run/f5_s-eab2ace8.summary.json` |
| batch_wide_zero_start | 6.568 | 0.775 | 1.328 | 0.962 | 7116 | `jack/outputs/h200_run/f5_s-eab2ace8.summary.json` |
| batch_wide_f3_seed0_start | 0.128 | 2.786 | 5.287 | 0.997 | 7116 | `jack/outputs/h200_run/f5_s-eab2ace8.summary.json` |
| batch_wide_f3_seed2_start | 0.109 | 2.632 | 5.048 | 0.995 | 7116 | `jack/outputs/h200_run/f5_s-eab2ace8.summary.json` |
| combined (batch level) | 0.298 | 3.044 | 4.958 | 0.995 | 7116 | `jack/outputs/h200_run/f5_s-eab2ace8.summary.json` |
| combined (doc level) | 0.298 | 0.707 | 1.187 | 0.986 | 170784 | `jack/outputs/h200_run/f5_s-eab2ace8.summary.json` |

Decomposition max abs change: 0.0

