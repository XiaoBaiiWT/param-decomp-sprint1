# Tables

All numbers are read by script from the source file listed in each row (paths relative to the repo root). `jack/outputs/` is excluded from git; committed copies of most files live in `jack/results/`, while the burst-arm and G1 files are in `jack/outputs/` only.

Unless a column specifies **raw KL**, all harm values are **excess harm** ($\mathrm{KL}_{\mathrm{adv}} - \text{CI-KL}$, in nats). Raw KL appears only in **A2** (`20-step PGD KL`, `Live adversary KL`) and in the burst figures (Fig. 3 in the post).

---

## Code decoder

| Code | Description |
| :--- | :--- |
| **F3** | Five-scope eval adversary (per-position, per-document, batch-wide, combined, staged); 5 batches × 8 uniform starts, 640 steps (`jack/score_scopes.py`) |
| **F4** | Langevin temperature sweep of the training adversary on Goodfire's frozen decomposition (`jack/temperature_sweep.py`) |
| **F5** | Pooling test: 2,000 Adam steps of the training adversary on a frozen decomposition, with gradient SNR $\rho$ (`jack/pooling_test.py`); Pool-4 bench on frozen `T1` seed 0 (`jack/f5_pool_bench.py`) |
| **F6** | SAC $\kappa$ sweep on Goodfire's frozen decomposition (`jack/sac_kappa_sweep.py`) |
| **H1** | Weight-Gram cancellation audit: $R_2$, $R_1$, `cancel_frac` (`jack/audit_cancellation.py`) |
| **H3** | Batch-wide eval with 4 sparse starts, 1 zero start, and 1 zero start with $r_\Delta = 0$ (`jack/score_h3_h8.py`) |
| **G1** | 1D harm slices between $r = 0$ and the worst sparse corner, plus cross-transfer and overlap (`jack/g1_landscape_slice.py`) |
| **T1** | 100k-step training run with per-document persistent sources (seeds 0 and 1) |
| **T2a / T2b / T2c** | 100k-step runs: `batch + doc` / `batch + doc + pos` / `doc + pos` |
| **T5** | `T1` + Langevin noise on sources ($T = 0.015$) |
| **T5b** | Mean-field SAC adversary (relaxed Bernoulli sources, entropy-regularized, $\kappa = 0.1$) |
| **B_T1** | 40k-step branch from `T1` seed 0 at step 60,000; per-document sources (control) |
| **B_Pool4** | Same branch with 4 disjoint-document particles (1 zero, 3 sparse); weakest particle (lowest window KL) reset every 1,000 steps |
| **B_Pool4_Burst** | `B_Pool4` + 150 sign-gradient steps on the redrawn particle after each reset (39 bursts) |

---

## Evaluation protocols

| Protocol | Starts | Batches | Steps / step size | Summary statistic |
| :--- | :--- | :--- | :--- | :--- |
| **F3** | 8 $U(0,1)$ starts per scope (`--k_starts 8`) | 5 fixed eval; 4 unseen for carry-over | 640 / 0.1 | `worst` = median over batches of per-batch max; `med` = median over all 40 starts |
| **H3 sparse** | 4 `Bern(0.05)` starts (seeds 100–103) | Same 5 | 640 / 0.1 | `worst` / `med` = median over batches of per-batch max / median |
| **H3 zero** | 1 start at $r = 0$ | Same 5 | 640 / 0.1 | Median over batches |
| **H3 zero, no delta** | $r = 0$, $r_\Delta = 0$ (residual lock) | Same 5 | 640 / 0.1 | Median over batches |
| **Carry-over** | Fixed searched source (no search) | 4 unseen | — | Mean over unseen batches of $\text{unseen harm} / \text{searched harm}$ |
| **F5** | 1 run per arm (seed 0) | 1 training batch (24 seqs) / step | 2,000 Adam ($\eta = 0.01$, $\beta = 0.5/0.99$) | $\rho$ and mean harm over steps $230\text{--}2{,}000$ |

---

## A1. F3: five-scope evaluation of each decomposition

100k-step runs (Goodfire's 400k released checkpoint for reference). Cells show **worst harm (nats) / carry-over** (median over 5 batches of the worst of 8 starts; 640 steps, step size 0.1). All runs scored with `--ci_rmsnorm True` except Goodfire's.

| Decomposition | Batch-wide | Per-document | Per-position | Combined | Staged ($f=0.5$) | F3 $L_0$ | Source file |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Goodfire released (400k) | `4.57 / 0.776` | `18.42 / 0.013` | `36.31 / -0.003` | `18.72 / 0.011` | `56.48 / -0.002` | `47.27` | `jack/outputs/h200_run/f3_s-eab2ace8.summary.json` |
| `T1` seed 0 (`doc`) | `15.43 / 0.964` | `19.42 / 0.031` | `38.60 / -0.004` | `22.19 / 0.030` | `55.42 / -0.003` | `53.24` | `jack/outputs/h200_run/f3_T1_seed0.summary.json` |
| `T1` seed 1 (`doc`) | `9.88 / 0.964` | `17.60 / 0.047` | `36.88 / -0.003` | `23.11 / 0.027` | `51.11 / -0.002` | `52.38` | `jack/outputs/h200_run/f3_T1_seed1.summary.json` |
| `T2a` (`batch, doc`) | `14.42 / 0.999` | `18.73 / 0.036` | `37.55 / -0.004` | `24.41 / 0.018` | `53.88 / -0.003` | `52.01` | `jack/outputs/h200_run/f3_T2a.summary.json` |
| `T2b` (`batch, doc, pos`) | `39.62 / 0.996` | `27.30 / 0.741` | `47.01 / 0.006` | `38.56 / 0.857` | `53.84 / 0.009` | `62.96` | `jack/outputs/h200_run/f3_T2b.summary.json` |
| `T2c` (`doc, pos`) | `34.71 / 0.996` | `13.51 / 0.834` | `37.30 / -0.119` | `20.43 / 0.721` | `42.48 / -0.102` | `74.27` | `jack/outputs/h200_run/f3_T2c.summary.json` |
| `T5` (Langevin $T=0.015$) | `14.72 / 0.960` | `18.20 / 0.035` | `36.57 / -0.004` | `19.68 / 0.034` | `53.03 / -0.002` | `51.90` | `jack/outputs/h200_run/f3_T5.summary.json` |
| `T5b` (SAC) | `34.51 / 0.998` | `36.02 / 0.318` | `38.44 / 0.000` | `59.51 / 0.296` | `54.73 / 0.001` | `51.20` | `jack/outputs/h200_run/f3_T5b.summary.json` |

*(Per-row CSVs live alongside each summary JSON as `f3_<run>.csv`.)*

---

## A2. Sprint 1 scoreboard: final evaluation at step 100,000

Last logged evaluation and training rows from each run's `metrics.jsonl` (batch size 24, 100,000 steps, seed 0 unless stated). Both `20-step PGD KL` (`loss/PGDReconLoss`) and `Live adversary KL` (`train/loss/PersistentPGDReconLoss`) are **raw KL** (CI-masked KL **not** subtracted).

| Run | CI-KL | $L_0$ total | 20-step PGD KL *(raw)* | Live adversary KL *(raw)* | Source file |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `T1` seed 0 | `0.5787` | `52.91` | `2.1406` | `0.5850` | `jack/outputs/h200_run/results/runs/p-ecb4b4a3/metrics.jsonl` |
| `T1` seed 1 | `0.4983` | `52.93` | `2.4510` | `0.5305` | `jack/outputs/h200_run/results/runs/p-50605c9a/metrics.jsonl` |
| `T2a` | `0.5298` | `51.70` | `2.3277` | `0.5277` | `jack/outputs/h200_run/results/runs/p-b59e1b8e/metrics.jsonl` |
| `T2b` | `0.4225` | `62.78` | `24.9362` | `1.4424` | `jack/outputs/h200_run/results/runs/p-bec20e97/metrics.jsonl` |
| `T2c` | `4.8757` | `74.10` | `7.1030` | `2.4684` | `jack/outputs/h200_run/results/runs/p-a9b3d458/metrics.jsonl` |
| `T5` | `0.4933` | `51.64` | `1.3704` | `0.5229` | `jack/outputs/h200_run/results/runs/p-c9576a4e/metrics.jsonl` |
| `T5b` | `0.4585` | `51.04` | `54.3430` | `0.3608` | `jack/outputs/h200_run/results/runs/p-90b00fa6/metrics.jsonl` |

---

## A3. Sprint 2: 40k-step branches from T1 seed 0 at step 60,000

Batch-wide adversary, 640 steps across 5 batches: 4 sparse starts, zero start, and zero start with $r_\Delta = 0$.

| Arm | CI-KL | $L_0$ total | Sparse worst / med | Zero start | Zero no $\Delta$ | Carry-over (`sp / z / nd`) | Source files |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `B_T1` *(control)* | `0.5032` | `51.93` | `26.47 / 24.58` | `23.71` | `22.80` | `0.965 / 0.923 / 0.934` | `jack/outputs/phase2_branch/h3_h8_B_T1.summary.json`<br>`jack/outputs/phase2_branch/runs/B_T1/metrics.jsonl` |
| `B_Pool4` | `0.4878` | `49.55` | `33.73 / 22.34` | `11.86` | `11.68` | `0.960 / 0.997 / 0.997` | `jack/outputs/phase2_branch/h3_h8_B_Pool4.summary.json`<br>`jack/outputs/phase2_branch/runs/B_Pool4/metrics.jsonl` |
| `B_Pool4_Burst` | `0.6169` | `50.60` | `26.26 / 19.77` | `19.48` | `23.13` | `0.984 / 0.990 / 0.984` | `jack/outputs/phase2_branch/h3_h8_B_Pool4_Burst.summary.json`<br>`jack/outputs/phase2_branch/runs/B_Pool4_Burst/metrics.jsonl` |

---

## A4. G1: harm along straight lines in source space (unseen batch)

Straight-line interpolation from $r = 0$ ($\alpha = 0$) to the worst sparse-start source ($\alpha = 1$). Script: `jack/g1_landscape_slice.py`. Source: `jack/outputs/phase2_branch/g1_landscape_slice.json` (key `arms.<arm>.curves.unseen.<line>`). Burst arm not included in G1.

| Arm | Line | $\alpha = 0.0$ | $0.1$ | $0.2$ | $0.5$ | $0.8$ | $1.0$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B_T1` | `origin_to_sparse` | `0.00` | `-0.04` | `-0.07` | `-0.13` | `0.30` | `24.20` |
| `B_T1` | `origin_to_zero` | `0.00` | `-0.04` | `-0.07` | `-0.14` | `0.08` | `21.17` |
| `B_T1` | `live_to_sparse` | `-0.30` | `-0.30` | `-0.29` | `-0.24` | `2.79` | `24.20` |
| `B_Pool4` | `origin_to_sparse` | `0.00` | `-0.03` | `-0.06` | `-0.09` | `0.91` | `31.31` |
| `B_Pool4` | `origin_to_zero` | `0.00` | `-0.02` | `-0.02` | `0.05` | `1.36` | `11.89` |
| `B_Pool4` | `live_to_sparse` | `0.03` | `-0.06` | `-0.11` | `-0.14` | `2.79` | `31.31` |

**Cross-transfer** (same JSON, key `cross`):

| Transfer | Eval batch | Unseen batch |
| :--- | :---: | :---: |
| `B_T1_mask_on_B_Pool4` | `0.674` | `0.602` |
| `B_Pool4_mask_on_B_T1` | `-0.056` | `-0.056` |

* **Mask overlap:** Jaccard `0.400`, cosine `0.594`, mean L1 `0.455`.
* **Live-source entry** (`arms.<arm>.live`, distinct from `live_to_sparse` at $\alpha = 0$): `B_T1` slot-0 harm `0.0016` (mean over doc slots); `B_Pool4` particle harms `[0.0252, 0.0165, -0.013, -0.0459]` (particle 0 used).

### A4b. H1: weight-Gram cancellation audit (mean over the 12 decomposed matrices)

$R_2$ = sum of squared subcomponent norms / squared norm of their sum; $R_1$ = same unsquared; `cancel_frac` = negative cross-terms / squared norm of the sum; `delta_rel` = $\Vert\Delta\Vert_F / \Vert W\Vert_F$; `cos_p01`, `cos_min` = 1st percentile and minimum pairwise cosine between subcomponents. Script: `jack/audit_cancellation.py`. Source: `jack/outputs/h1_cancellation_audit.json` (key `<checkpoint>.mean`).

| Checkpoint | $R_2$ | $R_1$ | `cancel_frac` | `delta_rel` | `cos_p01` | `cos_min` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `s-eab2ace8_400k` | `1.571` | `21.94` | `1.582` | `0.0014` | `-0.0258` | `-0.2705` |
| `T1_s0_20k` | `1.197` | `23.18` | `1.110` | `0.0015` | `-0.0187` | `-0.0877` |
| `T1_s0_40k` | `1.075` | `20.36` | `0.848` | `0.0012` | `-0.0178` | `-0.1223` |
| `T1_s0_60k` | `1.089` | `20.06` | `0.857` | `0.0008` | `-0.0183` | `-0.1406` |
| `T1_s0_80k` | `1.108` | `20.06` | `0.897` | `0.0006` | `-0.0190` | `-0.1693` |
| `T1_s0_100k` | `1.112` | `20.01` | `0.919` | `0.0005` | `-0.0194` | `-0.1781` |
| `T1_s1_20k` | `1.196` | `23.17` | `1.113` | `0.0016` | `-0.0189` | `-0.0887` |
| `T1_s1_40k` | `1.071` | `20.33` | `0.846` | `0.0013` | `-0.0178` | `-0.1020` |
| `T1_s1_60k` | `1.082` | `20.02` | `0.851` | `0.0008` | `-0.0182` | `-0.1253` |
| `T1_s1_80k` | `1.099` | `20.01` | `0.886` | `0.0005` | `-0.0190` | `-0.1444` |
| `T1_s1_100k` | `1.106` | `20.00` | `0.913` | `0.0004` | `-0.0196` | `-0.1506` |

### A4c. Residual lock (`r_Δ = 0`, rows "no_delta") and `pool4_disjoint`: frozen T1 seed 0 at 100k steps, Pool-4 bench

Source: `jack/outputs/phase2_diag/f5_pool_T1s0.summary.json`.

| Arm | Mean harm (230–2k) | Unseen harm | $\rho$ med | $\rho$ p90 | Frac drift > noise | Frac `0 / 1 / mid` | Mean $r_\Delta$ | Outward-locked | Pairwise L1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `per_document` | `8.81` | `8.61` | `0.95` | `2.85` | `0.960` | `0.328 / 0.414 / 0.258` | `0.443` | `0.710` | — |
| `batch_wide_zero` | `26.46` | `26.64` | `1.55` | `3.56` | `0.974` | `0.349 / 0.520 / 0.131` | `0.500` | `0.855` | — |
| `batch_wide_zero_no_delta` | `25.65` | `26.44` | `1.41` | `3.35` | `0.977` | `0.351 / 0.520 / 0.129` | `0.000` | `0.857` | — |
| `pool4_disjoint` | `26.21` | `26.61` | `1.15` | `2.36` | `0.973` | `0.333 / 0.500 / 0.167` | `0.463` | `0.813` | `1606.1` |
| `pool4_sample1` | `18.59` | `22.77` mean<br>`25.13` max | `1.34 / 1.10`<br>`1.29 / 1.16` | `2.80 / 2.28`<br>`2.69 / 2.39` | `0.965 / 0.961`<br>`0.963 / 0.958` | `0.341 / 0.513 / 0.147` | `0.583` | `0.845` | `1422.9` |

---

## S1. F5: pooling test, training adversary against a frozen decomposition (2,000 steps, 24 sequences per step)

Gradient SNR $\rho = \lvert\text{mean}\rvert / \text{std}$ over steps $230\text{--}2{,}000$ of each source entry's main-update gradient (`jack/pooling_test.py:rho_summary`). `Frac drift > noise` = share with $4/\rho^2 < 1{,}770$ steps.

### Goodfire's released decomposition

Source: `jack/outputs/h200_run/f5_s-eab2ace8.summary.json`. Decomposition max abs change: `0.0`.

| Arm | Mean harm (230–2,000) | $\rho$ med | $\rho$ p90 | Frac drift > noise | Entries |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `per_document` | `0.492` | `0.408` | `1.030` | `0.940` | `170,784` |
| `batch_wide_zero_start` | `6.568` | `0.775` | `1.328` | `0.962` | `7,116` |
| `batch_wide_f3_seed0_start` | `0.128` | `2.786` | `5.287` | `0.997` | `7,116` |
| `batch_wide_f3_seed2_start` | `0.109` | `2.632` | `5.048` | `0.995` | `7,116` |
| `combined` *(batch level)* | `0.298` | `3.044` | `4.958` | `0.995` | `7,116` |
| `combined` *(doc level)* | `0.298` | `0.707` | `1.187` | `0.986` | `170,784` |
