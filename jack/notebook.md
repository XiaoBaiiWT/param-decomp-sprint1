# Lab notebook (Jack, Sprint 1)

Method code for all entries: `74146b555` (branch `sprint1`, from tag `vpd-paper`). The `jack/` scripts used for the access check and seeds 0–19 were committed afterwards in `99316ecf8`. The check script's criterion was then changed in `4e283b47f`.

---

## Run ID legend

The prefix shows the kind of run: `t-` trains a target model, `p-` is a decomposition run from this repo's scripts, and `s-` is a Goodfire decomposition. IDs with no prefix are older plain W&B IDs.

| ID | What it is | Made by | Used in |
|---|---|---|---|
| `0hsp07o4` | the paper's TMS 5→2 target model | Goodfire | task 2 (not accessible, 403) |
| `t-bd57da97` | self-trained TMS 5→2 target model, seed 4 | Jack | task 2 (replaces `0hsp07o4`) |
| `p-fa4c3364` | first TMS decomposition of seed 4 | Jack | task 2 (crashed at the first evaluation) |
| `p-db221581` | TMS decomposition of seed 4, rerun with the `run_batch` fix | Jack | task 2 (the result) |
| `s-eab2ace8` | released SimpleStories decomposition, 400k steps (W&B name "Kim") | Goodfire | task 3 (the decomposition the PGD sweep attacks) |
| `gf6rbga0` | 2-layer SimpleStories target model, the one `s-eab2ace8` decomposes | Goodfire | tasks 3 and 4 |
| `t-9d2b8f02` | 4-layer Pile target model | Goodfire | only the extra `pile4L_timing.yaml` |

The other `t-` IDs are the seed search for the TMS target (seeds 0–19), listed in the target-training entries below.

---

## 2026-11-10 ~12:45 SGT: W&B access check (tasks 2–4)

- **Task:** check access to the Goodfire W&B runs needed by tasks 2–4, run metadata only (no download)
- **Command:** `wandb.Api().run(path)` for each path, logged in as `kelly-chan`
- **Changes from paper config:** none

| Task | W&B path | Result |
|---|---|---|
| 2 | `goodfire/spd-pre-Sep-2025/runs/0hsp07o4` (TMS 5→2 target) | 403 Forbidden |
| 3 | `goodfire/spd/runs/s-eab2ace8` (released SimpleStories decomposition) | 403 Forbidden |
| 4 | `goodfire/spd/runs/gf6rbga0` (pretrained target in `ss_llama_simple_mlp-2L.yaml`) | 403 Forbidden |

- **Deviations:** tasks 3 and 4 are blocked until access is granted. Task 2 continues with a self-trained target.

Prediction (Jack):
Interpretation (Jack):

---

## 2026-11-10 12:48–13:00 SGT: TMS 5→2 target training, seeds 0–2 (task 2)

- **Task:** train the TMS 5→2 target model, since the paper's `0hsp07o4` is not accessible
- **Commands:**
  - seed 0: `CUDA_VISIBLE_DEVICES= python param_decomp/experiments/tms/train_tms.py`
  - seeds 1, 2: `MPLBACKEND=Agg CUDA_VISIBLE_DEVICES= python jack/train_tms_seed.py <seed>` (runs `train_tms.py` unchanged except for the seed)
  - check: `python jack/check_tms_target.py <run_dir>/tms.pth`
- **Config:** the default block of `train_tms.py`: n_features 5, n_hidden 2, 0 hidden layers, tied weights, feature probability 0.05, batch size 1024, 10,000 steps, constant lr 5e-3, `at_least_zero_active`. Only the seed varies.
- **Acceptance criterion:** all 5 column norms of `linear1.weight` in [0.9, 1.1], and neighbouring columns 72° ± 10° apart (a regular pentagon)
- **Wall time:** about 11 s training per seed on CPU, plus W&B setup and upload
- **W&B:** project `param-decomp`, entity `kelly-chan-tara`

| Seed | Run | Final loss | Column norms | Neighbour gaps (°) | Result |
|---|---|---|---|---|---|
| 0 | `t-3576becc` | 0.00345 | 1.007, 1.004, 1.001, 0.999, 0.011 | 90.1, 69.0, 20.7, 90.3, 89.9 | FAIL (4 features) |
| 1 | `t-4e9b4965` | 0.0115 | 0.004, 0.029, 0.081, 0.037, 1.000 | 1.8, 0.3, 89.6, 89.9, 178.5 | FAIL (1 feature) |
| 2 | `t-5738082b` | 0.0035 | 0.006, 1.008, 1.006, 1.005, 1.018 | 90.0, 90.4, 89.3, 13.4, 76.8 | FAIL (4 features, square) |

- **Outputs:** `~/param_decomp_out/train/<run>/` (`tms.pth`, `tms_train_config.yaml`, `feature_representation_analysis.png`), logs in `jack/outputs/train_tms_seed<seed>.log`
- **Deviations:**
  - The seed 0 run hung on `plt.show()` after saving its outputs and was killed. Later runs use `MPLBACKEND=Agg`.
  - The W&B entity in `.env` was changed from the organization `kelly-chan-tara-org`, which W&B refuses to log runs to, to the team `kelly-chan-tara`.

Prediction (Jack):
Interpretation (Jack):

---

## 2026-11-10 13:20 SGT: TMS 5→2 target training, seeds 3–19 (task 2)

- **Task:** continue the seed search for the target, with every hyperparameter unchanged. Stop at the first seed that passes.
- **Command:** `MPLBACKEND=Agg CUDA_VISIBLE_DEVICES= python jack/train_tms_seed.py <seed>` for seeds 3–19, each followed by `python jack/check_tms_target.py <run_dir>/tms.pth`
- **Changes from paper config:** the paper's target `0hsp07o4` is replaced by a self-trained one. The config is the default block of `train_tms.py`; only the seed varies.
- **Acceptance criterion:** as in the previous entry
- **Wall time:** 22–30 s per seed. Seed 19 took 6262 s; its training log looks the same as the others, so the gap is outside training (possibly the laptop sleeping).
- **Results:** no seed passes. Run IDs and logs are in `jack/outputs/seed_search.txt`.

| Seed | Run | Final loss | Column norms | Neighbour gaps (°) | Result |
|---|---|---|---|---|---|
| 3 | `t-ff7439b4` | 0.00964 | 1.0, 0.0, 1.0, 0.0, 0.0 | 84.5, 90.0, 105.2, 36.6, 43.7 | FAIL |
| 4 | `t-bd57da97` | 0.00215 | 1.131, 1.141, 1.133, 1.122, 1.136 | 70.8, 72.3, 72.2, 72.7, 72.0 | FAIL (norms > 1.1) |
| 5 | `t-c1f6c2ea` | 0.00307 | 1.002, 1.003, 0.004, 1.007, 0.999 | 74.5, 90.0, 90.4, 89.8, 15.3 | FAIL |
| 6 | `t-97b44d6b` | 0.00338 | 0.002, 1.006, 0.999, 1.001, 1.007 | 90.4, 0.1, 89.7, 90.2, 89.7 | FAIL |
| 7 | `t-77f9a536` | 0.00221 | 1.132, 1.144, 1.127, 1.137, 1.124 | 71.7, 72.6, 71.9, 72.2, 71.6 | FAIL (norms > 1.1) |
| 8 | `t-ffef68ef` | 0.00596 | 0.002, 1.003, 0.002, 1.004, 1.005 | 89.7, 52.9, 9.8, 28.2, 179.4 | FAIL |
| 9 | `t-2fd73af4` | 0.0021 | 1.13, 1.136, 1.129, 1.112, 1.115 | 71.9, 71.3, 73.0, 71.6, 72.2 | FAIL (norms > 1.1) |
| 10 | `t-049e8722` | 0.0168 | 0.032, 0.064, 0.166, 0.054, 0.109 | 49.4, 16.7, 98.9, 33.9, 161.1 | FAIL |
| 11 | `t-6727b2a9` | 0.00203 | 1.12, 1.136, 1.122, 1.133, 1.14 | 71.1, 72.3, 71.9, 72.3, 72.4 | FAIL (norms > 1.1) |
| 12 | `t-0ebd67e2` | 0.00749 | 1.003, 0.002, 0.001, 1.001, 1.009 | 0.3, 89.7, 170.5, 7.8, 91.6 | FAIL |
| 13 | `t-38348978` | 0.00162 | 1.129, 1.136, 1.13, 1.13, 1.133 | 71.7, 72.5, 71.4, 72.1, 72.2 | FAIL (norms > 1.1) |
| 14 | `t-a55ca35a` | 0.00121 | 1.13, 1.129, 1.127, 1.129, 1.131 | 72.5, 72.5, 72.7, 71.7, 70.5 | FAIL (norms > 1.1) |
| 15 | `t-bedabeec` | 0.00301 | 1.01, 0.004, 0.994, 1.008, 1.009 | 91.2, 4.7, 84.8, 90.2, 89.1 | FAIL |
| 16 | `t-f19e4406` | 0.00187 | 1.128, 1.147, 1.141, 1.128, 1.128 | 71.6, 73.0, 70.8, 72.0, 72.7 | FAIL (norms > 1.1) |
| 17 | `t-b693331e` | 0.0138 | 0.027, 0.035, 0.066, 0.08, 1.0 | 1.2, 90.0, 89.8, 0.1, 178.9 | FAIL |
| 18 | `t-675cdad0` | 0.00373 | 1.003, 1.008, 1.003, 0.002, 1.005 | 29.0, 60.9, 89.4, 90.6, 90.0 | FAIL |
| 19 | `t-83228e9e` | 0.0105 | 0.0, 0.0, 1.0, 0.0, 1.0 | 2.5, 54.8, 90.0, 12.2, 200.5 | FAIL |

- **Deviations:** Task 2 is stopped; no decomposition was run. Seeds 4, 7, 9, 11, 13, 14 and 16 meet the 72° ± 10° gap criterion but have norms of 1.11–1.15, above the 1.1 bound.

Prediction (Jack):
Interpretation (Jack):

---

## 2026-11-10: change to the target acceptance criterion (task 2)

- **Old criterion:** all 5 column norms of `linear1.weight` in [0.9, 1.1], and neighbouring gaps of 72° ± 10°
- **New criterion (Jack):** all 5 column norms above 0.9, and neighbouring gaps of 72° ± 10°
- **Reason (Jack):** the upper norm limit was wrong; in a correct pentagon, column norms can exceed 1.
- **Re-evaluation of seeds 0–19:** seeds 4, 7, 9, 11, 13, 14 and 16 pass. **Seed 4 (`t-bd57da97`) is accepted** as the lowest passing seed.
- **Seed 4 `linear2.bias`:** −0.2409, −0.2463, −0.2442, −0.2511, −0.2393 (all negative)

---

## 2026-11-10: TMS 5→2 decomposition on the self-trained seed 4 target (task 2)

- **Task:** reproduce VPD on TMS 5→2 on CPU
- **Commit:** `4e283b47f`
- **Target:** **self-trained, seed 4** (`~/param_decomp_out/train/t-bd57da97/tms.pth`, W&B `kelly-chan-tara/param-decomp/t-bd57da97`), **not the paper's `0hsp07o4`**, which is not accessible (403)
- **Command:** `CUDA_VISIBLE_DEVICES= python param_decomp/experiments/tms/tms_decomposition.py jack/configs/tms_5-2_seed4.yaml`, with `.env` exported into the shell
- **Changes from paper config:** `pretrained_model_path` only
- **Success criterion:** `target_solution_error` (`IdentityCIError`) is 0 for `linear1` and `linear2` at the end of training
- **Wall time:** 35 s (crashed at step 0)
- **Run:** `p-fa4c3364` (first TMS decomposition of seed 4). Log: `jack/outputs/task2_tms_seed4.log`. Outputs: `~/param_decomp_out/decompositions/p-fa4c3364`
- **Results:** the run crashed during the first evaluation, in metric `PermutedCIPlots` (`param_decomp/plotting.py:261` → `param_decomp/utils/target_ci_solutions.py:67`), with `ValueError: Mask must have 2 dimensions, got 1`.
  - `plot_causal_importance_vals` receives `batch_shape` (4096, 5) and passes a single-feature batch `eye(5)` through the model, but the causal importance it gets back has shape (20,) for both `linear1` and `linear2` instead of (5, 20). Already the cached module inputs from `model(eye(5), cache_type="input").cache` are (5,) for `linear1` and (2,) for `linear2`, so the batch dimension is lost in the forward input cache of `ComponentModel`.
  - `pytest tests -k "tms or permute or single_feature"` gives 7 passed, 4 skipped.
- Step 0 training losses before the crash:

| Metric | Value |
|---|---|
| ImportanceMinimalityLoss | 0.2916 |
| StochasticReconLoss | 0.01187 |
| StochasticReconLayerwiseLoss | 0.005737 |
| total | 0.01848 |
| L0 linear1 / linear2 | 0.699 / 0.180 |

- **Deviations:** Task 2 is stopped, because fixing this needs a change to method code under `param_decomp/`.

Prediction (Jack):
Interpretation (Jack):

---

## 2026-11-10: bug fix for the eval crash, and task 2 rerun on the seed 4 target

- **Task:** reproduce VPD on TMS 5→2 on CPU
- **Target:** **self-trained, seed 4** (`t-bd57da97`), **not the paper's `0hsp07o4`**. Seed 4 `linear2.bias`: −0.2409, −0.2463, −0.2442, −0.2511, −0.2393.
- **Bug:** `tms_decomposition.py` passes `run_batch_first_element` (`param_decomp/models/batch_and_loss_fns.py:37`), which calls `model(batch[0])`. Training batches are `(input, labels)` tuples, so `batch[0]` is the input. In eval, `PermutedCIPlots` calls the model with a bare tensor `eye(5)`, where `batch[0]` is only its first row. The batch dimension is lost, and the causal importance becomes (20,) instead of (5, 20).
- **Fix (Jack approved), with no edit under `param_decomp/`:** `jack/run_tms_decomposition.py` replaces the module-level `run_batch_first_element` in `tms_decomposition` with a version that passes a bare tensor through unchanged and still takes `batch[0]` from tuples, then calls `main` through `fire`. Training behaviour is unchanged.
- **Command:** `CUDA_VISIBLE_DEVICES= python jack/run_tms_decomposition.py jack/configs/tms_5-2_seed4.yaml`, with `.env` exported
- **Changes from paper config:** `pretrained_model_path` only
- **Success criterion:** `target_solution_error` (`IdentityCIError`) is 0 for `linear1` and `linear2` at the end of training
- **Commit:** `630a91ae5`
- **Run:** `p-db221581` (TMS decomposition of seed 4, rerun with the fix; W&B `kelly-chan-tara/param-decomp/p-db221581`). Log: `jack/outputs/task2_tms_seed4_fixed.log`. Outputs and figures: `~/param_decomp_out/decompositions/p-db221581/`
- **Wall time:** 19 min 20 s on CPU (16 threads)
- **Check that training is unchanged:** step 0 training losses and L0 are identical to the crashed run `p-fa4c3364`.
- **Results at step 10,000:**

| Metric | Value |
|---|---|
| eval/target_solution_error linear1 / linear2 / total / total_0p2 | 0 / 0 / 0 / 0 |
| train ImportanceMinimalityLoss (importance minimality loss) | 0.4055 |
| train StochasticReconLoss (stochastic reconstruction loss) | 0.0001755 |
| train StochasticReconLayerwiseLoss | 0.00009022 |
| train total loss | 0.001482 |
| train L0 linear1 / linear2 | 0.2000 / 0.2388 |
| eval ImportanceMinimalityLoss | 0.4005 |
| eval StochasticReconLoss | 0.0001680 |
| eval StochasticReconLayerwiseLoss | 0.00009138 |
| eval StochasticHiddenActsReconLoss linear1 / linear2 / all | 0.0002958 / 0.01305 / 0.009407 |
| eval L0 (CI threshold 0.1) linear1 / linear2 | 0.1962 / 0.2407 |

- **Deviations:** the target is self-trained (seed 4), not the paper's `0hsp07o4`. The run uses the `run_batch` wrapper fix.

Prediction (Jack):
Interpretation (Jack):

---

## 2026-11-10 ~18:30 SGT: anonymous download of Goodfire runs; task 3 setup; task 4 configs

- **Why anonymous:** both of Jack's W&B accounts sit under a corporate organization and get 403 on Goodfire's public projects. Without a key, the W&B GraphQL API lists them (project access `USER_READ`).
- **Download:** the files' signed `directUrl`s were fetched with `curl`, with `WANDB_API_KEY` unset. Every file's size matches the W&B listing.

| Run | Files (bytes) | Local path |
|---|---|---|
| `goodfire/spd/runs/s-eab2ace8` (SimpleStories decomposition, name "Kim") | `final_config.yaml` (2,915), `model_400000.pth` (98,525,605) | `~/goodfire/s-eab2ace8/` |
| `goodfire/spd/runs/gf6rbga0` (2-layer SimpleStories target) | `final_config.yaml` (1,179), `model_config.yaml` (293), `tokenizer.json` (86,286), `checkpoints/model_step_99999.pt` (6,341,125) | `~/goodfire/gf6rbga0/` |
| `goodfire/spd/runs/t-9d2b8f02` (4-layer Pile target) | `final_config.yaml` (1,318), `model_config.yaml` (323), `tokenizer.json` (3,564,303), `checkpoints/model_step_99999.pt` (267,736,421) | `~/goodfire/t-9d2b8f02/` |

- **Config copies pointing at local files** (only `pretrained_model_name` changed, plus `steps` and `wandb_project` for timing):
  - `jack/configs/s-eab2ace8_final_config_local.yaml`: `pretrained_model_name` set to the local `gf6rbga0` (2-layer SimpleStories target) checkpoint. It is also placed with a symlink to `model_400000.pth` in `~/goodfire/s-eab2ace8_local/`.
  - `jack/configs/ss2L_timing.yaml`: copy of `ss_llama_simple_mlp-2L.yaml` with `steps: 1000`, `wandb_project: null`, and `pretrained_model_name` set to the local `gf6rbga0` checkpoint
  - `jack/configs/pile4L_timing.yaml`: copy of `pile_llama_simple_mlp-4L.yaml` with the same three changes, pointing at the local `t-9d2b8f02` (4-layer Pile target) checkpoint
- **Task 3 CPU check:** `CUDA_VISIBLE_DEVICES= python jack/pgd_check.py ~/goodfire/s-eab2ace8_local/model_400000.pth --check_only` passes. The decomposition loads, and the evaluation batch built with `lm_decomposition.py`'s eval data code (test split, `global_seed = seed + 1`) is (128, 512). The first run took 4 min 10 s on CPU, mostly downloading and tokenizing SimpleStories.
- **Target load check:** `gf6rbga0` (2-layer SimpleStories target, 1,583,616 parameters) and `t-9d2b8f02` (4-layer Pile target, 66,931,200 parameters) both load from local paths.
- **Notes:**
  - The run's `final_config.yaml` has no `autocast_bf16` key, so the repo default `True` applies.
  - The repo's migrations rewrite `pretrained_model_class` (`simple_stories_train...` → `param_decomp.pretrain...`), `pretrained_model_output_attr` → `output_extract`, and the top-level `lr_schedule` and `grad_clip_norm_*` into the optimizer configs. They also drop `output_loss_type` and `gradient_accumulation_steps`.
  - The run logs eval `PGDReconLoss` at 20 steps and step size 0.1 (`n_eval_steps: 5`), which is the sanity check for task 3. `wandb-summary.json` (10,891 bytes, size matches, fetched without a key into `~/goodfire/s-eab2ace8/`) gives **`eval/loss/PGDReconLoss` = 0.44288 at step 400,000**. The logged value averages 5 eval batches of 128, while the task 3 sweep uses one fixed batch.
  - Other logged values at step 400,000: `kl_ci_masked` 0.3906, `kl_stoch_masked` 0.2393, `kl_rounded_masked` 0.3885, `kl_unmasked` 0.001573, train `PersistentPGDReconSubsetLoss` 0.4208.
- **`pgd_recon_kl`:** written by Claude at Jack's explicit request on 2026-11-11 (CLAUDE.local.md assigns it to Jack). It builds a `PGDReconLossConfig` and calls `pgd_recon_loss` with `ci.lower_leaky`, matching `PGDReconLoss.update`. CPU smoke test on 2 random-token sequences: same seed gives the same value; 2 steps (3.77) > 0 steps (1.05).

Prediction (Jack):i expect the KL-Divergence to explode, scaling at a^n. 
Interpretation (Jack):
