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

---

## 2026-11-12 17:10 SGT: time 1,000 training steps, SimpleStories decomposition (task 4)

- **Task:** price the compute grant by timing 1,000 steps of the SimpleStories decomposition (2-layer SimpleStories target `gf6rbga0`) on one GPU
- **Commit:** `ca3ea18d1` (Implement pgd_recon_kl, written by Claude at Jack's request; add run ID legend and Jack's task 3 prediction to notebook), plus the uncommitted wrapper `jack/time_lm_decomposition.py`
- **GPU:** vast.ai instance C.60335820 (South Africa), NVIDIA H100 PCIe 80 GB, 50 GB disk, torch 2.8.0+cu128, bf16 supported. Nothing else runs on the GPU.
- **Code on the GPU:** a clone of tag `vpd-paper` (`74146b555`, Store run snapshots under refs/runs/* instead of branches (#494)) with this repo's `jack/` copied in. Nothing outside `jack/` differs between `vpd-paper` and `sprint1`.
- **First attempt (failed):** on an earlier vast.ai H100 PCIe instance with a 16 GB disk, the run crashed before step 0 with `OSError: [Errno 28] No space left on device` while tokenizing the SimpleStories train split. That instance was replaced by this one.
- **Command (on the GPU):** `python jack/time_lm_decomposition.py jack/configs/ss2L_timing.yaml jack/outputs/task4_ss2L_timing.json`
- **Measurement:** the wrapper calls `lm_decomposition.main` unchanged. It replaces, in memory only, the training loop's `tqdm` with a version that records a timestamp after each step (with `torch.cuda.synchronize()`), and wraps `evaluate` and `evaluate_multibatch_pgd` to time each call. Seconds per step = time between step ends minus evaluation time in that step. No training code is edited.
- **Changes from paper config (`ss_llama_simple_mlp-2L.yaml`):** `steps: 1000`, `wandb_project: null`, and `pretrained_model_name` set to the local `gf6rbga0` checkpoint (same weights as the W&B run)
- **Evaluations in this run:** step 0 is a slow evaluation (`slow_eval_on_first_step: true`), step 1000 a regular one (`eval_freq: 1000`). The step 0 time includes first-call overhead.
- **Run:** `p-e3982ca9` (outputs on the GPU at `/root/param_decomp_out/decompositions/p-e3982ca9`). Timing: `jack/outputs/task4_ss2L_timing.json`, log `jack/outputs/task4_ss2L_timing.log`. A first try on this instance crashed at step 0 because the wrapper's `tqdm` replacement had no `write` method (`jack/outputs/task4_ss2L_timing_crash_tqdm_write.log`); fixed by subclassing `tqdm`.
- **Wall time:** 471 s in total, of which 54 s until step 0 finished (model loading, faithfulness warmup of 400 steps, step 0 slow evaluation). Dataset download and tokenization happened in the crashed try and were cached.

| Measure | Value |
|---|---|
| GPU | NVIDIA H100 PCIe 80 GB |
| Median seconds per training step, steps 200–999 | 0.414 |
| Evaluation (step 1000) | 2.61 s |
| Slow evaluation (step 0, includes first-call overhead) | 28.7 s |
| Peak GPU memory allocated / reserved | 31.3 / 36.5 GiB |
| Estimated hours for 400,000 steps: 400,000 × 0.414 s + 400 × 2.61 s + 40 × 28.7 s | 46.0 + 0.29 + 0.32 = **46.6 h** |
| Cost at this instance's $2.887/h | about $135 per run |

- **Deviations:** H100 PCIe, not the cluster GPU of the paper. The slow evaluation time comes from step 0 only and includes first-call overhead. On a slow step the formula counts the regular evaluation twice, which adds under 0.3 h.

Prediction (Jack):
Interpretation (Jack):

---

## 2026-11-12 17:50 SGT: time 1,000 training steps, Pile decomposition (task 4, extra)

- **Task:** price a run of the paper's main decomposition, `pile_llama_simple_mlp-4L` (4-layer Pile target `t-9d2b8f02`). Added by Jack on top of task 4.
- **Commit:** `ca3ea18d1` (Implement pgd_recon_kl, written by Claude at Jack's request; add run ID legend and Jack's task 3 prediction to notebook), plus the uncommitted `jack/time_lm_decomposition.py`
- **GPU:** same instance as the SimpleStories timing (C.60335820, H100 PCIe 80 GB)
- **Command (on the GPU):** `python jack/time_lm_decomposition.py jack/configs/pile4L_timing.yaml jack/outputs/task4_pile4L_timing.json`
- **Changes from paper config (`pile_llama_simple_mlp-4L.yaml`):** `steps: 1000`, `wandb_project: null`, `pretrained_model_name` set to the local `t-9d2b8f02` checkpoint
- **Note:** the training data is streamed from Hugging Face (`danbraunai/pile-uncopyrighted-tok-shuffled`, `streaming: true`), so network speed can add to the time per step.
- **Result: crashed, no timing.** At step 0, about 1 min after start, `torch.OutOfMemoryError` in the persistent PGD warmup (`param_decomp/persistent_pgd.py:328`, `_interpolate_component_mask`, called from `run_param_decomp.py:297`): 76.9 GiB allocated by PyTorch out of 79.2 GiB. Run dir `p-cb87a232`. Log: `jack/outputs/task4_pile4L_timing_oom.log`.
- **Deviation:** after the error the process did not exit and held the GPU memory for about 1 h 25 min until Claude killed it, which delayed task 3. The config, unchanged from the paper's except the three keys above, does not fit on one 80 GB GPU.

Prediction (Jack):
Interpretation (Jack):

---

## 2026-11-12 17:50 SGT: PGD reconstruction loss vs number of PGD steps, SimpleStories decomposition (task 3)

- **Task:** measure how the PGD reconstruction loss of the SimpleStories decomposition `s-eab2ace8` changes with the number of PGD steps (paper Table 4)
- **Commit:** `ca3ea18d1` (Implement pgd_recon_kl, written by Claude at Jack's request; add run ID legend and Jack's task 3 prediction to notebook)
- **GPU:** same instance (C.60335820, H100 PCIe 80 GB). Runs after the Pile timing, on its own.
- **Command (on the GPU):** `python jack/pgd_check.py /home/nus_founder/goodfire/s-eab2ace8_local/model_400000.pth`
- **Settings:** n_steps in {20, 40, 80, 160, 320}, step_size = 2 / n_steps, `init: random`, `mask_scope: shared_across_batch`, seeds {0, 1, 2}, bf16 autocast as in the run (`autocast_bf16` default `True`)
- **Changes from task text:** the KL divergence is averaged over the run's 5 final evaluation batches (128 × 512 each, test split, the batches the run evaluated at step 400,000), not 1 batch. Jack's decision, so that the 20-step result is comparable with the logged value.
- **Sanity check:** the 20-step mean must be within 10% of the logged `eval/loss/PGDReconLoss` = 0.44288, otherwise the script stops before larger n_steps.
- **Prediction (Jack), written 2026-11-12 before the run:** see the task 3 setup entry above: "i expect the KL-Divergence to explode, scaling at a^n."
- **Result: sanity check failed, sweep stopped after n_steps = 20.** Started 11:16 UTC (delayed about 1 h 25 min by the hung Pile process). Log: `jack/outputs/task3_pgd_sweep.log`.

| n_steps | step_size | KL mean | KL min | KL max | wall time (s) |
|---|---|---|---|---|---|
| 20 | 0.1 | 14.021 | 13.028 | 14.720 | 34.8 |

- Logged `eval/loss/PGDReconLoss` at step 400,000: 0.44288. Ours is about 32× higher.
- **Follow-up check without PGD** (`--check_only`, same 5 batches, on the GPU; log `jack/outputs/task3_check_only_gpu.log`):

| Metric | Ours | Logged | Relative difference |
|---|---|---|---|
| `ce_kl/kl_unmasked` | 0.00259 | 0.00157 | 65% |
| `ce_kl/kl_ci_masked` | 7.471 | 0.391 | 1813% |
| `ce_kl/kl_rounded_masked` | 6.441 | 0.388 | 1558% |
| `ce_kl/kl_zero_masked` | 31.066 | 31.074 | 0.03% |

- **Deviation:** per the task text, the run stops here: the loading or the data differ from the run's. `kl_zero_masked` (all subcomponents masked out) matches; the metrics that use the subcomponents or the causal importances do not.
- **Investigation (Jack's decision 1, 2026-11-12):**
  - **Weights:** all 83 tensors in `model_400000.pth` load into `ComponentModel` and equal the loaded parameters exactly. No missing or extra keys.
  - **Code version:** W&B records the run's commit as `28f64360e` (run id sweep_20260205_012809), created 2026-02-05, with an empty `diff.patch`. It is not an ancestor of `vpd-paper`: 292 commits only on its side, 32 only on `vpd-paper`'s, merge base `57172bfd9` (Remove AliveComponentTracker (#354)). At that commit the package was `spd/`, not `param_decomp/`.
  - **Code difference in the causal importance function:** the run uses `ci_config.fn_type: global_shared_transformer`. In `vpd-paper`, `GlobalSharedTransformerCiFn.forward` (`param_decomp/models/components.py:338-340`) applies `F.rms_norm` to each layer's input activations before the input projection. At `28f64360e` it uses the raw activations. The change came in `4b3d2ed83` ((dev -> main) App and everything for the VPD paper (#355)). The same weights therefore receive differently scaled inputs.
  - **Not yet checked:** whether this difference alone accounts for the mismatch. The PGD code (`pgd_utils.py`, `pgd_masked_recon_loss.py`) also differs between the two commits, mostly in structure (`output_loss_type` → `reconstruction_loss`); not compared line by line.

Interpretation (Jack):

---

## 2026-11-13: Pile and SimpleStories run costs from Goodfire's W&B records (task 4, extra)

- **Source:** Goodfire's public W&B project `goodfire/spd`, read without a key (run config, `runInfo` GPU type and count, summary `_runtime`). No GPU used.

| Goodfire run | What it is | Batch size | Steps | GPUs | Wall time |
|---|---|---|---|---|---|
| `p-537e31f3` | full Pile decomposition, same config as `pile_llama_simple_mlp-4L.yaml` (same subcomponent counts) | 64 | 400,000 | 8× H200 | 35.9 h |
| `p-7523969c` | a second full Pile decomposition with the same config | 64 | 400,000 | 8× H200 | 36.0 h |
| `s-e2271bc2` | Pile decomposition, same config | 64 | 4,000 planned | 1× H100 80 GB | failed (no steps logged) |
| `s-6b91b739` | Pile decomposition, smaller batch | 16 | 4,000 | 1× H100 80 GB | 0.69 h |
| `s-eab2ace8` | the released SimpleStories decomposition used in task 3 | **24** | 400,000 | 1× H200 | 15.8 h |

- With batch size 64 the Pile config has only been run to completion on 8 GPUs, i.e. 8 sequences per GPU (`lm_decomposition.py:95-98` divides the batch across GPUs). Our 1-GPU attempt ran out of memory at step 0; so did Goodfire's 1× H100 attempt.
- **Deviation found:** the released SimpleStories decomposition was trained with `batch_size: 24`. The repo config `ss_llama_simple_mlp-2L.yaml`, which the task 4 SimpleStories timing used, has `batch_size: 64`.

Interpretation (Jack):

---

## 2026-11-13: check without RMS normalization in the causal importance function (task 3)

- **Task:** test whether the RMS normalization the paper code applies in the causal importance function (`GlobalSharedTransformerCiFn.forward`, `param_decomp/models/components.py:338-340`) explains why the SimpleStories decomposition's metrics don't reproduce Goodfire's logged values. Approved by Jack (option A).
- **Code:** commit `ca3ea18d1` (the pgd_recon_kl commit), plus the uncommitted `jack/check_without_ci_rmsnorm.py`. In memory only, it replaces `GlobalSharedTransformerCiFn.forward` with the version from `28f64360e` (the code Goodfire trained the SimpleStories decomposition with: raw inputs, no `F.rms_norm`), then runs `pgd_check.py --check_only`. Nothing under `param_decomp/` is edited.
- **GPU:** vast.ai instance C.60383235, NVIDIA H100 80GB HBM3 (SXM), 50 GB disk; code cloned at tag `vpd-paper`, with `jack/` copied in
- **Command (on the GPU):** `python -m jack.check_without_ci_rmsnorm /home/nus_founder/goodfire/s-eab2ace8_local/model_400000.pth`
- **Compared against:** Goodfire's logged values at step 400,000, and our values with the paper code (task 3 entry above)
- **Earlier attempt:** on the laptop CPU on 2026-11-12, stopped by Claude Code because the laptop ran low on memory; no output.
- **Result** (log `jack/outputs/task3_check_without_ci_rmsnorm.log`, about 2 min including the SimpleStories download):

| Measure (same 5 evaluation batches) | Paper code (with RMS normalization) | Without RMS normalization | Logged by Goodfire |
|---|---|---|---|
| KL, masks = causal importances (`kl_ci_masked`) | 7.471 | **0.3910** | 0.3906 |
| KL, masks = causal importances rounded to 0/1 (`kl_rounded_masked`) | 6.441 | **0.3873** | 0.3885 |
| KL, every subcomponent switched off (`kl_zero_masked`) | 31.066 | 31.066 | 31.074 |
| KL, every subcomponent fully on (`kl_unmasked`) | 0.00259 | 0.00259 | 0.00157 |

- **Deviations:** `kl_unmasked` still differs by 65% (0.0026 against 0.0016). It does not use the causal importance function, so this check does not change it.

Prediction (Jack):
Interpretation (Jack):

---

## 2026-11-13: PGD reconstruction loss vs number of PGD steps, without RMS normalization in the causal importance function (task 3)

- **Task:** the task 3 sweep, rerun now that the masked KLs match Goodfire's log when the causal importance function runs without RMS normalization (entry above). Go from Jack.
- **Code:** commit `ca3ea18d1` (the pgd_recon_kl commit), plus the uncommitted `jack/check_without_ci_rmsnorm.py`. It swaps in, in memory only, `GlobalSharedTransformerCiFn.forward` as in `28f64360e` (the code Goodfire trained the SimpleStories decomposition with), then runs `pgd_check.main` unchanged.
- **GPU:** vast.ai instance C.60383235, H100 80GB HBM3 (SXM)
- **Command (on the GPU):** `python -m jack.check_without_ci_rmsnorm /home/nus_founder/goodfire/s-eab2ace8_local/model_400000.pth`
- **Settings:** as in the first task 3 sweep entry: n_steps in {20, 40, 80, 160, 320}, step_size = 2 / n_steps, `init: random`, `mask_scope: shared_across_batch`, seeds {0, 1, 2}, averaged over the run's 5 final evaluation batches, bf16 autocast. The 20-step mean must be within 10% of the logged 0.44288, otherwise the script stops.
- **Prediction (Jack):** "i expect the KL-Divergence to explode, scaling at a^n." (written 2026-11-12, before the first sweep)
- **Result:** the sanity check passed (20-step mean 0.4490 against the logged 0.4429, 1.4% apart) and the sweep completed. Log: `jack/outputs/task3_pgd_sweep_without_ci_rmsnorm.log`. Run 17:17–17:29 UTC.

| n_steps | step_size | KL mean (3 seeds) | KL min | KL max | wall time (s) |
|---|---|---|---|---|---|
| 20 | 0.1 | 0.44904 | 0.44299 | 0.45481 | 23.3 |
| 40 | 0.05 | 0.45003 | 0.44383 | 0.45589 | 43.5 |
| 80 | 0.025 | 0.45046 | 0.44419 | 0.45646 | 85.5 |
| 160 | 0.0125 | 0.45076 | 0.44451 | 0.45681 | 169.8 |
| 320 | 0.00625 | 0.45093 | 0.44463 | 0.45679 | 338.5 |

- From 20 to 320 steps the mean rises from 0.4490 to 0.4509 (+0.4%). The spread between seeds (about 0.012) is larger than that rise.
- **Deviations:** the causal importance function runs without RMS normalization (as in the code that trained this decomposition), not as in the paper code `vpd-paper`. The KL is averaged over 5 evaluation batches, not 1.

Interpretation (Jack):

---

## 2026-11-14: PGD reconstruction loss vs number of PGD steps at a constant step size of 0.1 (task 3 rerun)

- **Task:** Jack's rerun of the task 3 sweep with a constant step size instead of step_size = 2 / n_steps, extended to 640 and 1,280 steps
- **Code:** commit `ca3ea18d1` (the pgd_recon_kl commit), plus the uncommitted `jack/pgd_constant_step.py`. It applies the same in-memory swap as `jack/check_without_ci_rmsnorm.py`: the causal importance function's `forward` as in `28f64360e` (the code Goodfire trained the SimpleStories decomposition with, no RMS normalization). It then calls `pgd_recon_kl` from `jack/pgd_check.py` once per search.
- **GPU:** a new vast.ai rental, NVIDIA H100 80GB HBM3 (SXM), 50 GB disk; code cloned at tag `vpd-paper`, with `jack/` copied in
- **Command (on the GPU):** `python -m jack.pgd_constant_step /home/nus_founder/goodfire/s-eab2ace8_local/model_400000.pth jack/outputs/task3_pgd_constant_step.jsonl`
- **Settings:**
  - n_steps in {20, 40, 80, 160, 320, 640, 1280}, step_size 0.1 at every n_steps
  - `init: random`, `mask_scope: shared_across_batch`, seeds {0, 1, 2}
  - the run's 5 final evaluation batches, bf16 autocast
  - one search per (n_steps, seed, batch), so 15 searches per step count; each search's KL is stored in the `.jsonl` file
- **Reported per n_steps:** median, geometric mean, min and max over the 15 searches
- **Sanity check:** 20 steps at step size 0.1 is the same setting as the first sweep's 20-step point. The mean over the 15 searches must be within 10% of the logged 0.44288, otherwise the script stops.
- **Estimated wall time:** 2,540 PGD steps × 15 searches. At the previous sweep's speed (0.078 s per PGD step per batch on an H100 SXM) that is about 50 min, plus about 3 min for loading. On an H100 PCIe it would be about 75 min.
- **Result:** the sanity check passed (20-step mean 0.4490 against the logged 0.4429, 1.4% apart) and the sweep completed. Run 14:23–15:09 UTC (46 min). Log `jack/outputs/task3_pgd_constant_step.log`; every search's KL is in `jack/outputs/task3_pgd_constant_step.jsonl` (105 lines).

KL with adversarially chosen masks (PGD reconstruction loss), step size 0.1, summarised over the 15 searches (5 evaluation batches × 3 seeds) at each step count. Goodfire logged 0.4429 at 20 steps:

| n_steps | median | geometric mean | min | max | wall time (s) |
|---|---|---|---|---|---|
| 20 | 0.4469 | 0.4490 | 0.4396 | 0.4590 | 22.8 |
| 40 | 0.4555 | 0.4578 | 0.4450 | 0.4707 | 43.5 |
| 80 | 0.4698 | 0.4692 | 0.4490 | 0.4921 | 85.7 |
| 160 | 0.4857 | 0.7170 | 0.4516 | 6.8681 | 170.3 |
| 320 | 0.5030 | 0.8743 | 0.4537 | 7.6621 | 339.4 |
| 640 | 0.5030 | 0.9292 | 0.4537 | 7.6631 | 677.5 |
| 1280 | 0.5030 | 0.9292 | 0.4537 | 7.6690 | 1353.9 |

KL of every search. Rows are seeds; columns are the run's 5 final evaluation batches.

| n_steps | seed | batch 0 | batch 1 | batch 2 | batch 3 | batch 4 |
|---|---|---|---|---|---|---|
| 20 | 0 | 0.4554 | 0.4537 | 0.4543 | 0.4516 | 0.4590 |
| 20 | 1 | 0.4557 | 0.4460 | 0.4469 | 0.4459 | 0.4521 |
| 20 | 2 | 0.4457 | 0.4441 | 0.4396 | 0.4418 | 0.4437 |
| 40 | 0 | 0.4653 | 0.4610 | 0.4631 | 0.4617 | 0.4656 |
| 40 | 1 | 0.4707 | 0.4555 | 0.4541 | 0.4515 | 0.4670 |
| 40 | 2 | 0.4532 | 0.4524 | 0.4450 | 0.4508 | 0.4510 |
| 80 | 0 | 0.4828 | 0.4698 | 0.4708 | 0.4738 | 0.4714 |
| 80 | 1 | 0.4896 | 0.4682 | 0.4921 | 0.4536 | 0.4852 |
| 80 | 2 | 0.4600 | 0.4585 | 0.4490 | 0.4568 | 0.4593 |
| 160 | 0 | 1.2279 | 0.4835 | 0.4857 | 0.5965 | 4.6424 |
| 160 | 1 | 0.5023 | 0.4972 | 6.8681 | 0.4565 | 0.5024 |
| 160 | 2 | 0.4746 | 0.4656 | 0.4516 | 0.4650 | 0.4665 |
| 320 | 0 | 4.9580 | 0.9515 | 0.5746 | 1.0603 | 4.6420 |
| 320 | 1 | 0.5138 | 0.5030 | 7.6621 | 0.4566 | 0.5023 |
| 320 | 2 | 0.4757 | 0.4667 | 0.4537 | 0.4679 | 0.4666 |
| 640 | 0 | 4.9659 | 1.3667 | 0.8053 | 1.3111 | 4.6420 |
| 640 | 1 | 0.5138 | 0.5030 | 7.6631 | 0.4566 | 0.5023 |
| 640 | 2 | 0.4757 | 0.4667 | 0.4537 | 0.4679 | 0.4666 |
| 1280 | 0 | 4.9659 | 1.3667 | 0.8053 | 1.3111 | 4.6420 |
| 1280 | 1 | 0.5138 | 0.5030 | 7.6690 | 0.4566 | 0.5023 |
| 1280 | 2 | 0.4757 | 0.4667 | 0.4537 | 0.4679 | 0.4666 |

- Searches with a KL above 0.6: none up to 80 steps, 3 of 15 at 160, 5 at 320, 6 at 640 and 1,280. The largest is 7.67 (seed 1, batch 2). The others stay between 0.45 and 0.58.
- At 640 and 1,280 steps, 14 of the 15 searches give the same KL to 4 decimals; only seed 1, batch 2 changes (7.6631 → 7.6690). Seed 2 also gives the same KLs from 320 steps on.
- **Deviations:** as in the previous entry: the causal importance function runs without RMS normalization (as in the code that trained this decomposition), not as in the paper code `vpd-paper`; 5 evaluation batches, not 1.

Prediction (Jack): "I think it'll get bigger as we scale it by n_steps, if we're adopting new methodology. Pooling weights from all sources, maybe by an order of 1-2 x" (written 2026-11-14, before the run)
Interpretation (Jack):

## 2026-11-22: per-document sources for the training adversary (task 5a)

- **Task:** add a per-document source scope to persistent PGD in the adversarial reconstruction loss: source shape (B, 1, C+1), one source per subcomponent per sequence, shared by all its tokens. The paper code offers (1,1,C+1) `single_source`, (1,T,C+1) `broadcast_across_batch`, (N,T,C+1) `repeat_across_batch` and (B,T,C+1) `per_batch_per_position`. The +1 is the source for the weight-delta mask.
- **Code:** commit `f8250125b` (per-document sources: wrapper, CPU check and smoke config), on `sprint1`, not pushed. Nothing under `param_decomp/` is edited.
- **Where persistent PGD keeps its sources** (`param_decomp/persistent_pgd.py`):
  - created in `PersistentPGDState.__init__` (:128-172): `match cfg.scope` picks the leading dims (:148-161), sources start U(0,1) (:163-170)
  - gradients in `get_grads` (:174-182); the all-reduce across GPUs is skipped only for `per_batch_per_position` (:138)
  - updated in `step` (:184-195): Adam (:91-104), then clamp to [0, 1]
  - expanded to (B, T, C+1) in `get_ppgd_mask_infos` (:288-297): if the leading dim is 1 or B it uses `expand`, so (B,1,C+1) already works
  - the scope in the YAML is a pydantic tagged union (`param_decomp/configs.py:506-541`); a new scope name would need a method-code edit
- **Learning rates in `ss_llama_simple_mlp-2L.yaml`:** sources: Adam, 0.01 constant after a warmup over 2.5% of steps, beta1 0.5, beta2 0.99 (:51-60). Decomposition (subcomponents and causal importance function): 3e-4, cosine decay to 3e-5 (:69-81).
- **Implementation:** `jack/run_per_document_ppgd.py` wraps `PersistentPGDState.__init__`: it runs the original, keeps only the first position of each source (`[:, :1]`) and resets Adam's state. The YAML must keep `scope: per_batch_per_position` (asserted), which also keeps the no-all-reduce behaviour. The entry point is the same `main` as `param_decomp/experiments/lm/lm_decomposition.py`.
- **CPU check:** `CUDA_VISIBLE_DEVICES= python -m jack.check_per_document_ppgd`. Goodfire's SimpleStories decomposition (`s-eab2ace8`, local copy), 2 random sequences × 16 tokens, all 12 matrices, fp32, all layers attacked.

| What was checked | Compared against | Result |
|---|---|---|
| Shape of each source | (B, 1, C+1) | (2, 1, 1153) for c_fc (C 1152): passed |
| Mask at each token | causal importance + (1 − causal importance) × the sequence's one source; the weight-delta mask equals the source's last entry at every token | exact match: passed |
| Adversarial reconstruction loss (KL) | per-position run with the per-document values copied to every token | 1.053837 vs 1.053837 |
| Source gradient | per-position gradient summed over the sequence's 16 tokens | max abs difference 0.0: passed |

- **Smoke test: not run.** No local GPU; renting one needs Jack's approval. Command: `python jack/run_per_document_ppgd.py jack/configs/ss2L_per_document_smoke.yaml` (`ss2L_timing.yaml` with `steps: 200`, `train_log_freq: 100`, so losses log at steps 0, 100 and 200). Estimate from the task 4 timing: under 15 min on one H100, about $1–3 with setup. To report: losses at steps 0, 100, 200, wall time, peak GPU memory.
- **Second config (uncommitted), with Goodfire's current adversary settings:** `jack/configs/ss2L_per_document_goodfire_hparams_smoke.yaml`. Same as the smoke config except source learning rate 0.02 (was 0.01), Adam beta1 0.01 (was 0.5), and `PersistentPGDReconSubsetLoss` with `uniform_k_subset` routing (a random subset of layers attacked each step) instead of `PersistentPGDReconLoss` (all layers). Not transferable by config: Goodfire's `adv_fraction` 0.9 and its pool of 4 sources per batch slot.
- **Deviations / things to know:**
  - A source belongs to a batch slot, not a document: slot b gets a new sequence every step, as with per-position sources.
  - The paper config trains with `PersistentPGDReconLoss` (all layers); Goodfire's training code for the SimpleStories decomposition used the subset version.
  - The smoke configs use the paper code's causal importance function (with RMS normalization). That doesn't matter here, because training starts the decomposition from scratch.

Prediction (Jack):
Interpretation (Jack):

## 2026-12-05: multi-level sources for persistent PGD (task 5b, step 2 of 6)

- **Task:** add three source levels to persistent PGD (batch, document, position) with separate Adam states, as a `jack/` monkeypatch, and check it on CPU. No GPU, no training run.
- **Code:** commit `90a6ce2b7` (multi-level sources: wrapper, CPU checks, T1/T2a/T2b configs), on `sprint1`, not pushed. It builds on `f8250125b` (task 5a, per-document sources). Nothing under `param_decomp/` is edited.
- **Files changed:** `jack/run_multilevel_ppgd.py` (new), `jack/check_multilevel_ppgd.py` (new), `jack/configs/ss2L_multilevel_T1.yaml`, `..._T2a.yaml`, `..._T2b.yaml` (new), this notebook entry (uncommitted, like the entries before it).

### Recon

1. **Git:** branch `sprint1`; `f8250125b` is in the history (it was HEAD before this step). Untracked before this step: `jack/PROJECT.md`, `jack/check_without_ci_rmsnorm.py`, `jack/pgd_constant_step.py`, `jack/time_lm_decomposition.py`, `jack/configs/ss2L_per_document_goodfire_hparams_smoke.yaml`; `jack/notebook.md` modified.
2. **Step 1 report:** it is not in this notebook; it was written to the review artifact and the chat (2026-11-26). Differences between its plan and this prompt:
   - Step 1 proposed patching the five methods on `PersistentPGDState`. Here they are overridden in a subclass, `MultiLevelPPGDState`, and the name `PersistentPGDState` inside `param_decomp/run_param_decomp.py` is replaced by a factory, so the base class stays unpatched and 5a and 5b can run in one process (needed for check 1).
   - Step 1 left `get_grads` unchanged; here it is overridden (per-level keys and the per-token probe).
   - Step 1 offered two ways to combine levels, (i) sum then clip, (ii) sum in logit space. This prompt specifies a third: plain sum, no clip in the forward pass, nested projection after every update.
   - Step 1 did not reset `r_pos` each step; this prompt does. The reset is in `update_lr`, the first persistent PGD call in each step.
3. **Order of operations** (`param_decomp/run_param_decomp.py`), confirmed:
   - `277  ppgd_states[ppgd_cfg].update_lr(step, config.steps)`
   - `297  ppgd_states[ppgd_cfg].warmup(` (n_warmup_steps updates; `persistent_pgd.py:224 all_layers = AllLayersRouter()`)
   - `305  losses = compute_losses(` → `losses.py:189 loss = ppgd_states[cfg].compute_recon_loss(` (the decomposition's forward pass, using the post-warm-up sources)
   - `329  cfg: ppgd_states[cfg].get_grads(losses[cfg], retain_graph=True)`
   - `333  total_loss.backward()`
   - `336  ppgd_states[ppgd_cfg].step(ppgd_grads[ppgd_cfg])` (first used at the next step)
   - The five methods in `param_decomp/persistent_pgd.py`: `__init__` :128, `get_grads` :174, `step` :184, `get_effective_sources` :197, `update_lr` :207 (also `warmup` :211, which calls the others and is not overridden).
4. **How 5a initialises and how its check loads data:**
   - 5a calls the original `PersistentPGDState.__init__`, which draws `167 source_data = init_fn(source_shape, device=device)` with `163 init_fn = torch.randn if self._use_sigmoid_parameterization else torch.rand`, so `torch.rand` of shape (B,T,C+1) per matrix, in `module_to_c` order, from the global torch RNG. It then keeps `[:, :1].clone()` and resets Adam.
   - `jack/check_per_document_ppgd.py` loads `s-eab2ace8` (Goodfire's SimpleStories decomposition) from `~/goodfire/s-eab2ace8_local/model_400000.pth` with `ParamDecompRunInfo.from_path` + `ComponentModel.from_run_info`. Its data are 2 × 16 **random token IDs** (`torch.randint(0, 4019, ...)`), not SimpleStories text, and it does **not** use the no-RMS-norm causal importance function. This step's check uses the same random tokens but does swap in the no-RMS-norm function.
5. **Configs and checkpoints:**
   - Paper YAML `param_decomp/experiments/lm/ss_llama_simple_mlp-2L.yaml`: `64 n_warmup_steps: 2`, `87 train_log_freq: 200`, `93 save_freq: null`. 5a's configs are in `jack/configs/` (`ss2L_per_document_smoke.yaml`: 200 steps, `train_log_freq: 100`).
   - Checkpoints: `run_param_decomp.py:418 (config.save_freq is not None and step % config.save_freq == 0 and step > 0)` or the last step, then `423 save_file(component_model.state_dict(), out_dir / f"model_{step}.pth")`, with `469 out_dir = PARAM_DECOMP_OUT_DIR / "decompositions" / run_id` (default `~/param_decomp_out/decompositions/<run_id>/`).
   - Extra state without editing `param_decomp/`: `save_file` is imported into `run_param_decomp`'s namespace, so the wrapper replaces `rpd.save_file` with a version that also writes the levels whenever a `model_*.pth` is saved.
   - All facts in the prompt's Context section checked out.

### What was built

- **Levels**, per decomposed matrix, each with the +1 weight-delta entry:
  - `r_batch` (1,1,C+1), persistent, starts at 0
  - `r_doc` (B,1,C+1), persistent per batch slot, starts with 5a's values: the same base `__init__` call and RNG, then `[:, :1]`
  - `r_pos` (B,T,C+1), reset to 0 with a fresh Adam state (m, v, step count) at the start of every step, before the warm-ups
- **Effective source:** the plain sum of the active levels; no clip in the forward pass.
- **Projection** after every update (warm-ups and main): `r_batch` to [0,1], then `r_doc` to [−r_batch, 1−r_batch], then `r_pos` to [−(r_batch+r_doc), 1−(r_batch+r_doc)]. An inactive level counts as 0, so T1's `r_doc` is clamped to [0,1] as in 5a.
- **Adam per level**, settings in `DEFAULT_LEVEL_SETTINGS` in `jack/run_multilevel_ppgd.py` (lr 0.01, beta1 0.5, beta2 0.99 for every level), overridden per config.
- **Langevin hook for step 3:** in `MultiLevelPPGDState.step`, the line after each level's `optimizer.step(...)` and before `self._project()` is marked; adding `sqrt(2 * lr_level * T) * xi` for the batch and doc levels there is one line. Not implemented.
- **Configs** (`jack/configs/`), each a copy of the 5a smoke config (200 steps, `train_log_freq: 100`, `n_warmup_steps: 2`) with `save_freq: 40` and a `multilevel_ppgd:` section:
  - `ss2L_multilevel_T1.yaml`: `levels: [doc]` (5a through the new code)
  - `ss2L_multilevel_T2a.yaml`: `levels: [batch, doc]`
  - `ss2L_multilevel_T2b.yaml`: `levels: [batch, doc, pos]`, `pos` lr 0.25
- **Command (not run):** `python jack/run_multilevel_ppgd.py jack/configs/ss2L_multilevel_T2b.yaml`
- **Checkpoints:** `ppgd_levels_{step}.pt` next to each `model_{step}.pth` in `~/param_decomp_out/decompositions/<run_id>/` (or under `$PARAM_DECOMP_OUT_DIR`). With 200 steps and `save_freq: 40`: steps 40, 80, 120, 160, 200. Each file holds, for every persistent level (batch and/or doc; T1 has doc only), the level tensors and Adam's m, v and step count. The wrapper asserts `steps / save_freq >= 5`. `MultiLevelPPGDState.load_checkpoint` reloads one; resuming a training run from it is not wired up.
- **Logging** every `train_log_freq` steps, per matrix and as `/mean` over the 12 matrices, added to the training metrics (printed, written to `metrics.jsonl`, and sent to W&B when enabled):
  - (a) `train/ppgd/{level}/mean_abs_change_per_update/...`
  - (b) `train/ppgd/frac_in_0.875_1/...`, `frac_exactly_0/...`, `frac_exactly_1/...`
  - (c) `train/ppgd/grad_snr_all_tokens/...`, `grad_snr_per_doc/...`
  - (d) `train/l0/mean` (the loop already logs `train/l0/<matrix>`)

### Checks

`CUDA_VISIBLE_DEVICES= python -m jack.check_multilevel_ppgd`. Goodfire's SimpleStories decomposition with the no-RMS-norm causal importance function, 2 random sequences × 16 tokens, all 12 matrices, fp32, all layers attacked, seed 0. About 9 s on CPU.

| Check | Compared against | Max abs difference |
|---|---|---|
| 1a T1 sources at step 0 | 5a's sources, same seed | 0 |
| 1b T1 sources after 20 updates | 5a after 20 updates | 0 |
| 1c T1 adversarial reconstruction loss (KL) after 20 updates | 5a's loss (2.269145) | 0 |
| 2a T2a effective source at step 0 | T1's effective source | 0 |
| 2b T2a loss at step 0 | T1's loss (0.950735) | 0 |
| 3a `r_doc` gradient | per-token gradient summed over each document's 16 tokens | 0 |
| 3b `r_batch` gradient | per-token gradient summed over all 32 tokens | 2.3e-10 (float32 summation order) |
| 3c `r_pos` gradient | per-token gradient | 0 |
| 4a effective source after projecting random levels (each N(0, 9)) | the range [0, 1] | min 0, max − 1 = 0 |
| 4b effective source of T2b after 20 updates | the range [0, 1] | min 0, max − 1 = 0 |
| 5 checkpoint round trip, T1 / T2a / T2b | the saved levels and Adam m, v; step counts asserted equal | 0 / 0 / 0 |

Checks 3 used T2b after 3 updates; the per-token gradient comes from the zero-valued probe. One logged step on the same toy batch gave, as means over matrices: fraction in [0.875, 1] 0.130, exactly 0 0.0008, exactly 1 0.0014, SNR over all tokens 0.157, SNR per document 0.225, mean absolute change per update 0.0006 (batch), 0.0012 (doc), 0.029 (pos). These are only to show the logging runs; random tokens, 4 updates.

### Decisions this prompt did not specify

- **Where `levels` lives:** `Config` forbids extra fields, so it is a top-level `multilevel_ppgd:` section that the wrapper removes before parsing; the rest of the YAML goes to `lm_decomposition.main(config_json=...)`.
- **Per-level learning rate schedule:** each level uses the YAML's source schedule (warm-up over 2.5% of steps, then constant) with `start_val` replaced by the level's lr; `eps` from the YAML.
- **Smoke-length configs:** T1, T2a and T2b copy the 5a smoke config (200 steps); the training causal importance function is the paper code's (with RMS normalisation), as in 5a, because training starts from scratch.
- **Base allocation:** the base `__init__` still draws the per-position (B,T,C+1) values (needed for the same RNG stream as 5a); its unused sources and Adam state are deleted afterwards.
- **Main pass vs warm-up:** the main pass is recognised as `get_grads(..., retain_graph=True)` (training loop :329); warm-ups call it with `retain_graph=False` (`persistent_pgd.py:229`). Statistics are taken only on the main pass of a logged step.
- **Per-token gradients:** taken from a zero-valued (B,T,C+1) probe added to the effective source on logged steps, for every config, T2b included (where it equals the `r_pos` gradient exactly, check 3c).
- **Gradient SNR:** per coordinate, |mean| / standard deviation (unbiased) of the per-token gradients over the token set; averaged over coordinates (and over documents for "per document"); coordinates with standard deviation 0 are left out. There is no SNR for the position level, since each position has one token.
- **(a) Mean absolute change:** the mean over elements of |change| after projection, averaged over the updates in the logged step (3: 2 warm-ups and the main update).
- **(b) Fractions:** computed on the effective source used in the decomposition's forward pass (after the warm-ups, before the main update), on the unbroadcast sum.
- **Checkpoints hold the batch and doc levels only:** `r_pos` is reset every step, so there is nothing persistent to save.
- **Check data:** random token IDs as in the 5a check, with the no-RMS-norm causal importance function.

### Not tested and open points

- The hooks into the training loop (the factory that replaces `PersistentPGDState`, and the `save_file` and `local_log` wrappers) only run in a training run, which this step did not allow.
- The committed check imports `jack/check_without_ci_rmsnorm.py`, which is still untracked; a fresh clone at `90a6ce2b7` can't run the check until that file is committed.

Prediction (Jack):
Interpretation (Jack):

## 2026-12-06: multi-level sources inside the real training loop on CPU, and run guards (task 5b, step 3a)

- **Task:** run step 2's `MultiLevelPPGDState` through Goodfire's training loop (`param_decomp/run_param_decomp.py`) on CPU, and add permanent run guards. No new features, no GPU.
- **Commits** (on `sprint1`, not pushed):
  - `c3f4420f1` (project files): `jack/PROJECT.md`, `jack/check_without_ci_rmsnorm.py`, `jack/pgd_constant_step.py`, `jack/time_lm_decomposition.py`, `jack/configs/ss2L_per_document_goodfire_hparams_smoke.yaml`, `jack/notebook.md` up to the 2026-12-05 entry. Scanned first for keys, tokens, passwords and signed URLs; none found (the only hit is a sentence saying `WANDB_API_KEY` was unset). Nothing left out.
  - `8809379ab` (guards): `jack/run_multilevel_ppgd.py` (guards), `jack/check_multilevel_ppgd.py` (guard checks), `jack/verify_multilevel_cpu_run.py` (new), `jack/configs/ss2L_multilevel_T1_cpu_loop.yaml`, `_T2a_cpu_loop.yaml`, `_T2b_cpu_loop.yaml` (new).
  - This notebook entry: committed separately after this entry.

### Recon

All facts in the prompt's Context section checked out.

1. **Construction and the factory swap.**
   - `run_param_decomp.py:43 from param_decomp.persistent_pgd import PersistentPGDState` binds the name in `run_param_decomp`'s module globals at import time.
   - `:247 ppgd_cfg: PersistentPGDState(` inside `optimize()` looks that global up when the line runs, not at import.
   - `jack/run_multilevel_ppgd.py` sets `rpd.PersistentPGDState = make_state` before calling `lm_decomposition.main`, which reaches `optimize()` through `rpd.run_experiment`. The swap is in place before `:247` runs, so it takes effect.
   - The loop does hold a pre-swap reference in the sense of the from-import, but it is the module global that the swap replaces. No other module constructs the state: `losses.py:42` and `eval.py:84` import the name for type annotations only.
2. **Checkpoints and log lines.**
   - `:61 from param_decomp.utils.run_utils import generate_run_id, save_file`, called at `:423 save_file(component_model.state_dict(), out_dir / f"model_{step}.pth")`.
   - `:59 ... import get_grad_norms_dict, local_log`, called at `:362 local_log(batch_log_data, step, out_dir)` (train) and `:403 local_log(metrics, step, out_dir)` (eval).
   - All three are module-global lookups in `run_param_decomp`, so the `rpd.save_file` and `rpd.local_log` wrappers sit on the path the loop calls. The same holds for `:35 from param_decomp.losses import compute_losses` (`:305`), which guard a wraps.
3. **Smallest settings** (all in the YAML; `Config` fields unless noted):
   - `batch_size` (PositiveInt) 2; `task_config.max_seq_len` (PositiveInt) 16; `steps` (NonNegativeInt) 4; `save_freq` (PositiveInt or null) 2; `train_log_freq` (PositiveInt) 1
   - evaluation can't be switched off: step 0 always evaluates, since `step % eval_freq == 0`. Smallest: `eval_freq` 4 and `slow_eval_freq` 4 (must be a multiple of `eval_freq`, `configs.py:1126`), `slow_eval_on_first_step: false`, `eval_batch_size` 2, `n_eval_steps` 1, `eval_metric_configs: []`. The training losses other than persistent PGD are still evaluated at steps 0 and 4.
   - `faithfulness_warmup_steps` 0
   - The command line takes only `config_path` (and `--min_checkpoints`, see Decisions); overrides go in the YAML.
4. **Loss, router, Adam.**
   - T1, T2a and T2b use `classname: PersistentPGDReconLoss`, so the main pass uses `AllLayersRouter` (`persistent_pgd.py:273-274`), all layers. The warm-ups also use all layers (`:224`). No config uses `uniform_k_subset`.
   - Warm-ups and the main update share one Adam state per level (`self.optimizers[level]`): its step count goes up by 3 per training step (2 warm-ups + 1 main). The position level's Adam state is rebuilt at every `update_lr`, so it sees only that step's 3 updates.

### Guards (permanent, on in every run)

Each raises `RunGuardError` (a `RuntimeError`, so it can't be disabled with `python -O`).

- **a. State type:** `rpd.compute_losses` is wrapped; every call checks that every value of the loop's `ppgd_states` is a `MultiLevelPPGDState` (`check_loop_states`). It first runs at step 0, after the warm-ups and before the decomposition's forward pass.
- **b. Levels file:** after each `model_{step}.pth` is saved, it checks that `ppgd_levels_{step}.pt` exists beside it (`check_levels_file_written`). Every checkpoint, not only the first. It also raises if the factory built 0 or more than 1 state.
- **c. Warm-up/main order:** `update_lr` resets a counter. In `get_grads`, the 1st to n_warmup_steps-th updates since `update_lr` must have `retain_graph=False` and the next must have `retain_graph=True`. Any mismatch, any extra update, or an update before the first `update_lr` raises. The main pass (where logging statistics are taken) is now recognised by this position, not by `retain_graph` alone. The counts are logged as `train/ppgd/n_warmup_updates` and `train/ppgd/n_main_updates`.

### Checks

`CUDA_VISIBLE_DEVICES= python -m jack.check_multilevel_ppgd` (about 14 s). Step 2's checks 1–5 still give the same results (0, except 3b 2.3e-10).

| Check | Expected | Result |
|---|---|---|
| 6a loop holds an unswapped `PersistentPGDState` | guard a raises | raises: "the training loop's persistent PGD states are ['PersistentPGDState'], not MultiLevelPPGDState" |
| 6a′ loop holds a `MultiLevelPPGDState` (control) | no error | no error |
| 6b `ppgd_levels` file missing at a checkpoint | guard b raises | raises |
| 6c main update (`retain_graph=True`) in a warm-up position | guard c raises | raises: "update 1 ... is a warm-up by position" |
| 6c warm-up (`retain_graph=False`) in the main position | guard c raises | raises: "update 3 ... is a main update by position" |
| 6c an extra update after the main update | guard c raises | raises: "update 4 ...; expected 2 warm-ups and 1 main" |
| 6c update before any `update_lr` | guard c raises | raises |
| 6c′ 2 warm-ups then 1 main, twice (control) | no error | no error |

Check 3's statistics call in the check script now does 2 warm-ups before its main update, as guard c requires.

### CPU runs of the training loop

- **Command:** `CUDA_VISIBLE_DEVICES= python jack/run_multilevel_ppgd.py jack/configs/ss2L_multilevel_<T>_cpu_loop.yaml --min_checkpoints 2`, then `python -m jack.verify_multilevel_cpu_run <config> jack/outputs/cpu_loop/<T>.log`.
- **Overrides** from `ss2L_multilevel_<T>.yaml`: the settings in Recon 3, plus `autocast_bf16: false`, `task_config.train_data_split: train[:512]` and `eval_data_split: test[:64]`.
- **First attempt stopped:** T1 with the full training split was stopped by the 5-minute limit while still tokenising the 2.1M-story split before step 0 (about 1% done after 10 s at 10 processes). It never reached training. The split slices fixed this.
- The loop runs steps 0–4 (`range(steps + 1)`); checkpoints at steps 2 and 4.

| Run | Wall time | State the loop holds | Levels files written; reload into a fresh state | Warm-up / main updates at steps 0–4 | Guard errors | Step 2's log lines |
|---|---|---|---|---|---|---|
| T1 [doc] | 29 s | `MultiLevelPPGDState` (guard a passed at every step) | `ppgd_levels_2.pt`, `_4.pt`: doc level, Adam step count 9 and 15; max abs difference 0, step counts equal | 2 / 1 at every step | none | present at all 5 steps |
| T2a [batch, doc] | 18 s | same | same files: batch and doc, step counts 9 and 15; difference 0 | 2 / 1 at every step | none | present |
| T2b [batch, doc, pos], pos lr 0.25 | 20 s | same | same files: batch and doc (pos is not saved), step counts 9 and 15; difference 0 | 2 / 1 at every step | none | present, with a pos-level change line |

- "Reload" means: load each file into a newly built state (shapes from the file, batch 2 × 16) and compare every level tensor, Adam m and v, and step count with the file.
- Adam step count 9 at step 2 = 3 training steps (0, 1, 2) × 3 updates; 15 at step 4 = 5 × 3. The checkpoint is written after that step's main update.
- "Log lines": every key from step 2 appears in each step's `metrics.jsonl` row and in the printed log:
  - mean absolute change per update for each active level
  - fraction of sources in [0.875, 1], exactly 0 and exactly 1
  - gradient SNR over all tokens and per document
  - `train/l0/mean`
  - the two update counts
- Persistent PGD loss at steps 0–4, for the record (random 2 × 16 batches, 4 steps, no meaning beyond "it runs"):
  - T1 14.71, 13.66, 12.13, 11.06, 12.37
  - T2a 16.57, 16.97, 17.11, 18.41, 27.25
  - T2b 54.54, 56.91, 56.26, 54.82, 57.19
- Outputs: logs in `jack/outputs/cpu_loop/`; run directories `~/param_decomp_out/decompositions/p-cf8d5980` (T1), `p-18d63046` (T2a), `p-ba07ced3` (T2b).

### Decisions this prompt did not specify

- **Guard a's hook:** it wraps `compute_losses`, the first loop function that receives `ppgd_states`. So it fires at step 0 after the 2 warm-ups, not before them; the warm-ups only change sources.
- **Guard b scope:** checks every checkpoint, not only the first.
- **Guard c extras:** also raises on an update after the main update and on an update before the first `update_lr`. It doesn't raise when a step ends with fewer than 3 updates, because step 2's checks update the state once per `update_lr`.
- **`--min_checkpoints` (default 5):** a new command-line option, since 4 steps with a checkpoint every 2 gives 2 checkpoints and step 2's rule asserted at least 5. Real runs keep the default.
- **CPU-loop configs:** committed as their own YAML files rather than command-line overrides, since the wrapper's command line takes only a config path.
- **Data slices** (`train[:512]`, `test[:64]`) and `autocast_bf16: false`: for CPU speed. The slices are passed unchanged to Hugging Face `load_dataset` (`param_decomp/data.py:189-192`).
- **Reload test:** compares a freshly built state after `load_checkpoint` with the file. The live state at save time isn't available after the run, but step 2's check 5 already covered a live round trip.

## 2026-12-07: scoring scripts: five-scope evaluation (F3), scorer check, pooling test (F5) (task 5b, step 5)

- **Task:** build the evaluation adversary at five scopes, the scorer check and the pooling test; test on CPU at toy size only. No GPU used.
- **Commit:** `0bd37e13e` (scoring scripts), on `sprint1`, not pushed. Files: `jack/score_scopes.py`, `jack/pooling_test.py`, `jack/check_scoring.py` (all new).

### Recon

All facts in the prompt's Context section checked out.

1. **How `pgd_recon_loss` takes a step** (`param_decomp/metrics/pgd_utils.py`):
   - One step is `r += step_size · sign(∂KL/∂r)`, then `clamp_(0, 1)` (`:63-64`). The loss is the mean KL, sum / n_positions (`:49-50`).
   - The returned KL comes from one more forward pass after the last step (`:66`).
   - **Random start:** `torch.rand` for each matrix, in `model.target_module_paths` order (`:28-40`, `:307-308`).
   - **Scopes:** `unique_per_datapoint` gives shape (B, T, C+1), the per-position scope. `shared_across_batch` gives (1, 1, C+1); its gradient goes through `all_reduce(AVG)`, which does nothing on one GPU (`:53-57`).
   - It offers no per-document or combined scope, so `jack/score_scopes.py` has its own loop. It copies `_run_pgd_loop` and reuses the repository's forward pass `_forward_with_adv_sources` (`:204-226`). Check a confirms it gives the same result as the repository's PGD.
2. **The 14 Nov batches** (`jack/pgd_check.py:final_eval_batches`, used by `jack/pgd_constant_step.py`):
   - **Which batches:** the SimpleStories `test` split, 128 sequences × 512 tokens, loader seed `config.seed + 1` = 1, the run's `dataset_seed`. The loader skips (400,000 / 1,000) × 5 = 2,000 batches and takes the next 5. These are the batches of Goodfire's final evaluation of `s-eab2ace8` (Goodfire's SimpleStories decomposition).
   - **Seeds and precision:** `torch.manual_seed(seed)` before each search, seeds 0, 1 and 2. bf16 autocast: the run's `autocast_bf16` defaults to true (`configs.py:769`). The causal importance function runs without RMS norm.
   - **Rebuilding them:** `score_scopes.build_batches` repeats this and takes the 4 batches after them for carry-over. The first call saves all 9 to `jack/outputs/scoring_batches.pt`; later calls reuse that file.
3. **Scorer-check targets** (640-step rows of `jack/outputs/task3_pgd_constant_step.jsonl`):
   - **6 of 15** searches exceed KL 0.6. The **median is 0.502984**.
   - The 6: seed 0 on all 5 batches (4.966, 1.367, 0.805, 1.311, 4.642) and seed 1 on batch 2 (7.663).
4. **Which causal importance function T1, T2a and T2b train with:** **the one with RMS norm.** This branch's `GlobalSharedTransformerCiFn.forward` applies `F.rms_norm` to each input (`param_decomp/models/components.py:339`), and `jack/run_multilevel_ppgd.py` doesn't patch it. Score them with `--ci_rmsnorm True`. Score `s-eab2ace8` without (`--ci_rmsnorm False`, the default).
5. **How to run the training adversary against a frozen decomposition:** drive `MultiLevelPPGDState` outside the loop. Reasons:
   - **The loop changes the decomposition:** it calls `total_loss.backward()` and the decomposition's optimiser steps every step (`run_param_decomp.py:333`, `:440`). Freezing it would need more patches.
   - **The loop builds its decomposition from the config:** it would need extra wiring to start from `s-eab2ace8`.
   - **The driver repeats the loop's calls in the same order:** `update_lr`, `warmup` (2 updates, all layers), `compute_recon_loss`, `get_grads(retain_graph=True)`, `step`, as at `:277-336`.
   - **The order is still checked:** guard c is inside the state, so it stays on.

### CPU checks

`CUDA_VISIBLE_DEVICES= python -m jack.check_scoring`: Goodfire's SimpleStories decomposition, random tokens, 2 sequences × 16 tokens, fp32, 5 steps at step size 0.1; 31 s.

| Check | Compared against | Max abs difference / result |
|---|---|---|
| a. Batch-wide scope: final KL | the repository's PGD through `pgd_recon_kl`, same batch, seed 0, 5 steps | 0 (11.913103 vs 11.913103) |
| a. Batch-wide scope: final sources | the same run's sources, read from `_run_pgd_loop` | 0 |
| b. Combined scope with r_doc held at 0: KL and effective sources | batch-wide scope, same seed | 0 and 0 |
| b. Staged scope with f = 1: KL and sources | per-document scope, same seed | 0 and 0 |
| b. First loss of the per-position stage | KL at the per-document result it starts from (3 per-document steps) | 0 |
| c. Carry-over applied to the original batch | the original harm (per-document scope) | 0 |
| d. Pooling test, 5 steps per scope: effective sources | the range [0, 1] | per-document [0, 1]; batch-wide [0, 0.248]; combined [0, 1] |
| d. Pooling test: updates per step, guard errors | 2 warm-ups + 1 main (asserted every step); guard c on | as expected; no guard error. Adam step count 18 = 6 steps × 3 |
| d. Pooling test: decomposition | its parameters before the run | 0 change |
| e. `score_scopes.main`, every scope, K = 2 starts, M = 1 unseen batch, 2 toy batches | finite numbers | 7 runs (3 single scopes, combined, staged at 0.25, 0.5, 0.75), 28 rows, all finite |

The pooling test's rho values on 4 toy steps (median 0.55–0.65) only show that the code runs.

### GPU commands (not run)

Before running, copy to the GPU machine:
- `~/goodfire/s-eab2ace8_local/`;
- `jack/outputs/task3_pgd_constant_step.jsonl`, which the scorer check needs;
- after the first run there, `jack/outputs/scoring_batches.pt`, which must travel with every later scoring run so all decompositions are scored on the same batches.

| Run | Command |
|---|---|
| Scorer check (batch-wide, 14 Nov batches and seeds, 640 steps, bf16; prints our 15 KLs next to the 14 Nov ones, the count above 0.6 and the median) | `python -m jack.score_scopes --check` |
| F3 on `s-eab2ace8` (default budget: 5 batches, K = 8, 640 steps, step 0.1, M = 4, all scopes, staged at 0.25 / 0.5 / 0.75, bf16) | `python -m jack.score_scopes --out_path jack/outputs/f3_s-eab2ace8.csv` |
| F5 on `s-eab2ace8` (per-document, batch-wide, combined; 24 sequences per batch, N = 2,000, M = 4) | `python -m jack.pooling_test --out_path jack/outputs/f5_s-eab2ace8.jsonl` |
| F3 on one of our runs (trained with RMS norm) | `python -m jack.score_scopes --checkpoint ~/param_decomp_out/decompositions/<run>/model_<step>.pth --ci_rmsnorm True --out_path ...` |

### Time estimates on one H100 SXM

- **Basis:** the 14 Nov sweep, which took 45.2 s per 640-step search at 128 × 512 (0.0705 s per PGD step, batch-wide, bf16).
- **Not yet measured:**
  - per-position and per-document sources are larger tensors, so those scopes may be somewhat slower;
  - F5 assumes cost scales linearly with batch size, which tends to underestimate at small batches.

| Run | Arithmetic | Estimate |
|---|---|---|
| Scorer check | 15 searches × 45.2 s, plus loading and building the batches | about 13 min |
| F3 on one decomposition, default budget | 7 runs (3 single scopes, combined, 3 staged) × 5 batches × 8 starts × 45.2 s = 12,656 s; carry-over adds about 1,120 forward passes (about 30 s) | **about 3.5 h** |
| F5, N = 2,000, 3 scopes | per step: 3 masked forward+backward passes at 24 × 512 (about 0.013 s each) + target, causal importance and CI-masked forward passes (about 0.013 s), so about 0.05 s × 2,001 steps × 3 scopes ≈ 5 min, up to about 11 min if small batches are less efficient; plus about 9 min to tokenise the training split the first time | about 15–20 min |

F3 takes over an hour, so these options would cut it. Defaults unchanged.

| Cut | Searches per batch | Estimate |
|---|---|---|
| One staged fraction (0.5) | 5 runs × 8 = 40 | 2.5 h |
| K = 2 at the fine scopes (per-position, per-document, staged), K = 8 at batch-wide and combined | 2 × 8 + 5 × 2 = 26 | 1.6 h |
| 3 batches instead of 5 | 56 × 3 batches | 2.1 h |
| One staged fraction and K = 2 at the fine scopes | 22 | 1.4 h |
| All three | 22 × 3 batches | about 50 min |

### Decisions the prompt left open

- **Starts:** start k uses `torch.manual_seed(k)`, k = 0 … K−1, the same for every batch and scope. So starts 0–2 at batch-wide scope repeat the 14 Nov searches exactly.
- **CI-masked KL:** computed as Goodfire's `kl_ci_masked` (`metrics/ce_and_kl_losses.py:115-118`): mask = causal importance (`lower_leaky`), with **no weight-delta term**, as the mean KL per position. The adversary's KL includes the weight delta with its own source, as in the repository's PGD. Harm = adversary KL − CI-masked KL on the same batch.
- **Staged:** round(f × steps) per-document steps, then the remaining steps per-position, so every scope gets 640 steps in total.
- **Combined:** both levels take steps of 0.1.
- **Carry-over:**
  - per start, the mean over the M unseen batches of harm on unseen / harm on the original batch;
  - "worst start" is the start with the highest harm on each batch, averaged over batches;
  - "mean over starts" averages over all starts and batches;
  - the ratio is unstable when the original harm is near 0; on the toy batches it came out slightly negative.
- **Unseen batches:** the 4 test-split batches straight after the 5 final-evaluation batches, always built from `s-eab2ace8`'s config whichever decomposition is scored. `jack/outputs/` isn't tracked by git.
- **L0:** per matrix, the mean over the 5 evaluation batches, using the run's `ci_alive_threshold` (0 for `s-eab2ace8`). "Overall" is the sum over the 12 matrices.
- **F5 starts:** the batch level starts at 0, as in `MultiLevelPPGDState`; the document level starts at 5a's random values. So F5's batch-wide scope starts from 0, unlike F3's random start.
- **F5 learning rate:** `update_lr` still runs every step (guard c and the log-step logic need it), and then each level's lr is set to 0.01. This skips the 2.5% warm-up ramp.
- **F5 harm:** computed at every step, which costs one extra CI-masked forward pass per step. It's logged every 50 steps, and the mean is over every step from 230 to N.
- **F5 carry-over:** uses the first 24 sequences of each unseen batch, because the sources have 24 slots. The sources applied are the effective ones (sum of the active levels).
- **rho:** |mean| / sample std of each entry's main-update gradient over steps 230–N. Entries whose gradient never varies are left out and counted separately. The run also reports the fraction of entries with 4/rho² < N − 230.
- **Frozen decomposition:** in both scripts, causal importances are computed without a graph and every parameter has `requires_grad` set to False. F5 compares the whole `state_dict` before and after, and asserts it hasn't changed.
- **F5 settings:**
  - persistent PGD settings come from the T1 YAML: 2 warm-ups, Adam β1 0.5, β2 0.99, ε 1e-8, attacking all layers;
  - the training split is loaded as `lm_decomposition.py` loads it (loader seed `config.seed` = 0);
  - each scope restarts the loader, so all three scopes see the same batch sequence;
  - bf16 is on by default, as in training.
- **Scorer check:** `--check` runs batch-wide only, with seeds 0, 1 and 2, and skips carry-over.

Prediction (Jack):

Interpretation (Jack):

## 2026-12-08: getting the training runs ready (task 5b, step 6)

- **Task:** add a straightness log and noise floors to the logs, close guard c's gap, add T2c and two F5 arms, write the smoke and full-run configs and a run guide. Nothing was run on a GPU.
- **Commit:** `cff7c5dbd` (training-run preparation), on `sprint1`, not pushed. The notebook and project status are committed separately after this entry.
- **Files changed:**
  - `jack/run_multilevel_ppgd.py`, `jack/check_multilevel_ppgd.py`, `jack/pooling_test.py`, `jack/check_scoring.py`, `jack/score_scopes.py` (peak-memory print only), `jack/verify_multilevel_cpu_run.py`.
- **Files new:**
  - Configs: `jack/configs/ss2L_multilevel_T2c.yaml`, `jack/configs/ss2L_full_{T1_seed0,T1_seed1,T2a,T2b,T2c}.yaml`, `jack/configs/ss2L_smoke_{same five}.yaml`.
  - Scripts and guide: `jack/check_run_configs.py`, `jack/cache_data.py`, `jack/run_status.py`, `jack/smoke_tests.sh`, `jack/train_and_score.sh`, `jack/RUNS.md`.

### Recon

1. **What the T1, T2a and T2b configs set:** they're identical except `multilevel_ppgd`.
   - **Run length and data:** `steps` 200, `batch_size` 64, `task_config.max_seq_len` 512, `seed` 0, `task_config.train_data_split` `train`, `eval_data_split` `test`.
   - **Decomposition learning rates:** `components_optimizer.lr_schedule` cosine from 3e-4 to 0.1× with no warm-up, plus `grad_clip_norm` 0.01. `ci_fn_optimizer.lr_schedule` is the same cosine schedule.
   - **Source learning rates:** each source level uses the persistent PGD `optimizer`, Adam with β1 0.5 and β2 0.99. `lr_schedule` has `start_val` 0.01, `warmup_pct` 0.025 and `fn_type` constant. T2b overrides the position level's lr to 0.25.
   - **Saving, logging and evaluation:** `save_freq` 40, `train_log_freq` 100, `eval_freq` 1000, `slow_eval_freq` 10000, `eval_batch_size` 128, `n_eval_steps` 1, `slow_eval_on_first_step` true.
   - **Everything else:** `autocast_bf16` true, `faithfulness_warmup_steps` 400, `wandb_project` null, `pretrained_model_name` set to the local path of `gf6rbga0` (2-layer SimpleStories target).
   - **What a document is: sequences are packed.** `tokenize_and_concatenate` joins the stories with `[EOS]` and cuts the token stream into 512-token rows (`param_decomp/data.py:92-128`). The test split's 21,371 stories became 11,992 rows, and sample rows held 1–3 `[EOS]` tokens. So a "document", the unit of a per-document source, is one 512-token row holding about 2 stories, often cut mid-story.
2. **The smoke config and the GPU-rental skill.**
   - **`jack/configs/ss2L_per_document_smoke.yaml`:** the paper YAML with `steps` 200, `train_log_freq` 100, `wandb_project` null and the local target path. It equals T1 without `save_freq` and `multilevel_ppgd`.
   - **`vast-gpu-runs` skill, renting:** a single GPU with reliability ≥ 99%, ≥ 16 CPU cores, disk ≥ 50 GB and Max CUDA ≥ 12.8. It covers multi-GPU machines only for the Pile run, which needs 8.
   - **`vast-gpu-runs` skill, set-up:** clone `vpd-paper` from GitHub, rsync `jack/` (never push), `uv sync --no-cache`, rsync `~/goodfire/` (359 MB), `chown`, run scripts as modules, use tmux, and watch for hung processes after crashes. Never copy `.env`; no keys are needed because W&B is off.
   - **Hourly rate:** the skill doesn't record one, and neither does the notebook.
3. **Data loading and caching:**
   - **Pipeline:** `load_dataset(split)`, then `shuffle(seed = dataset_seed or config.seed)`, then `dataset.map(tokenize, num_proc=10)`, then a DataLoader (`data.py:189-250`).
   - **The cache:** Hugging Face stores the result of the map step in its cache, keyed by a fingerprint of the shuffled dataset and the function.
   - **Measured on the laptop:** a second load with seed 0 skipped tokenisation (3.9 s instead of 6.4 s); seed 2 tokenised again. So the cache holds once per machine and per shuffle seed:
     - training split: shuffle seed = `config.seed`;
     - evaluation split: shuffle seed = `config.seed + 1`.
   - **Consequences:** T1 at seed 1 needs its own tokenised copy. F5 (shuffle seed 0) shares the seed-0 copy. `jack/cache_data.py <config>...` builds the cache.
4. **Peak memory at 24 sequences per step (scaled):**
   - **Starting point:** the measured 31.3 GiB at 64 sequences includes the paper config's per-position sources, Adam state and gradient, about 3.6 GiB. The rest, about 27.7 GiB, scales to about 10.4 GiB at 24 sequences; parameters and optimiser state add about 0.4 GiB.
   - **T1 and T2a:** sources under 1 MB, plus the zero-valued probe and its gradient on logged steps, 0.7 GiB. Total ≈ 11.5 GiB allocated, about 13.5 GiB reserved.
   - **T2b and T2c:** the position level adds r, Adam m, Adam v and the gradient, 4 × 0.34 GiB. Total ≈ 12.8 GiB allocated, about 15 GiB reserved.
   - **Sharing a GPU:** two or four runs fit on one 80 GB H100 by memory. They would share its compute.
5. **Does `[doc, pos]` work without a batch level? Yes, with no code change.** `active_levels` keeps `LEVEL_ORDER` order, so the document level is projected first, to [0, 1], and the position level next, to [−r_doc, 1 − r_doc] (`_project`). The document level starts at 5a's values and the position level at 0. Checks 2c and a 100-step CPU training-loop run confirm it.

### Changes

- **Straightness** (persistent levels only: batch and document):
  - **What it measures:** over windows of 100 steps (300 updates), per entry |Σ updates| / Σ |updates|.
  - **Which entries count:** an update is the change after projection. An entry is left out if the projection changed it at any update in the window, or if it never moved.
  - **What's logged:** `train/ppgd/<level>/straightness/<matrix>` and `/mean`, `straightness_frac_left_out`, `straightness_floor` (2.2/√n) and `straightness_n_updates`. They appear in the log row of the step that closes the window (100, 200, …).
- **SNR floors:** `train/ppgd/grad_snr_{all_tokens,per_doc}_k` (B·T or T) and `_floor` (0.8/√k), logged beside log (c).
- **Guard c, incomplete steps:** raises `RunGuardError` if a step ended with fewer than `n_warmup_steps` + 1 updates. It's checked at the next `update_lr`, after training ends in `run()`, and at the end of each F5 arm. Only the check scripts switch it off, with `check_complete_steps=False`.
- **F5 arms:**
  - per-document;
  - batch-wide from 0;
  - batch-wide from F3's seed-0 start;
  - batch-wide from F3's seed-2 start;
  - combined.

  The F3-start arms draw `torch.rand` on the model's device right after `torch.manual_seed(seed)`, exactly as F3's `random_sources` does.
- **Peak GPU memory:** printed at the end of training, F3 and F5.

### Checks (CPU)

`CUDA_VISIBLE_DEVICES= python -m jack.check_multilevel_ppgd` (21 s) and `python -m jack.check_scoring` (32 s). All earlier rows are unchanged (0, except 3b 2.3e-10).

| Check | Expected | Result |
|---|---|---|
| 2c T2c vs T1 at step 0: effective source and loss | equal | difference 0 and 0 (0.950735 both) |
| 2c T2c after 20 updates: every effective source | in [0, 1] | min 0, max − 1 = 0 |
| 5 checkpoint round trip T2c | exact | 0 |
| 6c a step with only 2 updates | guard c raises at the next `update_lr` | raises: "a step ended with 2 source updates; expected 2 warm-ups and 1 main update" |
| 6c a last step with only 2 updates | raises at the end-of-training check | raises |
| 6c′ complete steps (control) | no error | no error |
| 7a constant update, batch level | straightness 1 | 1.000000, 0 left out |
| 7b raw random-sign updates of fixed size (no Adam) | the prompt's floor, 2.2/√n = 0.127 | **0.0462 = 0.80/√n.** The floor does not hold for raw updates |
| 7c Adam (β1 0.5, β2 0.99) on random-sign gradients, the same sign for a step's 3 updates | within 10% of 2.2/√n | 0.1169 = 2.03/√n, −7.9% (asserted). The earlier simulation with Gaussian gradients gave 2.19/√n |
| 7d constant push into the upper bound, document level | fraction left out = fraction at 1; kept entries straight | 0.2675 vs 0.2675; kept straightness 1.000000 |
| d F5: start of the seed-0 and seed-2 arms | equal to F3's batch-wide start | difference 0 and 0 |
| d F5: all 5 arms, 5 steps | sources in [0, 1], 2 + 1 updates per step, decomposition unchanged | all passed |
| Config check (`python -m jack.check_run_configs`) | the 5 full configs differ only in `multilevel_ppgd` and `seed`; smoke differs from full only in `steps`, `save_freq`, `train_log_freq` | passed |
| T2c through the real training loop on CPU (100 steps, 2 × 16 tokens, data slices; 95 s) | runs; straightness logged at step 100; no guard error | 2 + 1 updates at every logged step, 5 levels files reload exactly, persistent sources in [0, 1], no NaN, doc straightness 0.294 (floor 0.127), 0 guard errors |

About the floor: the 2.2/√n floor holds for updates that pass through Adam with momentum β1 = 0.5 when a step's 3 updates see the same gradient noise. That is the real training pipeline. For independent fixed-size updates, the floor is 0.80/√n.

### Estimates (H100; cost at $3.30/h, which "about $15" per 4.5 h run implies, since the skill records no rate)

- **Measured:** 0.414 s per step and 31.3 GiB at 64 sequences (H100 PCIe); evaluations 2.61 s and 28.7 s; 45.2 s per 640-step batch-wide search (H100 SXM).
- **Scaled:** everything else, linear in the batch size.

| Job | Peak memory | s/step | Wall time | Cost |
|---|---|---|---|---|
| Training T1 (each seed), T2a | about 11.5 GiB (scaled) | about 0.155 (scaled) | about 4.5 h | about $15 |
| Training T2b, T2c | about 12.8 GiB (scaled) | about 0.165 (scaled, plus the position level's work) | about 4.8 h | about $16 |
| F3 per decomposition, sprint budget (staged f = 0.5 only) | not measured | — | 2.5 h (scaled) | $8.3 |
| Scorer check, plus building the batches | not measured | — | about 0.3 h | $1 |
| F5, 5 arms × 2,001 steps | small | about 0.05 (scaled) | 8–20 min | about $1 |
| 4 smoke tests | as training | — | about 0.2 h | $0.7 |
| Set-up per machine, plus tokenising each seed | — | — | 10 min + 10–20 min per seed (scaled from the laptop's rate) | $1.5 |

| Plan | Wall time | GPU-hours | Cost |
|---|---|---|---|
| One GPU per run plus one for checks, F3 and F5; without T2b and T2c | about 8.5 h | about 26 | about $86 |
| Same, with T2b and T2c | about 11.4 h | about 41.5 | about $137 |
| Everything on one H100, without T2b and T2c | about 25 h | 25 | about $82 |
| Everything on one H100, with T2b and T2c | about 40 h | 40 | about $131 |

### Decisions the prompt left open

- **Straightness, which levels:** only the persistent levels. The position level is reset every step, so it has no 300-update history.
- **Straightness, which entries count:** "held at a bound" means the projection changed the entry at least once in the window. Entries that never moved are also left out, and `frac_left_out` counts both. The `/mean` is the mean over matrices of each matrix's mean over kept entries; a matrix with no kept entries is skipped.
- **Straightness, timing:** the window is counted in steps, by `update_lr` calls, and is logged at the call that closes it.
- **Floor check:** the floor check (7c) feeds Adam the same random sign for a step's 3 updates. 7b reports the raw case.
- **Guard c switch:** a constructor flag, `check_complete_steps` (default True). The check scripts pass False where they update once per `update_lr`.
- **F5 naming:** the arguments are renamed from `--scopes` to `--arms`, and the jsonl records carry the arm name. The F3-start arms draw on the model's device; F3 does the same, so on a GPU both use the CUDA generator.
- **T2c:** keeps T2b's position lr of 0.25.
- **T1's second seed:** seed 1. The seed changes both the initialisation and the data order, because the training shuffle seed is `config.seed` when `dataset_seed` is unset.
- **Full configs:** keep the paper's evaluation settings and `faithfulness_warmup_steps` 400. `save_freq` 20,000 gives checkpoints at 20k, 40k, 60k, 80k and 100k. W&B stays off.
- **Smoke configs:** written for all 5 arms. The guide runs 4 (T1 seed 0, T2a, T2b, T2c), as the prompt lists.
- **Helper scripts:** added to keep the guide's commands short and exact: `cache_data.py`, `run_status.py`, `smoke_tests.sh`, `train_and_score.sh`. `verify_multilevel_cpu_run.py` now also prints:
  - loss and L0 per logged step;
  - the NaN count;
  - the range of the saved levels' effective sources;
  - the number of guard errors and tracebacks;
  - straightness with its floor.
- **Guide plan:**
  - rent the training GPUs only after G0's checks pass;
  - run F3 and F5 together on G0;
  - each training GPU scores its own run, chained with `&&`, so a crash skips scoring;
  - T2b and T2c wait for Jack's reading of F3.

Prediction (Jack):

Interpretation (Jack):

## 2026-12-08: pre-run checks on a rented H100 (task 5b, RUNS.md section 2)

- **Machine:** vast.ai, 1× H100 80GB HBM3 (SXM), 192 cores, 50 GB disk. torch 2.8.0+cu128, bf16 supported.
- **Code:**
  - started at `cf06e9f4e` (step 6 notebook commit);
  - `9e471d150` fixed the scorer's default checkpoint path, which pointed to `/root/...` on this machine;
  - `533973a5f` fixed the run-output path in `train_and_score.sh` and `RUNS.md` (outputs go to `$HOME/param_decomp_out` = `/root/...`).
- **Set-up:** 56 min. `uv sync` downloaded at about 1 MB/s. Tokenising and caching the training split, shuffle seed 0, took 3 min; the dataset download was fast.
- **Logs:** copied to `jack/outputs/g0_checks/`. `jack/outputs/scoring_batches.pt` (4.7 MB) is now on the laptop.

| Check | Expected | Result | Wall time |
|---|---|---|---|
| Baseline: CI-masked KL of `s-eab2ace8` (Goodfire's SimpleStories decomposition) without RMS norm | 0.390561, as Goodfire logged | 0.390956 (0.10%). Also: rounded-mask KL 0.38733 vs 0.38846; zero-mask KL 31.066 vs 31.074; unmasked KL 0.00259 vs 0.00157 (both tiny) | 3 min |
| Scorer check: batch-wide, 14 Nov batches and seeds, 640 steps, bf16 | the 15 KLs of 14 Nov | **all 15 identical** (difference 0); 6 of 15 above 0.6, median 0.502984, the same as 14 Nov | 14.4 min, including building the scoring batches |
| Smoke T1 seed 0, `p-274e8d0e` | see the criteria below | total loss 26.99 → 19.26; L0 mean 296.7 → 57.1 | 63 s |
| Smoke T2a, `p-c572439b` | same | 26.99 → 21.07; L0 296.7 → 76.8 | 64 s |
| Smoke T2b, `p-aabc5b40` | same | 26.99 → 13.45; L0 296.7 → 17.1 | 66 s |
| Smoke T2c, `p-530e7385` | same | 26.99 → 12.46; L0 296.7 → 16.2 | 66 s |

Every smoke test passed every criterion:
- 2 warm-ups + 1 main update at every logged step;
- no NaN and no guard error or traceback;
- 5 levels files, each reloading with difference 0;
- saved sources within [0, 1];
- straightness logged at steps 100 and 200, every value above the floor of 0.127. At step 200: T1 doc 0.217; T2a batch 0.223, doc 0.249; T2b batch 0.187, doc 0.209; T2c doc 0.193.

Measured, replacing the step 6 estimates:

| | T1, T2a | T2b, T2c | Step 6 estimate |
|---|---|---|---|
| Peak GPU memory allocated | 25.16 GiB | 27.12 GiB | 11.5 / 12.8 GiB: **about 2× too low** |
| Seconds per step, steps 100–200 (tqdm elapsed) | 0.12 | 0.13 | 0.155 / 0.165 |
| 100,000 steps plus evaluations | about 3.5 h | about 3.8 h | 4.5 / 4.8 h |

- **Memory:** two runs fit on one 80 GB H100 by memory, not four.
- **Evaluation times:** not measured here (eval_freq 1000 > 200 steps). The step 0 slow evaluation is inside the start-up, about 22 s before step 1.

Prediction (Jack):

Interpretation (Jack):

## 2026-12-09: task 5b step 7, launch: stopped, no machine (Taipei 13:26)

- **What happened:**
  - **G0:** at 13:26 Taipei, ssh to G0 (the H100 of the pre-run checks) was refused three times, and the host answered ping but the port was closed. Jack then said he had terminated that machine, so its disk is gone: the smoke-run checkpoints and the tokenised-data cache. The small outputs were already home: `jack/outputs/g0_checks/` and `jack/outputs/scoring_batches.pt`.
  - **Second machine:** the prompt's slot was left unfilled (`<paste its ssh command here, or write: none>`).
  - **Nothing launched:** the prompt approves no new rentals, so no run was launched and no script was written. Nothing was destroyed or deleted by me.

### Recon

1. **G0:** not reachable; terminated by Jack. No F3, F5 or training run had been started on it after the checks.
2. **Second machine:** none given.
3. **Loss terms in the smoke runs** (200 steps; logged at steps 0, 20, …, 200; from `jack/outputs/g0_checks/smoke_*.log`):

| Term (coefficient) | T1 seed 0 | T2a | T2b | T2c |
|---|---|---|---|---|
| Persistent PGD reconstruction loss (0.5), steps 0 / 20 / 200 | 7.292 / 30.18 / 27.27 | 7.292 / 36.86 / 27.57 | 7.292 / 46.27 / 20.47 | 7.292 / 44.08 / 18.77 |
| Stochastic reconstruction loss, subset (0.5), steps 0 / 200 | 5.409 / 3.165 | 5.409 / 3.239 | 5.409 / 3.937 | 5.409 / 3.907 |
| Importance minimality loss (0.001), steps 0 / 200 | 20,580 / 3,909 | 20,580 / 5,239 | 20,580 / 1,225 | 20,580 / 1,077 |
| Faithfulness loss (1e7), steps 0 / 200 | 6.4e-9 / 1.4e-8 | 6.4e-9 / 4.2e-8 | 6.4e-9 / 2.3e-9 | 6.4e-9 / 5.1e-9 |
| Total, steps 0 / 200 | 26.99 / 19.26 | 26.99 / 21.07 | 26.99 / 13.45 | 26.99 / 12.46 |

Every logged step is in the logs. Step 20 is shown because step 0 can't separate the arms (see the next point).

- **Is the step-0 persistent PGD loss higher with the position level? No: it is identical in all four arms, 7.292.**
  - **Why:** the source learning rate ramps up from 0 over the first 2.5% of steps (`lr_schedule.warmup_pct: 0.025`). At step 0 every level's lr is 0, so the 2 warm-ups change nothing, and all four arms see the same decomposition, batch and sources.
  - **Consequence:** step 0 can't test whether the position level strengthens the attack. In the 100,000-step runs the ramp lasts 2,500 steps.
  - **At step 20** (lr already up; the decompositions have trained for 20 steps and differ slightly): T2b 46.27 vs T2a 36.86 (+26%); T2c 44.08 vs T1 30.18 (+46%).
- **Which terms make T2b's and T2c's total lower at step 200** (each term × its coefficient, vs T1 and T2a):
  - **importance minimality:** 0.001 × 1,225 = 1.23 (T2b) and 1.08 (T2c), against 3.91 (T1) and 5.24 (T2a). This is the largest single difference, 2.7–4.2;
  - **persistent PGD reconstruction:** 0.5 × 20.47 = 10.23 (T2b) and 9.39 (T2c), against 13.63 (T1) and 13.79 (T2a), so 3.4–4.4 lower;
  - **stochastic reconstruction is slightly higher:** 1.97 and 1.95 against 1.58 and 1.62, about +0.35;
  - **faithfulness:** negligible in every arm (≤ 0.42).
- **Consequence for the T2b/T2c launch rule:** its extra condition ("the position level raises the step-0 persistent PGD loss for both pairs") can never pass, because step 0 is identical by construction. It would need another test, for example step 20, or a step after the 2,500-step ramp. That is Jack's call.

### Waiting on Jack

- **A machine to run on:** a new rental, which needs approval and an ssh command. The tokenised-data cache must be rebuilt there (about 3 min per seed on G0). `scoring_batches.pt` is on the laptop and goes up with the code.
- **The rule for T2b and T2c:** how to test "the position level raises the persistent PGD loss" now that step 0 can't.

Prediction (Jack):

Interpretation (Jack):

## 2026-12-09: task 5b step 7, launch on a 4× H200 machine (Taipei 13:39)

- **Machine:** Jack's new vast.ai rental, 4× H200 NVL (141 GB each), 384 cores, 1.5 TB RAM, 50 GB disk, CUDA 13.0 driver, torch 2.8.0+cu128.
  - Downloads run at about 90 MB/s: set-up took 2.6 min, and caching each seed's data took under 2 min.
  - Copy-back is fast too: 7 MB in 7 s.
  - Code is at `44eb37079` (job markers and T2b/T2c rule), with `scoring_batches.pt` from the laptop.
- **Mapping:** the prompt's two-machine plan, with this machine as both machines, so no job waits on another:

| GPU | Job | Started | Expected finish (Taipei) |
|---|---|---|---|
| 0 | T1 seed 0 (baseline run, `p-ecb4b4a3`), then F3 on its final checkpoint | 13:39 | training about 16:35; scoring about 19:05 |
| 1 | T1 seed 1 (`p-50605c9a`), then F3 | 13:39 | same |
| 2 | T2a (combined-sources run, `p-b59e1b8e`), then F3 | 13:39 | training about 16:45; scoring about 19:15 |
| 3 | baseline check, then F3 on Goodfire's SimpleStories decomposition, then F5, then the T2b/T2c rule | 13:39 | F3 about 16:15, F5 about 17:00 |

- **Speeds:** training 10.1–10.5 steps/s (0.10 s/step, faster than the H100's 0.12–0.13). F3 per-position searches take 43 s each, as on the H100.
- **The first 1,800–1,900 steps of each training run:**
  - no guard error, traceback or NaN in `metrics.jsonl`;
  - 2 warm-ups + 1 main update every logged step;
  - every logged SNR is above its floor, and every straightness value above 0.127:

| Run | Step | Total loss | Persistent PGD loss | L0 mean | SNR, all tokens (floor 0.0072) | SNR, per document (floor 0.0354) | Straightness |
|---|---|---|---|---|---|---|---|
| T1 seed 0 | 1,900 | 3.67 | 4.02 | 19.7 | 0.063 | 0.171 | doc 0.549 |
| T1 seed 1 | 1,900 | 3.73 | 4.04 | 19.6 | 0.057 | 0.168 | doc 0.484 |
| T2a | 1,800 | 3.51 | 3.85 | 33.2 | 0.057 | 0.146 | doc 0.456, batch 0.196 |

- **GPU memory in use at step about 1,800:** 10.8 GB per training run (nvidia-smi), and 47.5 GB for F3. Peak memory is printed at the end of each run.
- **Baseline on the H200:** CI-masked KL 0.390956, identical to the H100.

### Every job's outputs

- `jack/run_job.sh <name> <command>` writes `jack/outputs/results/<name>.DONE` or `.FAILED`.
- It then copies the logs, CSV, JSON and JSONL files, and each run's `metrics.jsonl` and `final_config.yaml`, into `jack/outputs/results/` on the machine.

### The T2b/T2c rule (`jack/t2_rule.py`, chained in `jack/f3_f5_then_rule.sh`)

- **When it runs:** after F5.
- **What it checks:** median of the worst harm per batch, staged (f = 0.5) ≥ 1.2 × per-document, and staged higher on at least 4 of the 5 batches.
- **What it writes:** the numbers and decision to `jack/outputs/results/t2_rule.json`.
- **Why it won't launch T2b and T2c:** the chain was started with `position_level_raises_loss False`, because step 0 can't show it (the 9 Dec 13:26 entry).
- **CPU check `jack/check_t2_rule.py`:** 5 made-up summaries, all decided as expected:
  - +30% on 5 of 5 batches: launches;
  - exactly +20% on 4 of 5: launches;
  - +30% but only 3 of 5 higher: doesn't launch;
  - 5 of 5 higher but only +10%: doesn't launch;
  - F3 passes but the position flag is False: doesn't launch.
- **To launch by hand** if Jack decides the position level does raise the loss: `CUDA_VISIBLE_DEVICES=3 bash jack/train_and_score.sh T2b` and the same for T2c, each in its own tmux session.

### Commands (laptop)

```bash
E="ssh -i $HOME/.ssh/vastai_ed25519 -p 40973 -o BatchMode=yes -o LogLevel=ERROR"; R=root@107.208.248.229; P=/home/nus_founder/Projects/param-decomp
${=E} $R "cd $P && source .venv/bin/activate && ls jack/outputs/results/*.DONE jack/outputs/results/*.FAILED; for a in T1_seed0 T1_seed1 T2a; do python -m jack.run_status jack/outputs/full_\$a.log; done"
rsync -az -e "$E" $R:$P/jack/outputs/results/ jack/outputs/h200_run/results/            # small outputs
rsync -az -e "$E" $R:/root/param_decomp_out/decompositions/ ~/param_decomp_out/decompositions/   # checkpoints (fast on this machine)
```

### Decisions this prompt did not specify

- **One machine, both plans:** the prompt's G0 and second machine became GPU 3 and GPUs 0–2 of one machine.
- **Baseline check rerun first on GPU 3:** a new GPU type (3 min).
- **Checkpoints:** copy-back is fast here, so they could come home after the runs; that's Jack's call, because the prompt said to leave them on the machine.

Prediction (Jack):

Interpretation (Jack):

## 2026-12-09: task 5b step 8 and task 5c, T5 (Langevin noise) and T5b (SAC adversary) (Taipei 19:16–20:05)

### Recon

1. **Machine (4× H200, 20:02):**
   - GPUs 1 and 2 were idle at the start.
   - **GPU 3:** T2b, training step 74,301 at 8.3 steps/s. Training ends about 20:55, scoring about 23:25.
   - **GPU 0:** T2c, training step 44,777 at 9.4 steps/s. Training ends about 21:40, scoring about 00:10.
   - Facts in the prompt that were out of date, none of which changes the task: G0 was already gone; T1 and T2a had finished scoring.
2. **`MultiLevelPPGDState.step`:**
   - r_doc's Adam update is `self.optimizers[level].step(...)` inside the level loop; projection is `self._project()` after the loop (`jack/run_multilevel_ppgd.py`).
   - The current scheduled learning rate is `self.optimizers["doc"]._lr`, set by `update_lr` through `set_lr(get_scheduled_value(...))`.
   - Noise goes right after the doc level's Adam step, before `_project`.
3. **`pooling_test.py`:** it keeps per-entry sums and sums of squares of the main-update gradients, but only returns rho's median, 90th percentile and fraction. F4 therefore keeps its own per-entry sums, scaled by B so they are per-slot gradients dL_b/dr_b.
4. **SAC hooks:**
   - **Where 5a's sources come from:** `base_init` draws `torch.rand`, and `MultiLevelPPGDState.__init__` cuts the result to `[:, :1]`.
   - **Forward pass and main update:** the training loop's forward pass calls `compute_recon_loss` → `get_effective_sources()`. The main update calls `get_grads(losses[cfg], retain_graph=True)` on that same loss, so it reuses the forward pass's sample.
   - **Causal importance:** each step's causal importance `ci.lower_leaky` reaches `state.warmup(...)`, which runs before every other call (`param_decomp/run_param_decomp.py:299-305`).
5. **Configs and launcher:**
   - T1 configs: `jack/configs/ss2L_smoke_T1_seed0.yaml` (200 steps) and `ss2L_full_T1_seed0.yaml`.
   - Launcher: `bash jack/train_and_score.sh <arm> [module]`. This step added the module argument, needed for SAC.

### Files and commits (sprint1, not pushed)

| Commit | What |
|---|---|
| `4832abea2` | Langevin option, logs (mean \|noise\|, mean \|Adam step\|, fraction at 0 or 1), CPU checks 8a–8c, `jack/temperature_sweep.py` (F4) |
| `b170436e2` | `jack/run_sac_ppgd.py` (SAC state, its own guard `type(s) is SACPPGDState`), `jack/check_sac_ppgd.py`, `jack/sac_kappa_sweep.py` (F6), T5 and T5b configs, config check |
| `5eef6771f` | `jack/sac_smoke_gate.py`, `jack/t5b_chain.sh`, T1 400-step reference config `ss2L_smoke400_T1_seed0.yaml`, `train_and_score.sh` module argument |
| `a37da95d1` | `jack/t5_smoke_check.py`, `jack/t5_chain.sh` |
| `10d576b05` | F4 also reports harm over steps 230 to the end |

### CPU checks (2 sequences × 16 tokens, fp32, Goodfire's SimpleStories decomposition)

| Check | Result |
|---|---|
| 8a: langevin_T = 0 vs T1, sources after 20 updates | max difference 0 |
| 8b: noise std over 10,000 draws vs sqrt(2 lr T), lr ∈ {0.01, 0.05}, T ∈ {0.015, 0.15} | +0.19% in all four |
| 8c: langevin_T = 0.15, 20 updates | sources in [0, 1] (min 0, max 1) |
| SAC a: analytic KL gradient q(1−q)(h − logit π) vs autograd | 1.1e-11 |
| SAC b: α = 0, mean loss over 16 samples before and after 20 warm-ups | 1.048 → 1.883 (rises) |
| SAC c: KLbar after 20 warm-ups, α = 100 N vs α = 0 | 9.5e-9 vs 9.7e-3 |
| SAC d: L = 0 for 10 steps | h unchanged (difference 0); log α 0 → −1.000 |
| SAC e: κ = 1e-4 for 10 steps | log α 0 → +1.000 |
| SAC f: prior recompute | switched entries reset to logit(new π) with Adam state 0, others unchanged (error 0; 14 switched) |
| SAC g: global RNG state after building the state, SAC vs T1 | equal |
| SAC h: checkpoint round trip (h, Adam state, log α) | difference 0 |
| Config check | T5 differs from T1 seed 0 only in `langevin_T`; T5b only in `level_settings` and `sac` (both full and smoke) |

All step 2–6 checks still pass.

### F4: Langevin temperature sweep

Against Goodfire's SimpleStories decomposition, frozen; per-document arm; 24 sequences; lr 0.01; 2,000 steps; T = 0 from step 1,500 in every arm. "Harm" is the adversary's KL minus the CI-masked KL on the same batch. Rho is the per-entry |mean|/std of the main-update gradient over steps 230–1,500.

| T | Forward-pass harm, 230–1,500 | Predicted drop (null) | Measured drop | Quench harm, 1,950–2,000 | Carry-over: unseen harm (ratio) | On a bound, 1,000–1,500: measured / predicted | rho median / p90 |
|---|---|---|---|---|---|---|---|
| 0 | 0.335 | – | – | 0.965 | 0.802 (0.84) | 0.607 / 0.512 | 0.454 / 1.064 |
| 0.005 | 0.612 | 0.036 | −0.277 | 1.732 | 1.758 (1.02) | 0.383 / 0.354 | 0.413 / 1.016 |
| 0.015 | 0.688 | 0.112 | −0.353 | **2.518** | 2.125 (0.85) | 0.274 / 0.254 | 0.352 / 0.946 |
| 0.05 | 0.142 | 0.337 | 0.193 | 2.153 | 2.280 (1.05) | 0.181 / 0.166 | 0.296 / 0.876 |
| 0.15 | −0.077 | 0.782 | 0.412 | 0.270 | 0.139 (0.51) | 0.120 / 0.109 | 0.157 / 0.399 |

- **T = 0 arm vs F5's per-document arm:** mean harm over steps 230–2,000 is 0.4923, against F5's 0.4923. A rerun of the T = 0 arm alone on GPU 2 (20:02) reproduced every number, so the batch stream and source start match F5.
- **Chosen T = 0.015:** the arms with quench harm ≥ 1.2 × T = 0's (1.158) are 0.005, 0.015 and 0.05. The best is 2.518 (T = 0.015); only T = 0.015 is within 10% of it, so 0.015 is the smallest such T. It's written into `ss2L_{full,smoke}_T5.yaml`; it was also the placeholder.
- **Implementation choices for the null prediction:**
  - sigma_c is the std of the per-slot gradient dL_b/dr_bc, which is B × the batch-mean gradient;
  - the predicted on-bound fraction uses the same interpolation rule as the harm table, including scaling below rho 0.1;
  - entries with zero gradient variance count as 0.
- Peak GPU memory: 7.5 GiB.

### F6: SAC κ sweep

Against Goodfire's SimpleStories decomposition, frozen; the same batch stream; lr 0.05; 2,000 steps. The prior is fixed from the mean causal importance on the 4 unseen batches: per matrix, the top quarter gets 0.8, the rest 0.05 and the weight-delta entry 0.5.

| κ | Mean forward-pass harm, 230–2,000 | Harm at the most likely sources (r = 1 where q > 0.5), last batch | KLbar / κ, last 50 steps | Change in log α, last 500 steps | π = 0.05 entries with q > 0.5 (of 127,872) | π = 0.8 entries with q < 0.5 (of 42,624) |
|---|---|---|---|---|---|---|
| 0.02 | 0.118 | 0.191 | 1.000 | −0.001 | 0 | 11 |
| 0.05 | 0.183 | 0.216 | 1.000 | +0.001 | 479 | 374 |
| 0.1 | 0.231 | **0.251** | 0.999 | +0.022 | 1,690 | 2,208 |

- **Chosen κ = 0.1:** all three settled (log α moved < 0.1), and 0.1 has the highest harm at the most likely sources. It's written into `ss2L_{full,smoke}_T5b.yaml`.
- F6 started at 19:28 and took 7 min; peak memory 6.5 GiB.

### T5b smoke test (gate): FAILED, so T5b was not launched

400 steps, κ = 0.1, GPU 2, 19:37. Run directory `p-10b21685` (T5b smoke); the reference is `p-6a7b5490` (T1 seed 0 config with the same 400-step settings, run first on GPU 2).

| Condition | Value | Pass |
|---|---|---|
| log α range over steps 350–400 < 0.1 | 0.398 (3.21–3.61) | no |
| mean KLbar / κ over steps 350–400 in 0.8–1.25 | 0.916 | yes |
| total loss at step 400 < step 0's | 4.38 < 27.61 | yes |
| L0 at step 400 within 2× of the T1 reference | 15.4 vs 59.4 (factor 3.9) | **no** |
| NaN | 0 | yes |
| Guard errors / tracebacks | 0 / 0 | yes |

- **Every 50 steps** (log α / KLbar/κ / L0 / mean q of the top quarter / mean q of the rest):
  - step 0: −0.10 / 0.00 / 296.7 / 0.80 / 0.050
  - step 100: 3.38 / 2.72 / 26.6 / 0.68 / 0.173
  - step 200: 2.95 / 1.39 / 20.6 / 0.75 / 0.114
  - step 300: 3.08 / 1.29 / 17.4 / 0.76 / 0.107
  - step 400: 3.21 / 0.93 / 15.4 / 0.78 / 0.088
- **Prior recomputes:** at steps 100, 200, 300 and 400 they switched 778, 210, 170 and 488 entries, each resetting those entries' h.
- **T1 reference L0:** 71.2, 60.6, 58.2 and 59.4 at steps 100–400.
- **Why not rerun:** the run is deterministic for a given config, and changing settings would be choosing what to try next, so I didn't rerun. T5b will not launch tonight; GPU 2 is idle from 20:05.

### T5: launched

- **T5 smoke test** (200 steps, `p-828af084`, GPU 1, 19:35): passed.
  - Logged mean |noise| per update at steps 20–200: 0.01380–0.01383, against sqrt(2·0.01·0.015)·sqrt(2/π) = 0.01382; largest error 0.14%.
  - 5 levels files, sources in [0, 1], no NaN, no traceback.
- **T5 full run** (`p-c9576a4e`, GPU 1), started about 19:35:
  - **Step 15,900, 20:02:** 10.4 steps/s, no NaN, no guard error or traceback. Total loss 1.08, L0 39.4.
  - **Noise logs:** mean |noise| per update is 0.0028 at step 100 and 0.0062 at step 500, during the source lr ramp over the first 2,500 steps. At step 3,000 it is 0.0138, as expected.
  - **Other logs at step 3,000:** mean |Adam step| 0.0072, fraction at 0 or 1 0.265, straightness 0.066.

| GPU | Job | Started | Expected end (Taipei) |
|---|---|---|---|
| 0 | T2c training, then scoring (not touched) | 18:38 | training about 21:40, scoring about 00:10 |
| 1 | T5 training, then F3 scoring (`--ci_rmsnorm True`, f = 0.5) | 19:35 | training about 22:20, scoring about 00:50 |
| 2 | idle (T5b not launched) | – | – |
| 3 | T2b training, then scoring (not touched) | 17:37 | training about 20:55, scoring about 23:25 |

### Commands (laptop)

```bash
E="ssh -i $HOME/.ssh/vastai_ed25519 -p 40973 -o BatchMode=yes -o LogLevel=ERROR"; R=root@107.208.248.229; P=/home/nus_founder/Projects/param-decomp
${=E} $R "cd $P && ls jack/outputs/results/*.DONE jack/outputs/results/*.FAILED; source .venv/bin/activate; for a in T2b T2c T5; do python -m jack.run_status jack/outputs/full_\$a.log; done"
rsync -az -e "$E" --exclude scoring_batches.pt $R:$P/jack/outputs/ jack/outputs/h200_run/
rsync -az -e "$E" --include '*/' --include metrics.jsonl --include final_config.yaml --exclude '*' $R:/root/param_decomp_out/decompositions/ jack/outputs/h200_run/runs/
```

### Decisions this prompt did not specify

- **Guard a:** made strict (`type(s) is cls`), so a SAC state fails the T1 guard and the reverse.
- **Seeds:**
  - the Langevin generator is seeded with the run seed;
  - SAC's sample generator with seed + 1, and its logging generator (for the Hamming distance) with seed + 2.
- **SAC prior timing:**
  - h = logit(π) is set at step 0's first warm-up, once causal importance exists. h's initial values come from the same `torch.rand` call as T1's, then are overwritten, so the global RNG matches T1 (check g).
  - The EMA starts at step 0's mean causal importance.
  - The prior is recomputed at steps 100, 200, … during that step's warm-up call.
- **SAC alpha:** updated after the main update, using KLbar measured at the main pass, before that update.
- **SAC logs:**
  - h's standard deviation uses a 100-step window that restarts every 100 steps;
  - the price uses the last 20 main passes;
  - the Hamming distance uses two Bernoulli(q) draws per slot.
- **SAC prior per entry:** the prior is per subcomponent and shared by all slots, so "entries switched" counts subcomponents.
- **F6:**
  - "the decomposition's mean causal importance" is taken as the mean over the 4 fixed unseen batches;
  - "harm at the most likely sources at the end" is measured on the last training batch.
- **Gate:** "log α moves less than 0.1" is read as max − min over the logged steps 350–400 (logged every 10 steps).
- **T5 smoke check:** mean |noise| within 5% of sqrt(2 lr T)·sqrt(2/π), at logged steps after the lr ramp.
- **Small cleanup:** I deleted my own 60-step F4 test files (`jack/outputs/f4_test*`) on the machine at 19:23. They were made minutes earlier and are not run outputs.

Prediction (Jack):

Interpretation (Jack):

## 2026-12-09: task 5c, T5b retry (Taipei 20:15–20:36): not launched

- **Changes:** κ stays 0.1 (F6's pick). The prior is recomputed every 1,000 steps (first at step 1,000), in both the smoke and full configs. The smoke run is 800 steps, so no recompute falls inside it.
- **New gate** (`jack/sac_smoke_gate.py`):
  - mean log α over steps 750–800 minus its mean over 700–750, needs |difference| < 0.1;
  - mean KLbar/κ over 700–800 in 0.8–1.25;
  - total loss at the last step below step 0's;
  - no NaN, no guard error;
  - L0 finite and above 0.
  - It exits 2 when α is the only failure.
- **Chain:** `jack/t5b_retry_chain.sh` on GPU 2, started 20:27 after a 2-min F4 rerun (below). Commit `915a8e4b1` (T5b retry).

| Smoke run | Mean log α, early / late half of the window | Difference | Mean KLbar / κ | Total loss, step 0 → end | L0 at half / end | Prior switches | NaN / guard / traceback | Verdict |
|---|---|---|---|---|---|---|---|---|
| 800 steps, prior every 1,000 (`smoke_T5b_800`) | 3.299 / 3.018 (700–750 / 750–800) | −0.281 | 0.988 | 27.61 → 3.68 | 16.3 (400) / 13.1 (800) | none | 0 / 0 / 0 | fails only α |
| Fallback: 1,600 steps, prior every 2,000 (`smoke_T5b_1600`) | 2.721 / 2.551 (1,500–1,550 / 1,550–1,600) | −0.170 | 1.001 | 27.61 → 2.71 | 15.2 (800) / 11.7 (1,600) | none | 0 / 0 / 0 | fails only α |

- **log α every 10 steps:**
  - 800-step run, steps 700–800: 3.49, 3.42, 3.32, 3.19, 3.07, 2.97, 2.91, 2.90, 2.95, 3.09, 3.29.
  - Fallback, steps 1,500–1,600: 3.37, 3.07, 2.72, 2.36, 2.07, 1.93, 1.99, 2.26, 2.66, 3.08, 3.40.
- **What the trace shows:** the swing is about 0.6 peak to peak at step 800 and about 1.5 at step 1,600, with a period of about 100 steps. It is not decaying, even though no recompute happened in either run.
- **Verdict:** the fallback also failed on α, and it was the one allowed. Per the prompt, **T5b was not launched.**
  - Decision log: `jack/outputs/h200_run/t5b_retry_decision.log` ("gate exit 2 at 20:34").
  - `ss2L_full_T5b.yaml` keeps prior_every 1,000; it changes only if the fallback passes.
  - The fallback's config `jack/configs/ss2L_smoke1600_T5b.yaml` was written by the chain.
  - GPU 2 is idle from 20:35.

### F4 on-bound prediction as lower and upper bounds

Rerun of the T = 0 arm on GPU 2, 20:27, reproducing the earlier numbers exactly. Below rho = 0.1:
- **lower bound:** the rho/0.1-scaled value;
- **upper bound:** the rho = 0.1 row.

| T | Measured on a bound, 1,000–1,500 | Predicted, lower | Predicted, upper |
|---|---|---|---|
| 0 | 0.607 | 0.512 | 0.519 |
| 0.005 | 0.383 | 0.354 | 0.360 |
| 0.015 | 0.274 | 0.254 | 0.258 |
| 0.05 | 0.181 | 0.166 | 0.169 |
| 0.15 | 0.120 | 0.109 | 0.112 |

### Still running (not touched)

| GPU | Job | Expected end (Taipei) |
|---|---|---|
| 0 | T2c, then scoring | about 00:10 |
| 1 | T5, then scoring | training about 22:20, scoring about 00:50 |
| 3 | T2b, then scoring | about 23:25 |

Check progress and bring results home with the commands in the step 8 entry above.

Prediction (Jack):

Interpretation (Jack):

## 2026-12-09: task 5c, T5b second retry (Taipei 20:41–20:53): launched

- **Smoke run** (GPU 2, 20:43, 1,200 steps, `jack/configs/ss2L_smoke1200_T5b.yaml`):
  - κ 0.1, λ_α 0.02;
  - α starting at 33.697, the 800-step run's mean α over steps 100–300 (21 logged values);
  - prior recomputed every 2,000 steps, so no recompute inside the run. With 1,000 a recompute would have fallen at step 1,000, inside the window.
- **Code:** `jack/run_sac_ppgd.py` takes `alpha_lr` (λ_α, default 0.1); `jack/t5b_pick.py` applies the pick rule; the chain is `jack/t5b_retry2_chain.sh`. Commit `86c3eb3e9` (second retry). The SAC CPU checks still pass.

| Window | log α peak to peak | Mean KLbar / κ |
|---|---|---|
| This run (λ_α 0.02), steps 1,000–1,200 | 1.25 | 0.868 |
| Fallback run (λ_α 0.1), steps 1,400–1,600 | 1.73 | 1.068 |

| Step | Total loss | L0 |
|---|---|---|
| 0 | 27.61 | 296.7 |
| 400 | 2.89 | 18.6 |
| 800 | 2.48 | 12.9 |
| 1,200 | 2.56 | 10.4 |

- **Pick: λ_α = 0.02, starting α 33.697.** Peak to peak 1.25 < 1.73, and KLbar/κ 0.868 is within 0.8–1.25. No NaN, no guard error, and the loss at step 1,200 is below step 0's.
- **T5b full run** (`p-90b00fa6`, GPU 2):
  - launched 20:46 through `run_job.sh` with `train_and_score.sh T5b jack.run_sac_ppgd`;
  - settings: κ 0.1, prior recomputed every 1,000 steps, λ_α 0.02, starting α 33.697 (committed `ss2L_full_T5b.yaml`);
  - expected: training ends about 23:40 (9.6 steps/s), scoring about 02:10 Taipei.
- **First 3,700 steps (20:53):** no NaN, guard error or traceback; 9.6 steps/s.

| Step | log α | KLbar / κ | Entries switched at the recompute | Total loss | L0 |
|---|---|---|---|---|---|
| 0 | 3.50 | 0.00 | – | 27.61 | 296.7 |
| 500 | −5.39 | 0.90 | – | 2.05 | 20.6 |
| 1,000 | 2.61 | 0.07 | 3,194 | 2.13 | 27.3 |
| 1,500 | 1.82 | 0.96 | – | 2.00 | 42.7 |
| 2,000 | 1.99 | 0.39 | 2,548 | 1.95 | 44.8 |
| 2,500 | 1.87 | 0.89 | – | 1.61 | 44.3 |
| 3,000 | 1.96 | 0.60 | 2,384 | 1.65 | 45.8 |
| 3,500 | 1.76 | 1.11 | – | 1.43 | 50.5 |

- **Why log α fell early:** the learning rate on h ramps up over the first 2,500 steps. h barely moves at first, KLbar stays low and α falls (−5.39 at step 500), then recovers. Settings were not changed after launch.

| GPU | Job | Expected end (Taipei) |
|---|---|---|
| 0 | T2c, then scoring | about 00:10 |
| 1 | T5, then scoring | about 00:50 |
| 2 | T5b, then scoring | training about 23:40, scoring about 02:10 |
| 3 | T2b, then scoring | about 23:25 |

```bash
E="ssh -i $HOME/.ssh/vastai_ed25519 -p 40973 -o BatchMode=yes -o LogLevel=ERROR"; R=root@107.208.248.229; P=/home/nus_founder/Projects/param-decomp
${=E} $R "cd $P && ls jack/outputs/results/*.DONE jack/outputs/results/*.FAILED; source .venv/bin/activate; for a in T2b T2c T5 T5b; do python -m jack.run_status jack/outputs/full_\$a.log; done"
rsync -az -e "$E" --exclude scoring_batches.pt $R:$P/jack/outputs/ jack/outputs/h200_run/
```

Prediction (Jack):

Interpretation (Jack):

## 2026-12-10: read-only audits of T1 seed 0 vs T1 seed 1 (CPU)

- **Commit:** `e7ec450d5` (audit scripts). Nothing under `param_decomp/` or `nano_param_decomp/` changed; no GPU.
- **Commands:** `CUDA_VISIBLE_DEVICES= python -m jack.audit_cancellation` (40 s), then `CUDA_VISIBLE_DEVICES= python -m jack.audit_t1_logs`.
- **Recon:**
  - `Components.U` is (C, d_out) and `Components.V` is (d_in, C), so `U_mat = U.T`, `V_mat = V`. The target weight is `model.target_weight(k)` and the weight delta is `model.calc_weight_deltas()[k]` (target minus V@U, transposed to (d_out, d_in)).
  - Eval columns in `metrics.jsonl`: `ce_kl/kl_ci_masked`, `l0/0.0_total`, `loss/PGDReconLoss` (20-step PGD).
  - F3 files: `jack/outputs/h200_run/f3_T1_seed0.csv`, `f3_T1_seed1.csv`. T2c's run is `p-a9b3d458`.
- **Deviations:** the scaffold was reformatted by ruff, with no logic change. Both assertions passed on all 11 checkpoints and 12 matrices.
- **Outputs:** `jack/outputs/h1_cancellation_audit.json` (with per-matrix values), `h2_h3_log_audit.json`.

**Weight cancellation, mean over the 12 decomposed matrices** (R2 = sum of squared subcomponent norms / squared norm of their sum; R1 = the same with unsquared norms; cancel_frac = size of the negative cross terms / squared norm of the sum; cos = pairwise cosine between subcomponents):

```
name             |      R2 |      R1 | cancel_frac | delta_rel |  cos_p01 |  cos_min
s-eab2ace8_400k  |   1.571 |   21.94 |       1.582 |    0.0014 |  -0.0258 |  -0.2705
T1_s0_20k        |   1.197 |   23.18 |       1.110 |    0.0015 |  -0.0187 |  -0.0877
T1_s0_40k        |   1.075 |   20.36 |       0.848 |    0.0012 |  -0.0178 |  -0.1223
T1_s0_60k        |   1.089 |   20.06 |       0.857 |    0.0008 |  -0.0183 |  -0.1406
T1_s0_80k        |   1.108 |   20.06 |       0.897 |    0.0006 |  -0.0190 |  -0.1693
T1_s0_100k       |   1.112 |   20.01 |       0.919 |    0.0005 |  -0.0194 |  -0.1781
T1_s1_20k        |   1.196 |   23.17 |       1.113 |    0.0016 |  -0.0189 |  -0.0887
T1_s1_40k        |   1.071 |   20.33 |       0.846 |    0.0013 |  -0.0178 |  -0.1020
T1_s1_60k        |   1.082 |   20.02 |       0.851 |    0.0008 |  -0.0182 |  -0.1253
T1_s1_80k        |   1.099 |   20.01 |       0.886 |    0.0005 |  -0.0190 |  -0.1444
T1_s1_100k       |   1.106 |   20.00 |       0.913 |    0.0004 |  -0.0196 |  -0.1506
```

**Logged evals, and the batch-wide F3 harm of each of the 8 starts:**

```
run       |   step | CI-masked KL | total L0 | 20-step PGD KL
T1_seed0  |  10000 |       0.7659 |   646.76 |        12.3156
T1_seed0  |  20000 |       0.8422 |   378.33 |         6.1282
T1_seed0  |  40000 |       0.5784 |   170.67 |         4.6352
T1_seed0  |  60000 |       0.5216 |    87.29 |         5.0295
T1_seed0  |  80000 |       0.5195 |    61.09 |         2.5803
T1_seed0  | 100000 |       0.5787 |    52.91 |         2.1406
T1_seed1  |  10000 |       0.7092 |   623.58 |        12.0861
T1_seed1  |  20000 |       0.8550 |   390.11 |         6.8066
T1_seed1  |  40000 |       0.5455 |   167.83 |         3.9142
T1_seed1  |  60000 |       0.5232 |    87.80 |         6.2889
T1_seed1  |  80000 |       0.5065 |    60.93 |         4.6967
T1_seed1  | 100000 |       0.4983 |    52.93 |         2.4510
T2c       |  10000 |       7.0491 |   541.11 |        22.4144
T2c       |  20000 |       0.4218 |   454.40 |        29.9080
T2c       |  40000 |       0.5817 |   194.45 |         8.0741
T2c       |  60000 |       0.3997 |   115.90 |        25.3483
T2c       |  80000 |       0.6379 |    71.80 |        22.4709
T2c       | 100000 |       4.8757 |    74.10 |         7.1030

batch | seed | harm of the 8 starts, descending                        | >1.0 | median |    max
    0 |    0 |  15.84  10.62   9.53   7.20   6.88   6.81   6.79   6.54 |    8 |   7.04 |  15.84
    0 |    1 |  20.90   9.12   8.98   8.74   8.64   8.59   5.57   3.89 |    8 |   8.69 |  20.90
    1 |    0 |  15.02   8.31   7.40   7.01   6.84   6.81   6.43   6.38 |    8 |   6.92 |  15.02
    1 |    1 |   9.88   9.45   9.25   8.56   8.36   7.98   6.47   4.35 |    8 |   8.46 |   9.88
    2 |    0 |  15.43   8.69   7.39   6.88   6.81   6.75   6.64   6.52 |    8 |   6.84 |  15.43
    2 |    1 |   9.13   8.97   8.71   8.42   8.34   6.14   5.69   2.67 |    8 |   8.38 |   9.13
    3 |    0 |  14.76  10.22   7.77   7.18   7.15   6.94   6.52   6.26 |    8 |   7.17 |  14.76
    3 |    1 |   9.35   9.06   8.89   8.75   7.62   6.60   6.55   6.15 |    8 |   8.18 |   9.35
    4 |    0 |  16.54  11.56  10.90   7.71   7.54   6.71   6.41   6.37 |    8 |   7.62 |  16.54
    4 |    1 |   9.96   9.61   9.29   8.33   8.15   6.84   6.55   4.46 |    8 |   8.24 |   9.96
```

Prediction (Jack):

Interpretation (Jack):

## 2026-12-10: zero-cost audits of the Sprint 1 CSVs, logs and saved sources (CPU)

- **Commit:** `37b0bf953` (deep audit script). Previous audit's notes committed first as `7e4e6cada`. No GPU; nothing under `param_decomp/` or `nano_param_decomp/` changed.
- **Command:** `CUDA_VISIBLE_DEVICES= python -m jack.audit_sprint1_deep`
- **Recon:**
  - 8 files `jack/outputs/h200_run/f3_{s-eab2ace8,T1_seed0,T1_seed1,T2a,T2b,T2c,T5,T5b}.csv`, none missing, columns `scope,f,batch,start,ci_kl,adv_kl,harm,harm_unseen_mean,carry_over,seconds`.
  - All paths for T1 seed 0 (`p-ecb4b4a3`), T1 seed 1 (`p-50605c9a`) and T5b (`p-90b00fa6`) exist.
  - T5b columns: `train/sac/log_alpha`, `train/sac/kl_bar_over_kappa`, `train/loss/PersistentPGDReconLoss` (logged every 100 steps).
- **Choices the prompt left open:** carry_over_med is the median over all 40 batch-wide rows; T5b L0 is the eval `l0/0.0_total`; the 24 x 7116 source matrix includes the 12 weight-delta entries; L1 distance is summed over coordinates.
- **Limit of the shuffled baseline:** permuting rows within a column cannot change the mean pairwise L1 distance (it is a sum of per-column pairwise distances), and changes the mean cosine only through the row norms. So rows (c) and (d) are equal by construction and say nothing about slot clustering.
- **Outputs:** `jack/outputs/sprint1_deep_audit.json`, `audit_sprint1_deep.log`.

```
Table 1: batch-wide F3 harm per arm
arm         | med_of_batch_medians | med_of_batch_2nd_max | med_of_batch_max | frac_starts_gt_10 | frac_starts_gt_15 | carry_over_med
s-eab2ace8  |                0.079 |                0.979 |            4.573 |             0.000 |             0.000 |          0.869
T1_seed0    |                7.037 |               10.225 |           15.431 |             0.225 |             0.100 |          0.991
T1_seed1    |                8.378 |                9.115 |            9.880 |             0.025 |             0.025 |          0.987
T2a         |                8.916 |               13.857 |           14.422 |             0.250 |             0.050 |          0.989
T5          |                7.322 |               11.362 |           14.719 |             0.225 |             0.050 |          0.981
T2b         |               26.546 |               34.459 |           39.621 |             1.000 |             0.950 |          0.998
T2c         |               10.698 |               28.471 |           34.708 |             0.550 |             0.300 |          0.992
T5b         |               22.424 |               26.389 |           34.512 |             1.000 |             1.000 |          0.998

Table 2: batch-wide F3 harm by start index
arm       | start | batch0 batch1 batch2 batch3 batch4 |   mean |    max
T1_seed0  |     0 |   9.53   8.31   8.69  10.22  10.90 |   9.53 |  10.90
T1_seed0  |     1 |   7.20   6.81   7.39   7.15   7.54 |   7.21 |   7.54
T1_seed0  |     2 |  15.84  15.02  15.43  14.76  16.54 |  15.52 |  16.54
T1_seed0  |     3 |   6.79   6.43   6.64   6.26   6.37 |   6.50 |   6.79
T1_seed0  |     4 |   6.88   6.84   6.81   6.94   6.71 |   6.84 |   6.94
T1_seed0  |     5 |   6.54   6.38   6.52   6.52   6.41 |   6.47 |   6.54
T1_seed0  |     6 |   6.81   7.40   6.75   7.77   7.71 |   7.29 |   7.77
T1_seed0  |     7 |  10.62   7.01   6.88   7.18  11.56 |   8.65 |  11.56
T1_seed1  |     0 |  20.90   4.35   2.67   6.55   4.46 |   7.78 |  20.90
T1_seed1  |     1 |   8.64   7.98   8.42   6.60   8.15 |   7.96 |   8.64
T1_seed1  |     2 |   3.89   6.47   6.14   6.15   6.84 |   5.90 |   6.84
T1_seed1  |     3 |   8.98   9.88   8.97   9.06   9.96 |   9.37 |   9.96
T1_seed1  |     4 |   5.57   8.36   5.69   8.89   9.61 |   7.63 |   9.61
T1_seed1  |     5 |   9.12   9.25   9.13   9.35   9.29 |   9.23 |   9.35
T1_seed1  |     6 |   8.59   8.56   8.34   8.75   8.33 |   8.51 |   8.75
T1_seed1  |     7 |   8.74   9.45   8.71   7.62   6.55 |   8.21 |   9.45
T2a       |     0 |   9.00   8.85   8.52   8.67   7.17 |   8.44 |   9.00
T2a       |     1 |  13.86  13.87  14.42  14.99  13.87 |  14.20 |  14.99
T2a       |     2 |   4.85   5.47   4.93   4.90   4.98 |   5.03 |   5.47
T2a       |     3 |  15.64  13.03  14.14  15.95   5.86 |  12.92 |  15.95
T2a       |     4 |   8.84   9.29  10.71   9.02   8.46 |   9.26 |  10.71
T2a       |     5 |   9.20   9.22   9.32   9.47   4.52 |   8.35 |   9.47
T2a       |     6 |   7.31   4.05   5.10   8.34   4.20 |   5.80 |   8.34
T2a       |     7 |   4.10   9.40   4.20   4.28   4.22 |   5.24 |   9.40
T5        |     0 |   4.79   4.84   4.67   8.80   7.14 |   6.05 |   8.80
T5        |     1 |   6.80   6.61   6.57   6.78   6.53 |   6.66 |   6.80
T5        |     2 |  14.63  14.72  14.10  14.35   5.14 |  12.59 |  14.72
T5        |     3 |  35.87  10.18  34.29  11.36  11.72 |  20.68 |  35.87
T5        |     4 |   1.61   9.46   8.89   8.83   9.00 |   7.56 |   9.46
T5        |     5 |   2.07   9.23   2.27   8.55   2.51 |   4.93 |   9.23
T5        |     6 |   7.84   7.77   7.62   9.82   9.59 |   8.53 |   9.82
T5        |     7 |   8.45   2.86   2.90   2.98   3.46 |   4.13 |   8.45

Table 3: T5b training trace beside T1 seed 0
  step | T5b_log_alpha | T5b_kl_over_kappa | T5b_ppgd_loss | T1s0_ppgd_loss | T5b_ci_kl | T5b_L0
  1000 |         2.607 |             0.070 |         1.757 |          4.334 |    0.7981 | 330.60
  5000 |         1.585 |             0.529 |         0.951 |          2.930 |    0.4970 | 653.97
 10000 |         1.222 |             0.716 |         0.723 |          1.709 |    0.3813 | 645.44
 20000 |         0.881 |             0.724 |         0.551 |          0.740 |    0.3387 | 457.94
 40000 |         0.370 |             0.703 |         0.408 |          0.538 |    0.4311 | 198.46
 60000 |         0.231 |             0.749 |         0.363 |          0.514 |    0.4382 |  93.06
 80000 |         0.135 |             0.756 |         0.337 |          0.513 |    0.4645 |  61.50
100000 |         0.040 |             0.859 |         0.361 |          0.585 |    0.4585 |  51.04

Table 4: T5b over steps 80,000 to 100,000
n_logged_rows        | 201.000
log_alpha_min        | 0.040
log_alpha_max        | 0.254
log_alpha_range      | 0.214
log_alpha_std        | 0.037
mean_kl_over_kappa   | 0.990

Table 5: saved per-document sources at step 100,000 (24 slots)
quantity           |   T1_seed0 |   T1_seed1
n_coordinates      |  7116.0000 |  7116.0000
delta_mean         |     0.6593 |     0.5882
delta_frac_at_1    |     0.0625 |     0.0347
frac_at_0          |     0.1889 |     0.1909
frac_at_1          |     0.3238 |     0.3223
frac_mid           |     0.4873 |     0.4867
mean               |     0.5895 |     0.5890
cosine             |     0.6295 |     0.6318
l1                 |  3363.8435 |  3336.4200
shuffled_cosine    |     0.6301 |     0.6328
shuffled_l1        |  3363.8435 |  3336.4200
```

Prediction (Jack):

Interpretation (Jack):

## 2026-12-10: Phase 2 GPU diagnostics, built and checked on CPU (not run on GPU)

- **Commit:** `1418a20be` (Phase 2 diagnostic scripts and checks). No GPU; no edits to `param_decomp/`, `nano_param_decomp/`, `score_scopes.py`, `pooling_test.py` or `run_multilevel_ppgd.py`.
- **Files:** `jack/score_h3_h8.py`, `jack/f5_pool_bench.py`, `jack/check_phase2_diag.py`.
- **Check:** `CUDA_VISIBLE_DEVICES= python -m jack.check_phase2_diag` (log `jack/outputs/check_phase2_diag.log`).

```
1 pgd_batch_wide vs run_scope batch_wide: KL                         0.000e+00
1 pgd_batch_wide vs run_scope batch_wide: sources                    0.000e+00
2 zero start: KL before step 0 vs CI-masked KL                       0.000e+00
2 zero_no_delta: max |weight-delta source| after 5 steps             0.000e+00
3 pool4_disjoint gradient vs summed per-document gradients           0.000e+00
3 (largest particle gradient entry, for scale)                       1.343e-01
4 pool4_sample1 particle 0: max change in r; Adam step count         3.177e-02; 3
4 particle 1: max change in r, adam_m, adam_v; step count            0.000e+00; 0
4 particle 2: max change in r, adam_m, adam_v; step count            0.000e+00; 0
4 particle 3: max change in r, adam_m, adam_v; step count            0.000e+00; 0
5 score_h3_h8: CSV rows, all finite                                  25, True
5 f5_pool_bench: arms, JSONL lines, all finite                       5, 30, True
5 f5_pool_bench: decomposition max abs change                        0.000e+00
```

- **Choices the prompt left open:**
  - pool4 sample1 rho is computed per particle (each sees about 1/4 of the steps), reported as a list of 4.
  - Final-step source diagnostics use the sources at which the last main-update gradient was taken (before that update); for sample1, each particle's own last one.
  - The F5 smoke run uses real `train[:64]` and unseen batches at 8 x 512, not random tokens; the other checks use random tokens.
- **Estimates on one H200** (45 s per 640-step search, about 4 min per F5 arm): (a) 190 searches, 2.4 h; (b) 2.4 h; (c) 30 searches, 23 min; (d) 5 arms, 20 min; total about 5.5 h.
- **Commands** (repo root on the GPU machine; needs `jack/outputs/scoring_batches.pt` and both T1 run directories with `final_config.yaml` and `model_100000.pth`):

```bash
python -m jack.score_h3_h8 --checkpoint ~/param_decomp_out/decompositions/p-ecb4b4a3/model_100000.pth --ci_rmsnorm True --k_uniform 32 --out_path jack/outputs/h3_h8_T1_seed0.csv
python -m jack.score_h3_h8 --checkpoint ~/param_decomp_out/decompositions/p-50605c9a/model_100000.pth --ci_rmsnorm True --k_uniform 32 --out_path jack/outputs/h3_h8_T1_seed1.csv
python -m jack.score_h3_h8 --checkpoint /home/nus_founder/goodfire/s-eab2ace8_local/model_400000.pth --ci_rmsnorm False --k_uniform 0 --k_sparse 4 --out_path jack/outputs/h3_h8_s-eab2ace8.csv
python -m jack.f5_pool_bench --checkpoint ~/param_decomp_out/decompositions/p-ecb4b4a3/model_100000.pth --ci_rmsnorm True
```

Prediction (Jack):

Interpretation (Jack):

## 2026-12-10: Phase 2 GPU diagnostics on one H100

- **Commit:** `11ac3e4b0` (code synced to the machine, scripts from `1418a20be`). H100 80 GB, set-up 5.5 min. No traceback; decomposition change 0 in the F5 bench.
- **Commands:** the three in the task prompt (F5 Pool-4 bench on T1 seed 0; zero and sparse starts on Goodfire's SimpleStories decomposition and on T1 seed 0), run in order by `run_job.sh`. Wall time about 12, 23 and 23 min.
- **Outputs:** `jack/outputs/phase2_diag/`.

**F5 bench, frozen T1 seed 0 at 100k, 2,000 steps** (harm = adversary KL minus CI-masked KL; sources at the last step):

| Training adversary | Mean harm, steps 230-2,000 | Harm on unseen batches | rho median / p90 | Sources at 0 / 1 / between | Mean weight-delta source | Pushed outward on a bound | Mean L1 between particles |
|---|---|---|---|---|---|---|---|
| per-document | 8.81 | 8.61 | 0.95 / 2.85 | .33 / .41 / .26 | 0.44 | .71 | |
| batch-wide, zero start | 26.46 | 26.64 | 1.55 / 3.56 | .35 / .52 / .13 | 0.50 | .85 | |
| batch-wide, zero start, no weight delta | 25.65 | 26.44 | 1.41 / 3.35 | .35 / .52 / .13 | 0.00 | .86 | |
| 4 particles on disjoint documents | 26.21 | 26.61 | 1.15 / 2.36 | .33 / .50 / .17 | 0.46 | .81 | 1606 |
| 4 particles, one per step in turn | 18.59 | 22.77 mean, 25.13 max | 1.10-1.34 / 2.28-2.80 per particle | .34 / .51 / .15 | 0.58 | .84 | 1423 |

**Batch-wide scoring, 640 steps, median over the 5 batches of the worst harm** (last column: the earlier F3 run, 8 uniform starts):

| Decomposition | 4 sparse starts | zero start | zero start, no weight delta | F3 uniform, worst of 8 |
|---|---|---|---|---|
| Goodfire's SimpleStories | 9.82 | 4.85 | 6.07 | 4.57 |
| T1 seed 0 | 21.44 | 19.39 | 18.75 | 15.43 |

Median over batches of the median sparse start: 5.97 (Goodfire), 18.90 (T1 seed 0). Carry-over of the worst start: Goodfire 0.83 / 0.81 / 0.78, T1 seed 0 1.01 / 1.04 / 1.04 (sparse / zero / zero without weight delta).

Prediction (Jack):

Interpretation (Jack):

## 2026-12-10: 40k branched runs from T1 seed 0 at step 60k, built and checked on CPU (not run on GPU)

- **Commit:** `1451042a5` (branched runner, configs, checks). No edits under `param_decomp/` or `nano_param_decomp/`.
- **Recon:** `optimize()` builds `ComponentModel(...)` from a module global (`run_param_decomp.py:151`), so the runner swaps in a subclass that loads `model_60000.pth` (strict) after construction. `model_60000.pth` and `ppgd_levels_60000.pt` exist. `AdamPGDOptimizer` keeps `_m`, `_v` (dicts by matrix), `_step_count`, `_lr`. Per-particle KL: the main pass's output logits are sliced into the 4 document blocks inside a wrapper of the reconstruction loss, with no extra model forward.
- **Arms:** `B_T1` (per-document, saved sources, no source warmup), `B_Pool4`, `B_T2d` (batch-wide from 0). Configs `jack/configs/ss2L_branch_*.yaml` and `ss2L_branch_smoke_*.yaml`.
- **Check:** `CUDA_VISIBLE_DEVICES= python -m jack.check_branched_ppgd`

```
0 B_T1: keys beyond the shared overrides                                     []
0 B_Pool4: keys beyond the shared overrides                                  ['pool4']
0 B_T2d: keys beyond the shared overrides                                    ['multilevel_ppgd']
1 resumed model weights vs model_60000.pth                                   0.000e+00
1 B_T1 sources and Adam state vs ppgd_levels_60000.pt                        0.000e+00; step count 180003
2 particle gradient vs summed per-document gradients                         0.000e+00
2 (largest particle gradient entry, for scale)                               1.130e-01
3 reset particle 1: max change in the other three                            0.000e+00
3 reset particle: step count; max |m|, |v|; fraction of ones; all 0 or 1     0; 0.000e+00; 0.051; True
3 other particles' Adam step counts                                          [9, 9, 9]
4 checkpoint round trip: particles and Adam; counters and RNG                0.000e+00; True
5 B_T1: logged steps; (warm-ups, main) per step; step-0 CI-masked KL         [0, 1, 2, 3, 4]; {(2, 1)}; 1.0219
5 B_T1: total loss by step                                                   [0.934, 1.552, 1.216, 0.939, 0.915]
5 B_Pool4: logged steps; (warm-ups, main) per step; step-0 CI-masked KL      [0, 1, 2, 3, 4]; {(2, 1)}; 1.0219
5 B_Pool4: total loss by step                                                [0.718, 1.817, 1.101, 0.853, 0.823]
5 B_Pool4: resets so far at each logged step                                 [0, 0, 1, 1, 2]
```

- **Differences from simply continuing T1 seed 0, shared by all arms:** the decomposition's and causal importance network's AdamW moments were never saved, so they restart at zero; the learning rate is a new cosine from 1.23e-4 to 3e-5 (at the midpoint 7.7e-5, against 5.6e-5 for T1 at step 80k); `dataset_seed: 60000` changes both the training stream and the eval batch.
- **Choices:** all particles' KL accumulators are cleared at each reset; a checkpoint saved at a multiple of 1,000 steps holds a just-redrawn particle; `B_T2d` was not smoke-run in the loop (its state is the existing batch-level one). `jack/cache_data.py` now ignores the new YAML blocks.
- **Estimate on H200:** about 1.1 h training and 23 min scoring per arm (from T1's 2 h 46 min for 100k steps), plus about 15 min set-up; one arm per GPU, about 1.75 h wall.

Prediction (Jack):

Interpretation (Jack):

## 2026-12-10 (GPU run): 40k branched runs, `B_T1` (per-document control) and `B_Pool4`

- **Commit on the machine:** `04937dcb8` (branched runner; smoke configs evaluating at step 200). Machine: 2x H200. `B_T2d` not run (needs a third GPU).
- **Commands:** `CUDA_VISIBLE_DEVICES=<0|1> bash jack/run_job.sh <arm> bash jack/branch_and_score.sh <arm>`; scoring flags `--ci_rmsnorm True --k_uniform 0 --k_sparse 4`.
- **Runs:** `p-83334331` (per-document control), `p-f9a7c1f6` (Pool-4). Smoke gate (200 steps) passed on both: total loss 0.642 to 0.703 and 0.634 to 0.658, CI-masked KL 0.520 to 0.556 and 0.520 to 0.424, no NaN or errors.
- **Time (UTC):** launched 11:40; training ended 12:54 and 13:01 (one log per arm); scoring done by 13:21.
- **Outputs:** `jack/outputs/phase2_branch/` (logs, scoring CSVs and summaries, `runs/<arm>/metrics.jsonl` and `final_config.yaml`), checksums verified. Model checkpoints are only on the machine.
- **Deviation:** the laptop-to-machine upload ran at about 13 KB/s on one connection, so inputs went up in 1 MB chunks, 16 at a time, with a sha256 check.

Final scoring (harm = adversarial KL minus CI-masked KL; "worst" = median over batches of the largest harm among the 4 sparse starts; carry-over = harm on unseen batches divided by harm on the searched batch, for the worst start):

| Arm | Final L0 | Final CI-masked KL | 4 sparse starts (median worst) | Zero start | Zero start, no delta | Carry-over (sparse / zero / no delta) |
|---|---|---|---|---|---|---|
| Per-document control | 51.9 | 0.503 | 26.47 | 23.71 | 22.80 | 0.96 / 0.92 / 0.93 |
| Pool-4 | 49.5 | 0.488 | 33.73 | 11.86 | 11.68 | 0.96 / 1.00 / 1.00 |

Median over batches of the median sparse start: 24.58 (control), 22.34 (Pool-4).

Training trajectory (persistent PGD KL / CI-masked KL / L0; Pool-4 also pairwise L1 between particles, smallest to largest particle KL):

| Step | Per-document control | Pool-4 |
|---|---|---|
| 1,000 | 0.510 / 0.519 / 86.1 | 0.423 / 0.547 / 81.3 / 3629 / 0.388-0.405 |
| 5,000 | 0.509 / 0.545 / 77.5 | 0.427 / 0.624 / 77.1 / 3758 / 0.417-0.457 |
| 10,000 | 0.522 / 0.515 / 70.4 | 0.448 / 0.636 / 69.5 / 3732 / 0.428-0.443 |
| 20,000 | 0.498 / 0.518 / 61.0 | 0.438 / 0.548 / 58.8 / 3703 / 0.430-0.446 |
| 40,000 | 0.531 / 0.503 / 51.9 | 0.475 / 0.488 / 49.5 / 3959 / 0.460-0.506 |

Prediction (Jack): (not written before the run)

Interpretation (Jack):
