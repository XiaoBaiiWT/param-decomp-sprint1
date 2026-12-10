# Project status (Jack, Sprint 1)

The single place to check the state of Jack's project: where things stand, what it costs, and what is open. Details and raw numbers are in `jack/notebook.md`. Rules for agents are in `CLAUDE.local.md`. Last updated 2026-12-10.

## Names used here

| Plain name | ID | Notes |
|---|---|---|
| TMS target | `t-bd57da97` | self-trained TMS 5→2 model, seed 4 (the paper's target was not accessible) |
| SimpleStories target | `gf6rbga0` | Goodfire's 2-layer language model, local copy in `~/goodfire/gf6rbga0/` |
| SimpleStories decomposition | `s-eab2ace8` | Goodfire's released 400k-step decomposition of the SimpleStories target, local copy in `~/goodfire/s-eab2ace8/` |
| Pile target | `t-9d2b8f02` | Goodfire's 4-layer language model, the paper's main target, local copy in `~/goodfire/t-9d2b8f02/` |
| Paper code | tag `vpd-paper` (`74146b555`) | the code we run; branch `sprint1` adds only `jack/` |
| Goodfire's training code for the SimpleStories decomposition | `28f64360e` | a different branch from the paper code, from before the `spd/` → `param_decomp/` rename |

## Status

| Task | Status |
|---|---|
| 1 Setup | done |
| 2 Reproduce TMS 5→2 | done: every input with one active feature gets its own subcomponent (`target_solution_error` 0) |
| 3 PGD sweep on the SimpleStories decomposition | done 2026-11-13, with the causal importance function as in Goodfire's training code (no RMS normalization); results in "Open problem" and the notebook |
| 4 Cost of training runs | done for SimpleStories (measured) and Pile (from Goodfire's records) |
| 5a Per-document sources for persistent PGD | built and checked on CPU (commit `f8250125b`); 200-step GPU smoke test waiting for approval to rent a GPU. Details in the notebook entry of 2026-11-22 |
| 5b step 2 Multi-level sources (batch, document, position) | built and checked on CPU (commit `90a6ce2b7`); training-loop hooks untested until a run. Details in the notebook entry of 2026-12-05 |
| 5b step 3a Multi-level sources in the real training loop, run guards | done on CPU (commits `8809379ab`, `e295fe831`): T1, T2a, T2b ran 4 steps each with 2 warm-ups + 1 main update per step, levels files written and reloaded exactly, no guard errors. Details in the notebook entry of 2026-12-06 |
| 5b step 5 Scoring scripts: five-scope evaluation (F3), scorer check, pooling test (F5) | built and checked on CPU (commit `0bd37e13e`); GPU runs not started. Estimates on one H100: scorer check about 13 min, F3 about 3.5 h per decomposition, F5 about 15–20 min. Details in the notebook entry of 2026-12-07 |
| 5b step 6 Training-run preparation: straightness and SNR floors, guard c for incomplete steps, T2c, F5 start arms, full and smoke configs, run guide `jack/RUNS.md` | done on CPU (commit `cff7c5dbd`); no GPU used. Plan: one GPU per run plus one for checks, F3 and F5, about 8.5 h and $86 (about 11.4 h and $137 with T2b and T2c, at an assumed $3.30/h). Waiting on Jack: approval to rent, and the hourly rate. Details in the notebook entry of 2026-12-08 |
| 5c T2a, T2b, T2c, T5 and T5b runs, and audits of T1 seed 0 vs seed 1 | all runs trained and scored on 2026-12-10; CPU audits of weight cancellation and eval/F3 logs done (commit `e7ec450d5`), waiting on Jack's interpretation. Details in the notebook |
| Phase 2 diagnostics: batch-wide ruler with sparse and zero starts, F5 bench with Pool-4 arms | run on one H100 on 2026-12-10 (F5 Pool-4 bench, zero and sparse starts); results in the notebook, waiting on Jack's interpretation and next step |
| 40k branched runs from T1 seed 0 at step 60k | per-document control and Pool-4 run and scored on 2x H200; batch-wide arm not run. Tables in the notebook (2026-12-10 GPU run), outputs in `jack/outputs/phase2_branch/`. Waiting on Jack: interpretation, whether to keep the model checkpoints, destroy the machine |

## Cost of one 400,000-step run

| Model | Sequences per step | Hardware | Wall time | GPU-hours | Source |
|---|---|---|---|---|---|
| SimpleStories decomposition, repo config | 64 | 1× H100 PCIe | 46.6 h (estimated) | 47 | our 1,000-step timing, 2026-11-12: 0.414 s per step, 31 GiB peak memory |
| SimpleStories decomposition, as Goodfire released it | 24 | 1× H200 | 15.8 h | 16 | Goodfire's W&B record for `s-eab2ace8` |
| Pile decomposition, paper config | 64 | 8× H200 | 36 h | 288 | Goodfire's W&B records for two finished runs |

- **Prices seen on vast.ai (Nov 2026):** 1× H100 PCIe about $2.7–2.9/h, 1× H200 about $3.6–4.2/h, 8× H200 about $55–76/h.
  - SimpleStories, repo config on an H100: about **$135** per run.
  - SimpleStories, Goodfire's batch of 24 on an H200: about **$60** per run.
  - Pile on 8× H200: about **$2,000–2,700** per run.
- **The Pile config does not fit on one GPU.** On one 80 GB H100 it ran out of memory at step 0 (ours and Goodfire's attempt). With 64 sequences per step it has only ever completed on 8 GPUs, where each GPU handles 8 sequences.
- **The two SimpleStories configs differ.** The released decomposition used 24 sequences per step; the repo config uses 64. Jack decides which one the grant prices.

## Open problem: task 3 did not reproduce Goodfire's numbers (cause found)

- **What doesn't match.** On the run's own 5 final evaluation batches, the PGD reconstruction loss at 20 steps is 14.0 for us and 0.44 in Goodfire's log. The KL with masks set to the causal importances is also off: 7.47 against 0.39. The KL with every subcomponent switched off matches: 31.07 against 31.07. So the target model and the data are right; the decomposition part is not.
- **Ruled out.** All 83 saved weights load and match exactly.
- **Likely cause, untested.** The paper code's causal importance function (`GlobalSharedTransformerCiFn.forward`, `param_decomp/models/components.py:338-340`) RMS-normalizes each layer's input before using it. Goodfire's training code used raw inputs. Everything else in that function is identical.
- **Check done 2026-11-13** (H100 SXM, `jack/check_without_ci_rmsnorm.py`). With the old causal importance behaviour swapped in, in memory only, the masked KLs match Goodfire's log: 0.3910 against 0.3906, and 0.3873 against 0.3885. `kl_unmasked` (0.0026 against 0.0016) does not use the causal importance function and still differs.
- **Sweep done 2026-11-13** with the old causal importance behaviour. The 20-step result is 0.4490 against the logged 0.4429. The KL is nearly flat with more steps: 0.4490 (20), 0.4500 (40), 0.4505 (80), 0.4508 (160), 0.4509 (320), with a seed spread of about 0.012. Full table in `jack/notebook.md`. Interpretation is Jack's.
- **Rerun done 2026-11-14 at a constant step size of 0.1** (20 to 1,280 steps, same causal importance swap, H100 SXM, 46 min). The median over the 15 searches rises from 0.4469 (20 steps) to 0.5030 (320 steps and beyond). From 160 steps on, some searches reach KLs up to 7.67, so the geometric mean rises to 0.9292. Full per-search table in `jack/notebook.md`. Interpretation is Jack's.
- **The PGD code also differs** between the two code versions. It looks like restructuring but has not been compared line by line.

## Waiting on Jack

- whether the task 3 PGD sweep may run with the old causal importance behaviour once the check confirms it;
- which SimpleStories config (24 or 64 sequences per step) the grant prices, and whether Goodfire's Pile records are enough or he wants his own 8× H200 measurement;
- the `Interpretation (Jack):` lines in the notebook for tasks 3 and 4, including the 2026-11-14 constant-step-size rerun;
- approval to rent a GPU for the task 5a smoke test (about $1–3), and whether to also run the config with Goodfire's current adversary settings;
- whether to commit. Uncommitted: `jack/time_lm_decomposition.py`, `jack/check_without_ci_rmsnorm.py`, `jack/pgd_constant_step.py`, `jack/PROJECT.md`, `jack/configs/ss2L_per_document_goodfire_hparams_smoke.yaml`, the notebook entries since commit `ca3ea18d1` (the pgd_recon_kl commit).

## Where things are

| What | Where |
|---|---|
| Lab notebook (every run, with commands and numbers) | `jack/notebook.md` |
| Logs and timing results | `jack/outputs/` (not tracked by git) |
| Configs | `jack/configs/` |
| PGD sweep script, with `pgd_recon_kl` | `jack/pgd_check.py` |
| Training timing wrapper | `jack/time_lm_decomposition.py` |
| Per-document sources wrapper and its CPU check | `jack/run_per_document_ppgd.py`, `jack/check_per_document_ppgd.py` |
| Multi-level sources wrapper and its CPU checks | `jack/run_multilevel_ppgd.py`, `jack/check_multilevel_ppgd.py`; configs `jack/configs/ss2L_multilevel_T1/T2a/T2b.yaml` |
| How-tos for renting and using vast.ai GPUs, and for reading Goodfire's W&B | skills in `.claude/skills/` |
