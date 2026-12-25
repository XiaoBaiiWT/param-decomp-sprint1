# Project Status (Jack, Sprint 1)

Single reference for project state, compute costs, and open items. Full logs and raw numbers live in `jack/notebook.md`; agent rules live in `CLAUDE.local.md`. *Last updated: 2026-12-10.*

---

## Names & IDs

| Plain name | ID / Ref | Notes |
| :--- | :--- | :--- |
| **TMS target** | `t-bd57da97` | Self-trained TMS 5→2, seed 4 (paper target inaccessible) |
| **SimpleStories target** | `gf6rbga0` | Goodfire 2-layer LM (`~/goodfire/gf6rbga0/`) |
| **SimpleStories decomposition** | `s-eab2ace8` | Goodfire released 400k-step run (`~/goodfire/s-eab2ace8/`) |
| **Pile target** | `t-9d2b8f02` | Goodfire 4-layer LM, paper's main target (`~/goodfire/t-9d2b8f02/`) |
| **Paper code** | `vpd-paper` (`74146b555`) | Base code we run; branch `sprint1` adds only `jack/` |
| **Goodfire SimpleStories code** | `28f64360e` | Earlier branch prior to the `spd/` → `param_decomp/` rename |

---

## Task Status

| Task | Status | Notes / Commit |
| :--- | :---: | :--- |
| **1. Setup** | ✅ Done | — |
| **2. Reproduce TMS 5→2** | ✅ Done | Each single-feature input gets its own subcomponent (`target_solution_error` = `0`) |
| **3. PGD sweep (`s-eab2ace8`)** | ✅ Done | 2026-11-13, using Goodfire's CI behavior (no RMSNorm); see *Open problem* |
| **4. Training run cost** | ✅ Done | SimpleStories measured; Pile from Goodfire's W&B records |
| **5a. Per-doc persistent PGD** | 🟡 CPU done | `f8250125b`; 200-step GPU smoke test awaiting approval (`2026-11-22`) |
| **5b.2. Multi-level sources** | 🟡 CPU done | `90a6ce2b7` (`batch`, `doc`, `pos`); loop hooks untested until GPU run (`2026-12-05`) |
| **5b.3a. Loop hooks & guards** | ✅ CPU done | `8809379ab`, `e295fe831`: 4-step runs (`T1`, `T2a`, `T2b`), exact reload, no guard errors (`2026-12-06`) |
| **5b.5. Scoring scripts (F3, F5)** | 🟡 CPU done | `0bd37e13e`; H100 est.: check ~13m, F3 ~3.5h/decomp, F5 ~15–20m (`2026-12-07`) |
| **5b.6. Run prep & `RUNS.md`** | 🟡 CPU done | `cff7c5dbd`; plan ~$86 / 8.5h (~$137 / 11.4h w/ `T2b`+`T2c` at `$3.30/h`) (`2026-12-08`) |
| **5c. Sprint 1 runs & audits** | ✅ Done | `T2a`, `T2b`, `T2c`, `T5`, `T5b` trained/scored; CPU audits `e7ec450d5` (`2026-12-10`) |
| **Phase 2 diagnostics** | ✅ Done | 1× H100: batch-wide sparse/zero ruler & F5 Pool-4 bench (`2026-12-10`) |
| **40k branched runs (60k → 100k)** | 🟡 Partial | 2× H200: `B_T1` & `B_Pool4` done (`jack/outputs/phase2_branch/`); pure-batch arm not run |

---

## Cost of One 400,000-Step Run

| Model / Config | Batch size | Hardware | Wall time | GPU-hrs | Est. cost | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SimpleStories** (repo config) | 64 | 1× H100 PCIe | ~46.6 h | 47 | ~$135 | Measured 1k steps (`2026-11-12`): `0.414 s/step`, `31 GiB` peak |
| **SimpleStories** (Goodfire release) | 24 | 1× H200 | 15.8 h | 16 | ~$60 | Goodfire W&B for `s-eab2ace8` |
| **Pile** (paper config) | 64 | 8× H200 | 36 h | 288 | ~$2,000–2,700 | Goodfire W&B (2 finished runs) |

* **Vast.ai rates (Nov 2026):** 1× H100 PCIe `~$2.7–2.9/h`, 1× H200 `~$3.6–4.2/h`, 8× H200 `~$55–76/h`.
* **Pile OOMs on 1 GPU:** Out of memory at step 0 on a single 80 GB H100 (ours & Goodfire's attempt); requires 8 GPUs (8 seqs/GPU).
* **SimpleStories batch mismatch:** Released run used `24` seqs/step; repo config uses `64`. Jack decides which the grant prices.

---

## Open Problem: Task 3 Reproduction Mismatch *(cause found)*

* **Mismatch:** On the 5 final eval batches, 20-step PGD loss is `14.0` vs. `0.44` (Goodfire log), and CI-masked KL is `7.47` vs. `0.39`. All-off KL matches exactly (`31.07` vs. `31.07`), isolating the bug to the decomposition. All 83 saved weights load identically.
* **Root cause (confirmed `2026-11-13`):** The paper code's `GlobalSharedTransformerCiFn.forward` (`param_decomp/models/components.py:338-340`) RMS-normalizes layer inputs before computing CI, whereas Goodfire's training code used raw inputs. Swapping in raw inputs in memory (`jack/check_without_ci_rmsnorm.py`, H100 SXM) reproduces the logged CI-masked KLs: `0.3910` vs. `0.3906` and `0.3873` vs. `0.3885`. (`kl_unmasked`: `0.0026` vs. `0.0016` does not use CI and still differs.)
* **Sweep (`2026-11-13`, no CI RMSNorm):** 20-step loss is `0.4490` vs. `0.4429` logged. Nearly flat with more steps: `0.4490` (`20`), `0.4500` (`40`), `0.4505` (`80`), `0.4508` (`160`), `0.4509` (`320`); seed spread `~0.012`.
* **Constant step-size rerun (`2026-11-14`, step `0.1`, 20–1,280 steps, H100 SXM, 46 min):** Median over 15 searches rises from `0.4469` (`20`) to `0.5030` (`320+`). From `160` steps on, outlier searches reach `7.67` KL (geometric mean `0.9292`).
* **Remaining note:** The PGD code also differs structurally between versions and has not been diffed line by line.

---

## Waiting on Jack

- [ ] **Grant pricing:** Choose SimpleStories batch size (`24` vs. `64`) and decide whether Goodfire's Pile W&B numbers suffice or need an own 8× H200 measurement.
- [ ] **Interpretations:** Fill in `Interpretation (Jack):` lines in `jack/notebook.md` for tasks 3, 4, `2026-11-14` rerun, 5c audits, Phase 2 diagnostics, and 40k branches.
- [ ] **GPU / machine actions:** Approval for Task 5a smoke test (`~$1–3`) and whether to keep 40k branch checkpoints / destroy the rented 2× H200.
- [ ] **Commit status:** Decide on uncommitted files (`jack/time_lm_decomposition.py`, `jack/check_without_ci_rmsnorm.py`, `jack/pgd_constant_step.py`, `jack/PROJECT.md`, `jack/configs/ss2L_per_document_goodfire_hparams_smoke.yaml`, and notebook entries since `ca3ea18d1`).

---

## File Map

| What | Path |
| :--- | :--- |
| Lab notebook (all runs, commands, raw numbers) | `jack/notebook.md` |
| Logs and timing outputs *(untracked)* | `jack/outputs/` |
| Configs | `jack/configs/` |
| PGD sweep (`pgd_recon_kl`) | `jack/pgd_check.py` |
| Training timing wrapper | `jack/time_lm_decomposition.py` |
| Per-doc persistent PGD & CPU check | `jack/run_per_document_ppgd.py`, `jack/check_per_document_ppgd.py` |
| Multi-level PGD & CPU checks | `jack/run_multilevel_ppgd.py`, `jack/check_multilevel_ppgd.py` |
| Multi-level configs | `jack/configs/ss2L_multilevel_T1/T2a/T2b.yaml` |
| Vast.ai & W&B agent skills | `.claude/skills/` |
