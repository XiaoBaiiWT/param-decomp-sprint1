# Companion package: strengthening the training adversary of VPD

**LessWrong post:** [link placeholder]

## Model specs & run IDs

This directory holds the code, configs, result tables, and figure scripts for experiments on the training adversary (persistent PGD, "projected gradient descent" on the sources of the adversarial reconstruction loss) of VPD, Goodfire's parameter decomposition.

* **Base model:** `gf6rbga0` (Goodfire's pretrained 2-layer SimpleStories language model); decomposition has $N = 7{,}116$ source coordinates ($7{,}104$ rank-1 subcomponents + $12$ weight-delta sources across 12 matrices).
* **Reference decomposition:** `s-eab2ace8` (Goodfire's released 400k-step SimpleStories decomposition).
* **Upstream separation:** All new code lives in `jack/`; nothing under `param_decomp/` or `nano_param_decomp/` is edited. This README sits in `jack/` because the repository root `README.md` belongs to the upstream code (tag `vpd-paper`).

## Map *(relative to the repository root)*

| Path | What it is |
| :--- | :--- |
| `jack/TABLES.md` | Every table (code decoder, evaluation protocols, A1–A4, F5), each row with its source file |
| `jack/GLOSSARY.md` | Definitions and random baselines: $L_0$, CI-KL, excess harm, carry-over, gradient SNR, pairwise L1, Jaccard, cosine |
| `jack/MATH_NOTES.md` | Parameterization, gradient SNR, `T5` and `T5b` updates, weight-Gram audit, baseline derivations |
| `T5_T5B_NOTES` | `T5`/`T5b` working notes — *coming soon* |
| `jack/configs/` | YAML configs: `ss2L_full_*.yaml` (100k steps, batch 24), `ss2L_branch_*.yaml` (40k-step branches, batch 24), `ss2L_multilevel_*.yaml` and `ss2L_smoke_*.yaml` (short CPU/GPU checks) |
| `jack/run_{multilevel,branched,sac,per_document}_ppgd.py` | Training wrappers (levels of sources; Pool-4 and burst; SAC adversary) |
| `jack/score_scopes.py` (`F3`), `pooling_test.py` & `f5_pool_bench.py` (`F5`), `score_h3_h8.py` (`H3`), `audit_cancellation.py` (`H1`), `g1_landscape_slice.py` (`G1`), `temperature_sweep.py` (`F4`), `sac_kappa_sweep.py` (`F6`) | Frozen diagnostics and scoring scripts |
| `jack/plots/` | Figure scripts (`make_fig3_*`, `make_fig4_*`, `make_fig5*`) and their PNG/SVG outputs |
| `jack/outputs/` | Raw run outputs (logs, CSV, JSON, `metrics.jsonl`); excluded from git. Committed copies of the small files are in `jack/results/` (burst-arm and `G1` files are in `jack/outputs/` only) |

## Reproducing

Run from the repository root after `source .venv/bin/activate`. GPU commands were run on 1–4 H100/H200 GPUs. Goodfire's model and decomposition download to `~/goodfire/`. Scoring batches are cached on first use in `jack/outputs/scoring_batches.pt`; copy that file between machines so every decomposition is scored on the same batches. Run each job as a module (`python -m jack.<name>`).

```bash
# 100k-step training runs and F3. Arms: T1_seed0 T1_seed1 T2a T2b T2c T5 T5b
bash jack/train_and_score.sh T1_seed0
bash jack/train_and_score.sh T5b jack.run_sac_ppgd

# F3 on Goodfire's decomposition (no RMS norm in CI), and on one of our runs (with RMS norm)
python -m jack.score_scopes --staged_fractions 0.5 --out_path jack/outputs/f3_s-eab2ace8.csv
python -m jack.score_scopes --checkpoint ~/param_decomp_out/decompositions/<run_id>/model_100000.pth --ci_rmsnorm True --staged_fractions 0.5 --out_path jack/outputs/f3_T1_seed0.csv

# F5: 2,000-step training adversary on Goodfire's decomposition, then Pool-4 bench on frozen T1 seed 0
python -m jack.pooling_test --out_path jack/outputs/f5_s-eab2ace8.jsonl
python -m jack.f5_pool_bench --checkpoint ~/param_decomp_out/decompositions/<T1_seed0_run_id>/model_100000.pth --ci_rmsnorm True

# H1: weight-Gram cancellation audit (CPU)
CUDA_VISIBLE_DEVICES= python -m jack.audit_cancellation

# H3: 4 sparse starts, zero start, and zero start without the weight-delta source (5 batches)
python -m jack.score_h3_h8 --checkpoint <model_*.pth> --ci_rmsnorm True --k_uniform 0 --k_sparse 4 --out_path jack/outputs/h3_h8_<name>.csv

# 40k-step branches from T1 seed 0 at step 60,000
# Cache the data first: python -m jack.cache_data jack/configs/ss2L_branch_B_T1.yaml
CUDA_VISIBLE_DEVICES=0 bash jack/run_job.sh B_T1 bash jack/branch_and_score.sh B_T1
CUDA_VISIBLE_DEVICES=1 bash jack/run_job.sh B_Pool4 bash jack/branch_and_score.sh B_Pool4
bash jack/run_job.sh B_Pool4_Burst bash jack/branch_and_score.sh B_Pool4_Burst

# G1: harm along lines in source space between the control and Pool-4 branches
D=~/param_decomp_out/decompositions
python -m jack.g1_landscape_slice \
  --ckpt_t1=$D/<B_T1_id>/model_40000.pth --levels_t1=$D/<B_T1_id>/ppgd_levels_40000.pt \
  --ckpt_pool4=$D/<B_Pool4_id>/model_40000.pth --levels_pool4=$D/<B_Pool4_id>/ppgd_levels_40000.pt
```

`ss2L_branch_*.yaml` read the branch point from `~/param_decomp_out/decompositions/p-ecb4b4a3/model_60000.pth` and `ppgd_levels_60000.pt` (the original `T1` seed 0 run; checkpoints are not in the repository). Change `branch_resume` if your run has another ID.

For CPU-only checks: `CUDA_VISIBLE_DEVICES= python -m jack.check_<name>`.

## Known limitations and calibration

* **RMS norm setting:** Runs trained here use `ci_rmsnorm=True` and are scored with `--ci_rmsnorm True`; Goodfire's released decomposition is scored with the script default, `False`. Their `F3` numbers use different causal importance functions and are not on the same ruler.
* **Single seed:** The 100k variants are single-seed except `T1` (two seeds), and the 40k branches (`B_T1`, `B_Pool4`, `B_Pool4_Burst`) are single-seed branches from one `T1` checkpoint. Intervals in `jack/stats_audit/` describe variation over starts, batches, and bursts for one checkpoint, not over training seeds.
* **Raw KL vs. excess harm:** "Excess harm" subtracts the CI-masked KL; the live adversary KL in the training logs and the burst before/after values do not (see [`TABLES.md`, A2](TABLES.md#a2-sprint-1-scoreboard-final-evaluation-at-step-100000)).
* **Local paths:** Configs contain `/home/nus_founder/...`; edit these for your machine.
