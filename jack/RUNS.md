# Run guide: task 5b training runs on rented H100s

Every command is exact. Placeholders are in `<angle brackets>`. Read `.claude/skills/vast-gpu-runs/SKILL.md` first: it explains how to choose an offer (disk ≥ 50 GB; use ≥ 80 GB on a machine that tokenises two seeds), how to use SSH keys and zsh, and the risk of hung processes.

## The plan

| GPU | Job | Starts | Estimated GPU time |
|---|---|---|---|
| G0 | set-up, the checks in section 2, then F3 (five-scope evaluation) and F5 (pooling test) on `s-eab2ace8` (Goodfire's SimpleStories decomposition) | first | about 3.6 h |
| G1 | T1 (baseline run, per-document sources), seed 0: train, then score | after the section 2 checks pass | about 7.5 h |
| G2 | T1, seed 1: train, then score | same | about 7.5 h |
| G3 | T2a (combined-sources run, batch + document levels): train, then score | same | about 7.5 h |
| G4, G5 | T2b (batch + document + position levels) and T2c (document + position levels) | only if F3's staged scope finds clearly more harm than per-document (Jack decides) | about 7.8 h each |

- **Machines:** G1–G5 can be separate single-GPU machines or the GPUs of one multi-GPU machine. On a multi-GPU machine, prefix each launch command with `CUDA_VISIBLE_DEVICES=<i>`, give each job its own tmux session, and tokenise each seed once (section 1.3).
- **Concurrency:** nothing waits on anything else. Each training GPU scores its own run as soon as training ends.
- **Timing:** wall time is about 8.5 h without T2b and T2c, and about 11.4 h with them.

All on one H100 instead: about 25 h in sequence, or about 40 h with T2b and T2c. Costs are in section 5.

API keys: none of these runs needs one, because every config sets `wandb_project: null`. If you ever want W&B logging, type `export WANDB_API_KEY=...` in the remote shell. Never put a key in a file under git, and never copy `.env` (skill, Setup step 4).

## 1. Set-up (each machine)

### 1.1 On the laptop: the code at this step's last commit

```bash
cd ~/Projects/param-decomp && source .venv/bin/activate
git status --short jack                          # must print nothing: jack/ is exactly the commit
git diff --stat vpd-paper HEAD -- . ':!jack'     # must print nothing: only jack/ differs from vpd-paper
COMMIT=$(git rev-parse HEAD)
E="ssh -i $HOME/.ssh/vastai_ed25519 -p <PORT> -o BatchMode=yes -o LogLevel=ERROR"; R=root@<IP>
P=/home/nus_founder/Projects/param-decomp
```

### 1.2 Code, install, target model and decomposition

```bash
${=E} $R 'mkdir -p /home/nus_founder/Projects && cd /home/nus_founder/Projects && git clone -q --depth 1 --branch vpd-paper https://github.com/goodfire-ai/param-decomp.git && cd param-decomp && uv sync --no-cache'
rsync -az -e "$E" --exclude outputs --exclude __pycache__ jack/ $R:$P/jack/
${=E} $R "mkdir -p $P/jack/outputs && echo $COMMIT > $P/jack/outputs/code_commit.txt"
rsync -az -e "$E" jack/outputs/task3_pgd_constant_step.jsonl $R:$P/jack/outputs/
rsync -az -e "$E" --exclude t-9d2b8f02 ~/goodfire/ $R:/home/nus_founder/goodfire/
${=E} $R 'chown -R root:root /home/nus_founder'
```

- **`~/goodfire/`:** holds the 2-layer SimpleStories target `gf6rbga0` and Goodfire's SimpleStories decomposition `s-eab2ace8`. The configs point to these absolute paths.
- **`jack/outputs/scoring_batches.pt`:** once it exists on the laptop (section 2.2), copy it to every machine that scores:
  ```bash
  rsync -az -e "$E" jack/outputs/scoring_batches.pt $R:$P/jack/outputs/
  ```

### 1.3 Tokenise and cache the data once per machine

Each training sequence is 512 tokens of stories packed together and separated by end-of-story tokens (`param_decomp/data.py:46-147`). So a "document" here, the unit of a per-document source, is one 512-token row, which usually holds 2–3 stories. The tokenised split is cached in the Hugging Face cache (`HF_HOME`), once per shuffle seed. The cache is reused by every later run on the machine with that seed, including F5 (shuffle seed 0).

```bash
${=E} $R "cd $P && source .venv/bin/activate && python -m jack.cache_data jack/configs/ss2L_full_T1_seed0.yaml"   # G0, G1, G3, G4, G5
${=E} $R "cd $P && source .venv/bin/activate && python -m jack.cache_data jack/configs/ss2L_full_T1_seed1.yaml"   # G2
```

Expect 10–20 min for each seed. On a multi-GPU machine, run both commands once, before any launch.

## 2. Checks before paying for the runs (G0, in this order)

Run each one in tmux, and stop at the first failure.

### 2.1 Baseline: CI-masked KL on `s-eab2ace8` without RMS norm

```bash
${=E} $R "cd $P && source .venv/bin/activate && python -m jack.check_without_ci_rmsnorm /home/nus_founder/goodfire/s-eab2ace8_local/model_400000.pth --check_only 2>&1 | tail -6"
```

Pass: the `ce_kl/kl_ci_masked` row reads about 0.3906 (the value Goodfire logged), with a relative difference of a few percent at most.

### 2.2 Scorer check (about 15–20 min, which includes building `scoring_batches.pt`)

```bash
${=E} $R "cd $P && tmux new -d -s scorer 'source .venv/bin/activate && python -m jack.score_scopes --check > jack/outputs/scorer_check.log 2>&1'"
${=E} $R "tail -20 $P/jack/outputs/scorer_check.log"
rsync -az -e "$E" $R:$P/jack/outputs/scoring_batches.pt jack/outputs/      # bring it home at once
```

Pass:
- the 15 rows "KL ours" vs "KL 14 Nov" agree;
- the line for 14 Nov reads "6 of 15 above 0.6, median 0.502984", and the line for ours matches it.

### 2.3 The four smoke tests (about 2–3 min each)

```bash
${=E} $R "cd $P && tmux new -d -s smoke 'bash jack/smoke_tests.sh'"
${=E} $R "cd $P && for a in T1_seed0 T2a T2b T2c; do echo == \$a; grep -h 'peak GPU memory\|wall seconds' jack/outputs/smoke_\$a.log; cat jack/outputs/smoke_\${a}_verify.txt; done"
```

Pass, for each of the four:
- **Loss falls:** in the `step …` lines, `total loss` at step 200 is below step 0.
- **L0 is sane:** `L0 mean` is finite and between 0 and the number of subcomponents.
- **No NaN:** `NaN values in metrics.jsonl: 0`.
- **Sources in bounds:** every `saved levels' effective source range` is within [0, 1]. The script asserts this.
- **Checkpoints reload:** `ppgd_levels_40/80/120/160/200.pt` each print `reload max abs diff 0.0e+00, step counts equal True`.
- **No guard error:** `guard errors in log: 0, tracebacks: 0`, and every step shows `warm-up updates 2, main 1`.
- **Straightness:** at steps 100 and 200, the step line ends with `straightness (value, floor)` for each persistent level.

Also note each log's `peak GPU memory allocated` and `wall seconds`; they replace the scaled estimates.

## 3. Launch

### 3.1 Training runs, then scoring on the same GPU (G1, G2, G3)

For arm `<A>` in `T1_seed0` (G1), `T1_seed1` (G2) or `T2a` (G3):

```bash
${=E} $R "cd $P && tmux new -d -s <A> 'bash jack/train_and_score.sh <A>'"
```

`jack/train_and_score.sh` trains with `jack/configs/ss2L_full_<A>.yaml` (log: `jack/outputs/full_<A>.log`). If training exits cleanly, it then scores the final checkpoint `model_100000.pth` (output: `jack/outputs/f3_<A>.csv`, `.summary.json` and `.log`).

- **Scoring settings:** our runs use the RMS-norm causal importance function, hence `--ci_rmsnorm True`. `--staged_fractions 0.5` is the sprint's F3 budget; everything else stays at the defaults (5 batches, K = 8, 640 steps, step size 0.1, M = 4).
- **`scoring_batches.pt`:** it must already be on the machine when scoring starts (section 1.2), which is about 4.5 h after launch.

### 3.2 F3 and F5 on `s-eab2ace8` (G0, at the same time as 3.1)

```bash
${=E} $R "cd $P && tmux new -d -s f3 'source .venv/bin/activate && python -m jack.score_scopes --staged_fractions 0.5 --out_path jack/outputs/f3_s-eab2ace8.csv > jack/outputs/f3_s-eab2ace8.log 2>&1'"
${=E} $R "cd $P && tmux new -d -s f5 'source .venv/bin/activate && python -m jack.pooling_test --out_path jack/outputs/f5_s-eab2ace8.jsonl > jack/outputs/f5_s-eab2ace8.log 2>&1'"
```

- **Defaults:** `s-eab2ace8` is the default checkpoint, and it's scored without RMS norm, which is also the default.
- **What F5 runs:** five arms:
  - per-document;
  - batch-wide from 0;
  - batch-wide from F3's seed-0 start;
  - batch-wide from F3's seed-2 start;
  - combined.

### 3.3 T2b and T2c (G4, G5): only after F3

```bash
rsync -az -e "$E" $R:$P/jack/outputs/f3_s-eab2ace8.summary.json jack/outputs/
python -c "import json; s = json.load(open('jack/outputs/f3_s-eab2ace8.summary.json')); [print(k, s[k]['median_worst_harm'], s[k]['worst_harm_per_batch']) for k in ('per_document', 'staged_f0.5')]"
```

If Jack decides the staged scope finds clearly more harm than per-document, set up G4 and G5 (section 1), and launch with section 3.1's command, with `<A>` = `T2b` and `T2c`.

## 4. Watch, score, copy back

### 4.1 Watch a run

Check each run about 2 minutes after launch, then every hour or so.

```bash
${=E} $R "cd $P && source .venv/bin/activate && python -m jack.run_status jack/outputs/full_<A>.log; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader"
```

- **Log lines:** every 100 steps the log prints the `train/ppgd/...` lines. They include:
  - `n_warmup_updates: 2` and `n_main_updates: 1`;
  - the gradient SNR values with their `_k` and `_floor`;
  - every 100 steps, `straightness/mean` beside `straightness_floor`.
- **What `jack/run_status.py` prints:** the run from the log's `Run ID` line, its latest logged step, the losses, L0, the update counts, the gradient SNR values with their floors, the straightness values with their floors, and the number of guard errors and tracebacks in the log.
- **What a guard error looks like:** a `Traceback` that ends in a line such as:
  - `jack.run_multilevel_ppgd.RunGuardError: a step ended with 2 source updates; expected 2 warm-ups and 1 main update`
  - `jack.run_multilevel_ppgd.RunGuardError: source update 3 since update_lr is a main update by position, but get_grads was called with retain_graph=False`
  - `... persistent PGD states are ['PersistentPGDState'], not MultiLevelPPGDState`
  - `... ppgd_levels_<step>.pt was not written next to ...`

  The run stops. A crashed process can hang and hold GPU memory (skill), so kill its tmux session: `${=E} $R "tmux kill-session -t <A>"`.
- **Healthy run:** GPU utilisation near 100%. A long stretch at 0% after a `Traceback` means it hung.

### 4.2 Score a finished run by hand

Use this if section 3.1's chained scoring didn't run:

```bash
${=E} $R "cd $P && tmux new -d -s f3_<A> 'source .venv/bin/activate && python -m jack.score_scopes --checkpoint /home/nus_founder/param_decomp_out/decompositions/<RUN_ID>/model_100000.pth --ci_rmsnorm True --staged_fractions 0.5 --out_path jack/outputs/f3_<A>.csv > jack/outputs/f3_<A>.log 2>&1'"
```

### 4.3 Copy results back

Do this right away; the disk is lost when the instance is destroyed.

```bash
rsync -az -e "$E" $R:$P/jack/outputs/ jack/outputs/
rsync -az -e "$E" $R:/home/nus_founder/param_decomp_out/decompositions/ ~/param_decomp_out/decompositions/
```

Each run directory is about 0.5 GB: 5 model checkpoints, 5 `ppgd_levels` files and `metrics.jsonl`. When a machine has nothing queued, stop or destroy it.

## 5. Estimates (H100)

- **Rate:** the skill records no hourly rate. Costs use **$3.30/h**, the rate implied by "about $15" for a 4.5 h run; replace it with the offer's price.
- **Measured:** 0.414 s per step and 31.3 GiB peak allocated at 64 sequences per step, on an H100 PCIe (task 4); 2.61 s per regular evaluation; 28.7 s per slow evaluation; 45.2 s per 640-step batch-wide search on one 128 × 512 batch (14 Nov, H100 SXM).
- **Everything else is scaled:** linear in the batch size, from those numbers. The smoke tests measure the real peak memory and time per step.

### Training (100,000 steps, 24 sequences per step)

| Arm | Peak memory allocated (scaled) | Seconds per step (scaled) | Wall time | Cost |
|---|---|---|---|---|
| T1 (each seed), T2a | about 11.5 GiB (about 13.5 GiB reserved) | about 0.155 | 100,000 × 0.155 s + 100 evaluations × 2.61 s + 10 slow evaluations × 28.7 s + start-up ≈ 4.5 h | about $15 |
| T2b, T2c | about 12.8 GiB (about 15 GiB reserved) | about 0.165 (position level adds Adam, projection and reset on a 24 × 512 × 7,116 tensor, 3 times a step) | about 4.8 h | about $16 |

Memory arithmetic:
- **Measured base:** the measured 31.3 GiB at 64 sequences includes the paper config's per-position sources and Adam state, 64 × 512 × 7,116 × 4 B × 3 ≈ 2.7 GiB, plus their gradient, 0.9 GiB.
- **Scaling the rest:** the remaining ~27.7 GiB scales with batch size, to ~10.4 GiB at 24, plus ~0.4 GiB of parameters and optimiser state.
- **Per arm:**
  - T1 and T2a add only a zero-valued probe and its gradient on logged steps, 2 × 0.34 GiB. Their own sources are under 1 MB.
  - T2b and T2c add the position level: 0.34 GiB each for r, Adam m, Adam v and the gradient.
- **Sharing a GPU:** two or four runs fit on one 80 GB H100 by memory (4 × about 15 GiB reserved). But they share its compute, so each runs slower. At 24 sequences the GPU may be under-used, so running them together could recover some throughput; that hasn't been measured.

### Scoring and checks

| Job | Peak memory | Wall time | Cost |
|---|---|---|---|
| Scorer check, plus building `scoring_batches.pt` | not measured (batch-wide, 128 × 512; ran on 80 GB on 14 Nov) | 15 × 45.2 s ≈ 11 min, plus a few minutes for the batches ≈ 0.3 h | $1 |
| F3 per decomposition, sprint budget (5 scope runs × 5 batches × 8 starts × 640 steps) | not measured. Per-position sources at 128 × 512 are 1.9 GB per tensor (sources and gradient), plus the activations of one 128 × 512 forward and backward pass | 200 × 45.2 s = 2.5 h (scaled from the batch-wide rate; per-position may be slower) | $8.3 |
| F5, 5 arms × 2,001 steps | small (24 × 512) | about 0.05 s per step × 2,001 × 5 ≈ 8 min; up to about 20 min if small batches run less efficiently | $1 |
| Baseline check | — | about 2 min | — |
| 4 smoke tests | as training | about 2–3 min each ≈ 0.2 h | $0.7 |
| Set-up per machine | — | about 10 min (skill), plus 10–20 min to tokenise each seed | $1.5 |

### Totals

| Plan | Wall time | GPU-hours | Cost at $3.30/h |
|---|---|---|---|
| One GPU per run, without T2b and T2c (G0–G3) | about 8.5 h | G0 3.6 + 3 × 7.5 = 26 | about $86 |
| One GPU per run, with T2b and T2c (G0–G5) | about 11.4 h | 26 + 2 × 7.8 = 41.5 | about $137 |
| Everything on one H100, without T2b and T2c | set-up and 2 seeds tokenised 0.7 + checks 0.5 + F3 on `s-eab2ace8` 2.5 + F5 0.3 + training 3 × 4.5 + scoring 3 × 2.5 ≈ 25 h | 25 | about $82 |
| Everything on one H100, with T2b and T2c | 25 + 2 × 4.8 + 2 × 2.5 ≈ 40 h | 40 | about $131 |

A single 4× H100 machine held for the whole 8.5 h bills 34 GPU-hours (about $112), compared with 26 for separate machines rented only while used.
