"""CPU checks for jack/run_branched_ppgd.py. Each training-loop smoke run is its own process,
because the runner patches the training module."""

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import Tensor

import jack.run_branched_ppgd as br
import jack.score_scopes as ss
from jack.pgd_check import load_model
from jack.pooling_test import ppgd_config
from param_decomp.models.batch_and_loss_fns import make_run_batch, recon_loss_kl
from param_decomp.models.component_model import ComponentModel
from param_decomp.settings import PARAM_DECOMP_OUT_DIR
from param_decomp.utils.module_utils import expand_module_patterns

RUN = Path("~/param_decomp_out/decompositions/p-ecb4b4a3").expanduser()
OUT = Path("jack/outputs/check_branched")
SHARED_KEYS = {
    "steps",
    "save_freq",
    "faithfulness_warmup_steps",
    "components_optimizer",
    "ci_fn_optimizer",
    "loss_metric_configs",
    "task_config",
    "branch_resume",
}
POOL4 = dict(k_particles=4, sparse_p=0.05, reset_every=1000, lr=0.01, beta1=0.5, beta2=0.99)
B, T = 8, 16


def make_state(
    cls: type, model: ComponentModel, batch_size: int, levels: list[str]
) -> br.ml.MultiLevelPPGDState:
    torch.manual_seed(0)
    return cls(
        levels=levels,
        level_settings={level: dict(br.ml.DEFAULT_LEVEL_SETTINGS[level]) for level in levels},
        log_freq=1,
        module_to_c=model.module_to_c,
        batch_dims=(batch_size, T),
        device="cpu",
        use_delta_component=True,
        cfg=ppgd_config(),
        reconstruction_loss=recon_loss_kl,
    )


def train_step(
    model: ComponentModel, state: br.Pool4DisjointPPGDState, p: ss.Prepared, step: int
) -> None:
    state.update_lr(step, 1000)
    state.warmup(model, p.batch, p.target_out, p.ci, p.weight_deltas)
    loss = state.compute_recon_loss(model, p.batch, p.target_out, p.ci, p.weight_deltas)
    state.step(state.get_grads(loss, retain_graph=True))


def snapshot(state: br.Pool4DisjointPPGDState) -> list[dict[str, Tensor]]:
    return [
        {
            **{f"r/{k}": v.detach().clone() for k, v in p.items()},
            **{f"m/{k}": v.clone() for k, v in o._m.items()},
            **{f"v/{k}": v.clone() for k, v in o._v.items()},
        }
        for p, o in zip(state.particles, state.particle_optimizers, strict=True)
    ]


def smoke(arm: str, ppgd_checkpoint: str | None) -> list[dict[str, Any]]:
    config = yaml.safe_load(Path(f"jack/configs/ss2L_branch_smoke_{arm}.yaml").read_text())
    config.update(
        steps=4,
        save_freq=2,
        train_log_freq=1,
        eval_freq=4,
        slow_eval_freq=4,
        eval_batch_size=B,
        batch_size=B,
        autocast_bf16=False,
    )
    config["task_config"].update(
        max_seq_len=T, train_data_split="train[:512]", eval_data_split="test[:64]"
    )
    config["branch_resume"]["ppgd_checkpoint"] = ppgd_checkpoint
    if "pool4" in config:
        config["pool4"]["reset_every"] = 2
    path = OUT / f"cpu_{arm}.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    done = subprocess.run(
        [sys.executable, "-m", "jack.run_branched_ppgd", str(path)],
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    log = done.stdout + done.stderr
    (OUT / f"cpu_{arm}.log").write_text(log)
    assert done.returncode == 0, log[-3000:]
    assert "faithfulness warmup" not in log.lower() and "RunGuardError" not in log
    run_id = re.search(r"Run ID: (\S+)", log)
    assert run_id is not None
    metrics = PARAM_DECOMP_OUT_DIR / "decompositions" / run_id[1] / "metrics.jsonl"
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    assert all(math.isfinite(v) for r in rows for v in r.values() if isinstance(v, float))
    assert any(r["step"] == 0 and "ce_kl/kl_ci_masked" in r for r in rows)
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results: list[tuple[str, str]] = []

    base = yaml.safe_load(Path("jack/configs/ss2L_full_T1_seed0.yaml").read_text())
    for arm in ("B_T1", "B_Pool4", "B_T2d"):
        config = yaml.safe_load(Path(f"jack/configs/ss2L_branch_{arm}.yaml").read_text())
        differ = {k for k in base.keys() | config.keys() if base.get(k) != config.get(k)}
        extra = differ - SHARED_KEYS
        assert extra <= {"pool4", "multilevel_ppgd"}, f"{arm}: {extra}"
        results.append((f"0 {arm}: keys beyond the shared overrides", str(sorted(extra))))

    model, config = load_model(str(RUN / "model_60000.pth"), "cpu")
    model.requires_grad_(False)
    br.ResumedComponentModel.checkpoint = RUN / "model_60000.pth"
    resumed = br.ResumedComponentModel(
        target_model=model.target_model,
        run_batch=make_run_batch(config.output_extract),
        module_path_info=expand_module_patterns(model.target_model, config.all_module_info),
        ci_config=config.ci_config,
        sigmoid_type=config.sigmoid_type,
    )
    saved = torch.load(RUN / "model_60000.pth", map_location="cpu")
    diff = br.max_abs_diff(resumed.state_dict(), saved)
    results.append(("1 resumed model weights vs model_60000.pth", f"{diff:.3e}"))
    assert diff == 0

    levels = torch.load(RUN / "ppgd_levels_60000.pt", map_location="cpu")
    br.ResumedPPGDState.ppgd_checkpoint = RUN / "ppgd_levels_60000.pt"
    t1 = make_state(br.ResumedPPGDState, model, 24, ["doc"])
    again = t1.checkpoint()["doc"]
    diff = max(br.max_abs_diff(again[x], levels["doc"][x]) for x in ("r", "adam_m", "adam_v"))
    steps = (again["adam_step_count"], levels["doc"]["adam_step_count"])
    results.append(
        (
            "1 B_T1 sources and Adam state vs ppgd_levels_60000.pt",
            f"{diff:.3e}; step count {steps[0]}",
        )
    )
    assert diff == 0 and steps[0] == steps[1]

    br.Pool4DisjointPPGDState.settings = POOL4
    p = ss.prepare(model, config, torch.randint(0, 4019, (B, T)))
    state = make_state(br.Pool4DisjointPPGDState, model, B, ["doc"])
    assert isinstance(state, br.Pool4DisjointPPGDState)
    state.update_lr(100, 1000)
    loss = state.compute_recon_loss(model, p.batch, p.target_out, p.ci, p.weight_deltas)
    grads = state.get_grads(loss, retain_graph=False)
    per_doc = {
        k: torch.cat([q[k] for q in state.particles])
        .detach()
        .repeat_interleave(2, dim=0)
        .requires_grad_(True)
        for k in state.particles[0]
    }
    doc_grads = torch.autograd.grad(ss.adv_kl(model, p, per_doc), list(per_doc.values()))
    diff = max(
        (grads[f"{i}/{k}"][0] - g[2 * i : 2 * (i + 1)].sum(0)).abs().max().item()
        for k, g in zip(per_doc, doc_grads, strict=True)
        for i in range(4)
    )
    largest = max(g.abs().max().item() for g in grads.values())
    results.append(("2 particle gradient vs summed per-document gradients", f"{diff:.3e}"))
    results.append(("2 (largest particle gradient entry, for scale)", f"{largest:.3e}"))
    assert diff < 1e-6

    state = make_state(br.Pool4DisjointPPGDState, model, B, ["doc"])
    assert isinstance(state, br.Pool4DisjointPPGDState)
    for step in (100, 101, 102):
        train_step(model, state, p, step)
    before = snapshot(state)
    state.reset_worst_particle()
    after, worst = snapshot(state), state.last_reset_idx
    others = max(br.max_abs_diff(before[i], after[i]) for i in range(4) if i != worst)
    results.append((f"3 reset particle {worst}: max change in the other three", f"{others:.3e}"))
    optimizer = state.particle_optimizers[worst]
    moments = max(v.abs().max().item() for k, v in after[worst].items() if k[:2] in ("m/", "v/"))
    fresh = torch.cat([v.flatten() for k, v in after[worst].items() if k.startswith("r/")])
    results.append(
        (
            "3 reset particle: step count; max |m|, |v|; fraction of ones; all 0 or 1",
            f"{optimizer._step_count}; {moments:.3e}; {fresh.mean():.3f}; {bool(((fresh == 0) | (fresh == 1)).all())}",
        )
    )
    counts = [o._step_count for i, o in enumerate(state.particle_optimizers) if i != worst]
    results.append(("3 other particles' Adam step counts", str(counts)))
    assert others == 0 and moments == 0 and optimizer._step_count == 0 and counts == [9, 9, 9]
    assert ((fresh == 0) | (fresh == 1)).all()

    train_step(model, state, p, 103)
    torch.save(state.checkpoint(), OUT / "ppgd_levels_roundtrip.pt")
    other = make_state(br.Pool4DisjointPPGDState, model, B, ["doc"])
    assert isinstance(other, br.Pool4DisjointPPGDState)
    other.load_checkpoint(torch.load(OUT / "ppgd_levels_roundtrip.pt"))
    diff = max(br.max_abs_diff(a, b) for a, b in zip(snapshot(state), snapshot(other), strict=True))
    same = (
        [o._step_count for o in state.particle_optimizers]
        == [o._step_count for o in other.particle_optimizers]
        and (state.n_resets, state.last_reset_idx, state._kl_count)
        == (other.n_resets, other.last_reset_idx, other._kl_count)
        and torch.equal(state._kl_sum, other._kl_sum)
        and torch.equal(state.generator.get_state(), other.generator.get_state())
    )
    results.append(
        ("4 checkpoint round trip: particles and Adam; counters and RNG", f"{diff:.3e}; {same}")
    )
    assert diff == 0 and same

    sliced = {
        "doc": {
            **{
                x: {k: v[:B] for k, v in levels["doc"][x].items()}
                for x in ("r", "adam_m", "adam_v")
            },
            "adam_step_count": levels["doc"]["adam_step_count"],
        }
    }
    torch.save(sliced, OUT / "ppgd_levels_60000_8slots.pt")
    for arm, ckpt in (("B_T1", str(OUT / "ppgd_levels_60000_8slots.pt")), ("B_Pool4", None)):
        rows = smoke(arm, ckpt)
        train = [r for r in rows if "train/loss/total" in r]
        [first] = [r for r in rows if r["step"] == 0 and "ce_kl/kl_ci_masked" in r]
        counts = {(r["train/ppgd/n_warmup_updates"], r["train/ppgd/n_main_updates"]) for r in train}
        results.append(
            (
                f"5 {arm}: logged steps; (warm-ups, main) per step; step-0 CI-masked KL",
                f"{[r['step'] for r in train]}; {counts}; {first['ce_kl/kl_ci_masked']:.4f}",
            )
        )
        results.append(
            (f"5 {arm}: total loss by step", str([round(r["train/loss/total"], 3) for r in train]))
        )
        assert counts == {(2, 1)}
        if arm == "B_Pool4":
            resets = [r["train/pool4/n_resets"] for r in train]
            results.append(("5 B_Pool4: resets so far at each logged step", str(resets)))
            assert resets == [0, 0, 1, 1, 2]

    for check, result in results:
        print(f"{check:<76} {result}")


if __name__ == "__main__":
    main()
