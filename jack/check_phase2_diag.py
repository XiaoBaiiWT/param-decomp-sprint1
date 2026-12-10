import csv
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

import jack.f5_pool_bench as f5
import jack.score_h3_h8 as h38
import jack.score_scopes as ss
from jack.pgd_check import load_model

OUT = Path("jack/outputs/check_phase2_diag")
STEPS, STEP_SIZE = 5, 0.1


def max_diff(a: dict[str, Tensor], b: dict[str, Tensor]) -> float:
    assert a.keys() == b.keys()
    return max((a[k].float() - b[k].float()).abs().max().item() for k in a)


def all_finite(value: Any) -> bool:
    match value:
        case dict():
            return all(all_finite(v) for v in value.values())
        case list():
            return all(all_finite(v) for v in value)
        case float():
            return math.isfinite(value)
        case _:
            return True


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ss.set_ci_rmsnorm(False)
    model, config = load_model(ss.DEFAULT_CHECKPOINT, "cpu")
    model.requires_grad_(False)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    torch.manual_seed(0)
    p = ss.prepare(model, config, torch.randint(0, 4019, (2, 16)))
    rows: list[tuple[str, str]] = []

    kl_ref, src_ref = ss.run_scope(model, p, "batch_wide", 0, STEPS, STEP_SIZE)
    start = h38.start_sources(model, p, "uniform", 0, 0.05)
    _, kl, src = h38.pgd_batch_wide(model, p, start, STEPS, STEP_SIZE)
    kl_diff, src_diff = abs(kl - kl_ref), max_diff(src, src_ref)
    rows.append(("1 pgd_batch_wide vs run_scope batch_wide: KL", f"{kl_diff:.3e}"))
    rows.append(("1 pgd_batch_wide vs run_scope batch_wide: sources", f"{src_diff:.3e}"))
    assert kl_diff == 0 and src_diff == 0

    zero = h38.start_sources(model, p, "zero", 0, 0.05)
    first, _, _ = h38.pgd_batch_wide(model, p, zero, 1, STEP_SIZE)
    rows.append(("2 zero start: KL before step 0 vs CI-masked KL", f"{abs(first - p.ci_kl):.3e}"))
    assert abs(first - p.ci_kl) <= 1e-5
    zero = h38.start_sources(model, p, "zero_no_delta", 0, 0.05)
    _, _, src = h38.pgd_batch_wide(model, p, zero, STEPS, STEP_SIZE, freeze_delta=True)
    delta = max(v[..., -1].abs().max().item() for v in src.values())
    rows.append(("2 zero_no_delta: max |weight-delta source| after 5 steps", f"{delta:.3e}"))
    assert delta == 0

    p8 = ss.prepare(model, config, torch.randint(0, 4019, (8, 16)))
    state = f5.make_state("pool4_disjoint", model, config, (8, 16), 0)
    state.update_lr(0, STEPS)
    loss = state.compute_recon_loss(model, p8.batch, p8.target_out, p8.ci, p8.weight_deltas)
    grads = state.get_grads(loss, retain_graph=False)
    per_doc = {
        k: v.detach().repeat_interleave(2, dim=0).requires_grad_(True)
        for k, v in state.r["doc"].items()
    }
    doc_grads = torch.autograd.grad(ss.adv_kl(model, p8, per_doc), list(per_doc.values()))
    diff = max(
        (grads[f"doc/{k}"] - g.unflatten(0, (4, 2)).sum(1)).abs().max().item()
        for k, g in zip(per_doc, doc_grads, strict=True)
    )
    largest = max(g.abs().max().item() for g in grads.values())
    rows.append(("3 pool4_disjoint gradient vs summed per-document gradients", f"{diff:.3e}"))
    rows.append(("3 (largest particle gradient entry, for scale)", f"{largest:.3e}"))
    assert diff < 1e-6

    state = f5.make_state("pool4_sample1", model, config, (8, 16), 0)
    assert isinstance(state, f5.Pool4Sample1)
    start_r = [{k: v.detach().clone() for k, v in q.items()} for q in state.particles]
    f5.train_step(model, state, p8, 0, STEPS)
    drawn = state.particle_optimizers[0]
    rows.append(
        (
            "4 pool4_sample1 particle 0: max change in r; Adam step count",
            f"{max_diff(state.particles[0], start_r[0]):.3e}; {drawn._step_count}",
        )
    )
    assert max_diff(state.particles[0], start_r[0]) > 0 and drawn._step_count == 3
    for i in (1, 2, 3):
        opt = state.particle_optimizers[i]
        change = max(
            max_diff(state.particles[i], start_r[i]),
            max(v.abs().max().item() for v in [*opt._m.values(), *opt._v.values()]),
        )
        rows.append(
            (
                f"4 particle {i}: max change in r, adam_m, adam_v; step count",
                f"{change:.3e}; {opt._step_count}",
            )
        )
        assert change == 0 and opt._step_count == 0

    toy = OUT / "toy_batches.pt"
    torch.save(
        {
            "eval": [torch.randint(0, 4019, (2, 16)) for _ in range(5)],
            "unseen": [torch.randint(0, 4019, (2, 16)) for _ in range(4)],
        },
        toy,
    )
    summary = h38.main(
        checkpoint=ss.DEFAULT_CHECKPOINT,
        ci_rmsnorm=False,
        k_uniform=2,
        k_sparse=1,
        n_steps=STEPS,
        bf16=False,
        batches_path=str(toy),
        out_path=str(OUT / "h3_h8.csv"),
        device="cpu",
    )
    with open(OUT / "h3_h8.csv") as fh:
        csv_rows = list(csv.DictReader(fh))
    finite = all(
        math.isfinite(float(v)) for r in csv_rows for k, v in r.items() if k != "start_type"
    )
    rows.append(("5 score_h3_h8: CSV rows, all finite", f"{len(csv_rows)}, {finite}"))
    assert len(csv_rows) == 25 and finite and all_finite(summary)

    bench = f5.main(
        checkpoint=ss.DEFAULT_CHECKPOINT,
        ci_rmsnorm=False,
        n_steps=STEPS,
        batch_size=8,
        bf16=False,
        train_split="train[:64]",
        out_path=str(OUT / "f5.jsonl"),
        log_every=1,
        rho_start=0,
        device="cpu",
    )
    saved = json.loads((OUT / "f5.summary.json").read_text())
    n_lines = len((OUT / "f5.jsonl").read_text().splitlines())
    rows.append(
        (
            "5 f5_pool_bench: arms, JSONL lines, all finite",
            f"{len(saved) - 1}, {n_lines}, {all_finite(bench)}",
        )
    )
    rows.append(
        (
            "5 f5_pool_bench: decomposition max abs change",
            f"{bench['decomposition_max_abs_change']:.3e}",
        )
    )
    assert len(saved) == len(f5.ARMS) + 1 and n_lines == len(f5.ARMS) * (STEPS + 1)
    assert all_finite(bench) and max_diff(model.state_dict(), before) == 0

    for check, result in rows:
        print(f"{check:<68} {result}")


if __name__ == "__main__":
    main()
