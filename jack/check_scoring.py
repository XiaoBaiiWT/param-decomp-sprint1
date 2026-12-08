import csv
import math
from pathlib import Path

import torch
from torch import Tensor

import jack.pooling_test as pt
import jack.score_scopes as ss
import param_decomp.metrics.pgd_utils as pgd_utils
from jack.pgd_check import load_model, pgd_recon_kl

B, T = 2, 16
STEPS, STEP_SIZE = 5, 0.1
OUT = Path("jack/outputs/check_scoring")


def max_diff(a: dict[str, Tensor], b: dict[str, Tensor]) -> float:
    assert a.keys() == b.keys()
    return max((a[k].float() - b[k].float()).abs().max().item() for k in a)


def main() -> None:
    ss.set_ci_rmsnorm(False)
    model, config = load_model(ss.DEFAULT_CHECKPOINT, "cpu")
    model.requires_grad_(False)
    torch.manual_seed(0)
    batch = torch.randint(0, 4019, (B, T))
    p = ss.prepare(model, config, batch)
    rows: list[tuple[str, str]] = []

    # a. batch-wide scope vs pgd_recon_kl (repository PGD), same batch, start, steps and step size
    captured: dict[str, Tensor] = {}
    run_pgd_loop = pgd_utils._run_pgd_loop

    def capture(adv_sources, pgd_config, fwd_fn):  # pyright: ignore[reportMissingParameterType, reportUnknownParameterType]
        out = run_pgd_loop(adv_sources, pgd_config, fwd_fn)
        captured.update({k: v.detach().clone() for k, v in adv_sources.items()})
        return out

    pgd_utils._run_pgd_loop = capture
    kl_ref = pgd_recon_kl(model, config, batch, STEPS, STEP_SIZE, seed=0)
    pgd_utils._run_pgd_loop = run_pgd_loop
    kl_ours, src_ours = ss.run_scope(model, p, "batch_wide", 0, STEPS, STEP_SIZE)
    rows.append(
        (
            "a batch-wide vs pgd_recon_kl: KL",
            f"{abs(kl_ours - kl_ref):.3e} ({kl_ours:.6f} vs {kl_ref:.6f})",
        )
    )
    rows.append(
        ("a batch-wide vs pgd_recon_kl: final sources", f"{max_diff(src_ours, captured):.3e}")
    )

    # b. combined with r_doc held at 0 = batch-wide; staged f=1 = per-document; stage hand-over
    r_doc = {k: torch.zeros(B, 1, v.shape[-1]).requires_grad_(True) for k, v in src_ours.items()}
    levels = [ss.random_sources(model, p, (1, 1), 0), r_doc]
    _, kl_comb = ss.pgd(model, p, levels, STEPS, [STEP_SIZE, 0.0])
    rows.append(("b combined (r_doc held at 0) vs batch-wide: KL", f"{abs(kl_comb - kl_ours):.3e}"))
    rows.append(
        (
            "b combined (r_doc held at 0) vs batch-wide: sources",
            f"{max_diff(ss.effective(levels), {k: v.expand(B, 1, -1) for k, v in src_ours.items()}):.3e}",
        )
    )
    kl_doc, src_doc = ss.run_scope(model, p, "per_document", 0, STEPS, STEP_SIZE)
    kl_staged, src_staged = ss.run_scope(model, p, "staged", 0, STEPS, STEP_SIZE, f=1.0)
    rows.append(("b staged f=1 vs per-document: KL", f"{abs(kl_staged - kl_doc):.3e}"))
    rows.append(
        (
            "b staged f=1 vs per-document: sources",
            f"{max_diff(src_staged, {k: v.expand(B, T, -1) for k, v in src_doc.items()}):.3e}",
        )
    )
    doc = [ss.random_sources(model, p, (B, 1), 0)]
    _, kl_after_doc = ss.pgd(model, p, doc, 3, [STEP_SIZE])
    pos = [{k: v.detach().expand(B, T, -1).clone().requires_grad_(True) for k, v in doc[0].items()}]
    first_pos, _ = ss.pgd(model, p, pos, 2, [STEP_SIZE])
    assert first_pos is not None
    rows.append(
        (
            "b per-position stage's first loss vs per-document result",
            f"{abs(first_pos - kl_after_doc):.3e}",
        )
    )

    # c. carry-over onto the original batch gives back the original harm
    rows.append(
        (
            "c carry-over onto the original batch vs original harm (per-document)",
            f"{abs(ss.carry_over_harm(model, p, src_doc) - (kl_doc - p.ci_kl)):.3e}",
        )
    )

    # d. pooling test, 5 steps per scope
    unseen = [ss.prepare(model, config, torch.randint(0, 4019, (B, T)))]
    before = {k: v.clone() for k, v in model.state_dict().items()}
    for name, (levels_, batch_start_seed) in pt.ARMS.items():
        state = pt.make_state(model, config, levels_, (B, T), 1, 0, batch_start_seed)
        if batch_start_seed is not None:
            f3_start = ss.random_sources(model, p, (1, 1), batch_start_seed)
            rows.append(
                (
                    f"d pooling {name}: start vs F3 batch-wide start, seed {batch_start_seed}",
                    f"{max_diff({k: v.detach() for k, v in state.r['batch'].items()}, {k: v.detach() for k, v in f3_start.items()}):.3e}",
                )
            )
        toy = iter(lambda: torch.randint(0, 4019, (B, T)), None)
        summary = pt.run_scope(
            model, config, name, state, toy, unseen, STEPS, (B, T), False, 1, 1, 2, None
        )
        rows.append(
            (
                f"d pooling {name}: effective source range",
                f"[{summary['effective_min']:.3e}, {summary['effective_max']:.3e}]",
            )
        )
        assert summary["effective_min"] >= 0 and summary["effective_max"] <= 1
        assert state.optimizers[levels_[0]]._step_count == 3 * (STEPS + 1)
    rows.append(("d pooling: decomposition change", f"{max_diff(model.state_dict(), before):.3e}"))

    # e. every scope of score_scopes.main, 5 steps, K=2, M=1
    OUT.mkdir(parents=True, exist_ok=True)
    toy_batches = OUT / "toy_batches.pt"
    torch.save(
        {
            "eval": [batch, torch.randint(0, 4019, (B, T))],
            "unseen": [torch.randint(0, 4019, (B, T))],
        },
        toy_batches,
    )
    summary = ss.main(
        k_starts=2,
        n_steps=STEPS,
        m_unseen=1,
        bf16=False,
        batches_path=str(toy_batches),
        out_path=str(OUT / "scores.csv"),
        device="cpu",
    )
    with open(OUT / "scores.csv") as fh:
        csv_rows = list(csv.DictReader(fh))
    numbers = [
        float(r[c])
        for r in csv_rows
        for c in ("ci_kl", "adv_kl", "harm", "harm_unseen_mean", "carry_over")
    ]
    runs = sorted({(r["scope"], r["f"]) for r in csv_rows})
    rows.append(("e score_scopes: (scope, f) runs", str(runs)))
    rows.append(
        (
            "e score_scopes: rows, all finite",
            f"{len(csv_rows)}, {all(math.isfinite(x) for x in numbers)}",
        )
    )
    assert all(math.isfinite(x) for x in numbers) and len(summary) == len(runs) + 1

    for check, result in rows:
        print(f"{check:<70} {result}")


if __name__ == "__main__":
    main()
