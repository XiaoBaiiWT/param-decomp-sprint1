import csv
import json
import statistics
from pathlib import Path
from typing import Any

import fire
import torch
from torch import Tensor

CSV_DIR = Path("jack/outputs/h200_run")
DECOMPS = Path("~/param_decomp_out/decompositions").expanduser()
ARMS = ["s-eab2ace8", "T1_seed0", "T1_seed1", "T2a", "T5", "T2b", "T2c", "T5b"]
START_ARMS = ["T1_seed0", "T1_seed1", "T2a", "T5"]
TRACE_STEPS = [1_000, 5_000, 10_000, 20_000, 40_000, 60_000, 80_000, 100_000]


def batch_wide_rows(arm: str) -> list[dict[str, str]]:
    with open(CSV_DIR / f"f3_{arm}.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["scope"] == "batch_wide"]
    assert len(rows) == 40, f"{arm}: {len(rows)} batch_wide rows"
    return rows


def f3_distribution() -> dict[str, Any]:
    table, by_start = {}, {}
    for arm in ARMS:
        if not (CSV_DIR / f"f3_{arm}.csv").exists():
            print(f"missing f3_{arm}.csv, skipped")
            continue
        rows = batch_wide_rows(arm)
        batches = [
            sorted((float(r["harm"]) for r in rows if int(r["batch"]) == b), reverse=True)
            for b in range(5)
        ]
        harms = [h for batch in batches for h in batch]
        table[arm] = {
            "med_of_batch_medians": statistics.median(statistics.median(b) for b in batches),
            "med_of_batch_2nd_max": statistics.median(b[1] for b in batches),
            "med_of_batch_max": statistics.median(b[0] for b in batches),
            "frac_starts_gt_10": sum(h > 10 for h in harms) / len(harms),
            "frac_starts_gt_15": sum(h > 15 for h in harms) / len(harms),
            "carry_over_med": statistics.median(float(r["carry_over"]) for r in rows),
        }
        if arm in START_ARMS:
            by_key = {(int(r["start"]), int(r["batch"])): float(r["harm"]) for r in rows}
            by_start[arm] = {k: [by_key[k, b] for b in range(5)] for k in range(8)}

    print("Table 1: batch-wide F3 harm per arm")
    columns = list(next(iter(table.values())))
    print(f"{'arm':<11} | " + " | ".join(columns))
    for arm, row in table.items():
        print(f"{arm:<11} | " + " | ".join(f"{row[c]:{len(c)}.3f}" for c in columns))

    print("\nTable 2: batch-wide F3 harm by start index")
    print(f"{'arm':<9} | start | batch0 batch1 batch2 batch3 batch4 |   mean |    max")
    for arm, starts in by_start.items():
        for k, harms in starts.items():
            cells = " ".join(f"{h:6.2f}" for h in harms)
            print(
                f"{arm:<9} | {k:>5} | {cells} | {statistics.mean(harms):6.2f} | {max(harms):6.2f}"
            )
    return {"table": table, "by_start": by_start}


def log_rows(run_id: str) -> dict[int, dict[str, float]]:
    rows: dict[int, dict[str, float]] = {}
    for line in (DECOMPS / run_id / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        rows.setdefault(row["step"], {}).update(row)
    return rows


def sac_trace() -> dict[str, Any]:
    t5b, t1 = log_rows("p-90b00fa6"), log_rows("p-ecb4b4a3")
    print("\nTable 3: T5b training trace beside T1 seed 0")
    print(
        "  step | T5b_log_alpha | T5b_kl_over_kappa | T5b_ppgd_loss | T1s0_ppgd_loss | T5b_ci_kl | T5b_L0"
    )
    trace = {}
    for step in TRACE_STEPS:
        r = {
            "log_alpha": t5b[step]["train/sac/log_alpha"],
            "kl_over_kappa": t5b[step]["train/sac/kl_bar_over_kappa"],
            "t5b_ppgd_loss": t5b[step]["train/loss/PersistentPGDReconLoss"],
            "t1s0_ppgd_loss": t1[step]["train/loss/PersistentPGDReconLoss"],
            "t5b_ci_kl": t5b[step]["ce_kl/kl_ci_masked"],
            "t5b_l0": t5b[step]["l0/0.0_total"],
        }
        trace[step] = r
        print(
            f"{step:>6} | {r['log_alpha']:13.3f} | {r['kl_over_kappa']:17.3f} | {r['t5b_ppgd_loss']:13.3f} | "
            f"{r['t1s0_ppgd_loss']:14.3f} | {r['t5b_ci_kl']:9.4f} | {r['t5b_l0']:6.2f}"
        )

    late = [
        r for s, r in sorted(t5b.items()) if 80_000 <= s <= 100_000 and "train/sac/log_alpha" in r
    ]
    log_alpha = [r["train/sac/log_alpha"] for r in late]
    stats = {
        "n_logged_rows": len(late),
        "log_alpha_min": min(log_alpha),
        "log_alpha_max": max(log_alpha),
        "log_alpha_range": max(log_alpha) - min(log_alpha),
        "log_alpha_std": statistics.stdev(log_alpha),
        "mean_kl_over_kappa": statistics.mean(r["train/sac/kl_bar_over_kappa"] for r in late),
    }
    print("\nTable 4: T5b over steps 80,000 to 100,000")
    for name, value in stats.items():
        print(f"{name:<20} | {value:.3f}")
    return {"trace": trace, "late": stats}


def pairwise(x: Tensor) -> tuple[float, float]:
    i, j = torch.triu_indices(len(x), len(x), offset=1)
    unit = x / x.norm(dim=-1, keepdim=True)
    cosine = (unit @ unit.T)[i, j].mean().item()
    l1 = torch.stack([(x[a] - x[b]).abs().sum() for a, b in zip(i, j, strict=True)]).mean().item()
    return cosine, l1


def saved_sources() -> dict[str, Any]:
    results = {}
    for arm, run_id in (("T1_seed0", "p-ecb4b4a3"), ("T1_seed1", "p-50605c9a")):
        ckpt = torch.load(DECOMPS / run_id / "ppgd_levels_100000.pt", map_location="cpu")
        sources = [t.double() for t in ckpt["doc"]["r"].values()]
        assert len(sources) == 12 and all(t.shape[:2] == (24, 1) for t in sources)
        delta = torch.cat([t[..., -1] for t in sources], dim=1)
        x = torch.cat([t.squeeze(1) for t in sources], dim=-1)
        generator = torch.Generator().manual_seed(0)
        shuffled = x.gather(0, torch.rand(x.shape, generator=generator).argsort(dim=0))
        at_0 = (x <= 1e-6).double().mean().item()
        at_1 = (x >= 1 - 1e-6).double().mean().item()
        cosine, l1 = pairwise(x)
        shuffled_cosine, shuffled_l1 = pairwise(shuffled)
        results[arm] = {
            "n_coordinates": x.shape[1],
            "delta_mean": delta.mean().item(),
            "delta_frac_at_1": (delta >= 1 - 1e-6).double().mean().item(),
            "frac_at_0": at_0,
            "frac_at_1": at_1,
            "frac_mid": 1 - at_0 - at_1,
            "mean": x.mean().item(),
            "cosine": cosine,
            "l1": l1,
            "shuffled_cosine": shuffled_cosine,
            "shuffled_l1": shuffled_l1,
        }
    print("\nTable 5: saved per-document sources at step 100,000 (24 slots)")
    print(f"{'quantity':<18} | {'T1_seed0':>10} | {'T1_seed1':>10}")
    for name in results["T1_seed0"]:
        print(f"{name:<18} | {results['T1_seed0'][name]:10.4f} | {results['T1_seed1'][name]:10.4f}")
    return results


def main(out_path: str = "jack/outputs/sprint1_deep_audit.json") -> None:
    result = {"f3": f3_distribution(), "t5b": sac_trace(), "sources": saved_sources()}
    Path(out_path).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    fire.Fire(main)
