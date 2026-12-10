import csv
import json
import statistics
from pathlib import Path

import fire

RUNS = {"T1_seed0": "p-ecb4b4a3", "T1_seed1": "p-50605c9a", "T2c": "p-a9b3d458"}
STEPS = [10_000, 20_000, 40_000, 60_000, 80_000, 100_000]
METRICS = {
    "ci_masked_kl": "ce_kl/kl_ci_masked",
    "total_l0": "l0/0.0_total",
    "pgd20_kl": "loss/PGDReconLoss",
}


def eval_rows(run_id: str) -> dict[int, dict[str, float]]:
    path = Path(f"~/param_decomp_out/decompositions/{run_id}/metrics.jsonl").expanduser()
    rows: dict[int, dict[str, float]] = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        rows.setdefault(row["step"], {}).update(row)
    return {s: {name: rows[s][key] for name, key in METRICS.items()} for s in STEPS}


def batch_wide(arm: str) -> dict[int, dict]:
    with open(f"jack/outputs/h200_run/f3_{arm}.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["scope"] == "batch_wide"]
    out = {}
    for batch in range(5):
        harms = sorted((float(r["harm"]) for r in rows if int(r["batch"]) == batch), reverse=True)
        assert len(harms) == 8
        out[batch] = {
            "harms_desc": harms,
            "n_above_1": sum(h > 1.0 for h in harms),
            "median": statistics.median(harms),
            "max": harms[0],
        }
    return out


def main(out_path: str = "jack/outputs/h2_h3_log_audit.json") -> None:
    evals = {arm: eval_rows(run_id) for arm, run_id in RUNS.items()}
    print(
        f"{'run':<9} | {'step':>6} | {'CI-masked KL':>12} | {'total L0':>8} | {'20-step PGD KL':>14}"
    )
    for arm, rows in evals.items():
        for step, m in rows.items():
            print(
                f"{arm:<9} | {step:>6} | {m['ci_masked_kl']:12.4f} | {m['total_l0']:8.2f} | {m['pgd20_kl']:14.4f}"
            )

    f3 = {arm: batch_wide(arm) for arm in ("T1_seed0", "T1_seed1")}
    print()
    print(
        f"{'batch':>5} | {'seed':>4} | {'harm of the 8 starts, descending':<55} | >1.0 | median |    max"
    )
    for batch in range(5):
        for seed, arm in enumerate(f3):
            b = f3[arm][batch]
            harms = " ".join(f"{h:6.2f}" for h in b["harms_desc"])
            print(
                f"{batch:>5} | {seed:>4} | {harms:<55} | {b['n_above_1']:>4} | {b['median']:6.2f} | {b['max']:6.2f}"
            )

    Path(out_path).write_text(json.dumps({"eval": evals, "batch_wide": f3}, indent=2))


if __name__ == "__main__":
    fire.Fire(main)
