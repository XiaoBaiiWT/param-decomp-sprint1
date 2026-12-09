"""Decide whether T2b and T2c launch, from F3's summary on Goodfire's SimpleStories decomposition.

Exits 0 to launch, 1 not to; writes the decision and its numbers to jack/outputs/results/t2_rule.json.
"""

import json
import statistics
import sys
from pathlib import Path
from typing import Any

import fire


def decide(summary: dict[str, Any], position_level_raises_loss: bool) -> dict[str, Any]:
    doc = summary["per_document"]["worst_harm_per_batch"]
    staged = summary["staged_f0.5"]["worst_harm_per_batch"]
    median_doc, median_staged = statistics.median(doc), statistics.median(staged)
    n_higher = sum(s > d for s, d in zip(staged, doc, strict=True))
    f3_passes = median_staged >= 1.2 * median_doc and n_higher >= 4
    return dict(
        median_worst_harm_per_document=median_doc,
        median_worst_harm_staged=median_staged,
        staged_over_per_document=median_staged / median_doc,
        batches_staged_higher=n_higher,
        f3_rule_passes=f3_passes,
        position_level_raises_loss=position_level_raises_loss,
        launch=f3_passes and position_level_raises_loss,
    )


def main(summary_path: str, position_level_raises_loss: bool) -> None:
    decision = decide(json.loads(Path(summary_path).read_text()), position_level_raises_loss)
    print(json.dumps(decision, indent=1))
    Path("jack/outputs/results").mkdir(parents=True, exist_ok=True)
    Path("jack/outputs/results/t2_rule.json").write_text(json.dumps(decision, indent=1))
    sys.exit(0 if decision["launch"] else 1)


if __name__ == "__main__":
    fire.Fire(main)
