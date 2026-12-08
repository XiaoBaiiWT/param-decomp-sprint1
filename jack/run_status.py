import json
import re
from pathlib import Path

import fire

from param_decomp.settings import PARAM_DECOMP_OUT_DIR

KEYS = (
    "train/loss/total",
    "train/loss/PersistentPGDReconLoss",
    "train/l0/mean",
    "train/ppgd/n_warmup_updates",
    "train/ppgd/n_main_updates",
    "train/ppgd/grad_snr_all_tokens/mean",
    "train/ppgd/grad_snr_all_tokens_floor",
    "train/ppgd/grad_snr_per_doc/mean",
    "train/ppgd/grad_snr_per_doc_floor",
)


def main(log_path: str) -> None:
    """The latest training log row of the run that wrote `log_path`, and any errors in the log."""
    log = Path(log_path).read_text()
    match = re.search(r"Run ID: (\S+)", log)
    assert match is not None, f"no Run ID in {log_path} yet"
    rows = [
        json.loads(line)
        for line in (PARAM_DECOMP_OUT_DIR / "decompositions" / match.group(1) / "metrics.jsonl")
        .read_text()
        .splitlines()
        if "train/loss/total" in line
    ]
    row = rows[-1]
    print(f"run {match.group(1)}, step {row['step']}")
    for k in KEYS:
        print(f"  {k}: {row[k]:.4f}")
    for k, v in row.items():
        if k.endswith("straightness/mean") or k.endswith("straightness_floor"):
            print(f"  {k}: {v:.4f}")
    print(f"guard errors: {log.count('RunGuardError')}, tracebacks: {log.count('Traceback')}")


if __name__ == "__main__":
    fire.Fire(main)
