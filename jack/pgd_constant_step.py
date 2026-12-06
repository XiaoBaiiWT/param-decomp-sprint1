import json
import statistics
import time
from pathlib import Path

import fire

from jack.check_without_ci_rmsnorm import forward_without_rmsnorm
from jack.pgd_check import (
    LOGGED_PGD_RECON_LOSS,
    SEEDS,
    final_eval_batches,
    load_model,
    pgd_recon_kl,
)
from param_decomp.models.components import GlobalSharedTransformerCiFn
from param_decomp.utils.distributed_utils import get_device
from param_decomp.utils.general_utils import bf16_autocast

N_STEPS = [20, 40, 80, 160, 320, 640, 1280]
STEP_SIZE = 0.1


def main(checkpoint: str, out_path: str) -> None:
    GlobalSharedTransformerCiFn.forward = forward_without_rmsnorm
    device = get_device()
    model, config = load_model(checkpoint, device)
    batches = [b.to(device) for b in final_eval_batches(config)]
    print(f"device {device}, autocast_bf16 {config.autocast_bf16}, {len(batches)} batches")

    out = Path(out_path)
    out.write_text("")
    print("n_steps | median | geometric mean | min | max | wall time (s)")
    for n_steps in N_STEPS:
        start = time.time()
        kls = []
        for seed in SEEDS:
            for batch_idx, batch in enumerate(batches):
                t = time.time()
                with bf16_autocast(enabled=config.autocast_bf16):
                    kl = pgd_recon_kl(model, config, batch, n_steps, STEP_SIZE, seed)
                kls.append(kl)
                record = {
                    "n_steps": n_steps,
                    "step_size": STEP_SIZE,
                    "seed": seed,
                    "batch": batch_idx,
                    "kl": kl,
                    "seconds": time.time() - t,
                }
                with out.open("a") as f:
                    f.write(json.dumps(record) + "\n")
        print(
            f"{n_steps} | {statistics.median(kls):.6f} | {statistics.geometric_mean(kls):.6f} | "
            f"{min(kls):.6f} | {max(kls):.6f} | {time.time() - start:.1f}"
        )
        if n_steps == 20:
            mean = statistics.mean(kls)
            assert abs(mean - LOGGED_PGD_RECON_LOSS) / LOGGED_PGD_RECON_LOSS <= 0.1, (
                f"sanity check failed: {mean:.6f} vs logged {LOGGED_PGD_RECON_LOSS:.6f}"
            )


if __name__ == "__main__":
    fire.Fire(main)
