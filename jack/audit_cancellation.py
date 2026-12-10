import json
from pathlib import Path

import fire
import torch
from torch import Tensor

from jack.pgd_check import load_model


def extract_uv_w_delta(model, k: str) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return float64 tensors (U_mat, V_mat, W, delta) where:
    U_mat: (d_out, C), V_mat: (d_in, C), W: (d_out, d_in), delta: (d_out, d_in)
    such that U_mat @ V_mat.T + delta == W.
    `Components.U` is stored as (C, d_out) and `Components.V` as (d_in, C)."""
    components = model.components[k]
    return (
        components.U.T.double(),
        components.V.double(),
        model.target_weight(k).double(),
        model.calc_weight_deltas()[k].double(),
    )


@torch.no_grad()
def matrix_metrics(U: Tensor, V: Tensor, W: Tensor, delta: Tensor) -> dict[str, float]:
    sum_M = U @ V.T
    target_no_delta = W - delta
    # Invariant 1: verify U, V orientation and delta definition
    recon_err = (sum_M - target_no_delta).norm().item() / max(target_no_delta.norm().item(), 1e-12)
    assert recon_err < 1e-3, f"U@V.T != W-delta (rel err {recon_err:.3e}); check transpose/keys"

    G = (U.T @ U) * (V.T @ V)  # (C, C) Frobenius Gram matrix
    total_sq = G.sum().item()
    # Invariant 2: verify Gram sum equals ||W - delta||_F^2
    norm_sq = (target_no_delta**2).sum().item()
    gram_err = abs(total_sq - norm_sq) / max(norm_sq, 1e-12)
    assert gram_err < 1e-4, f"Gram sum mismatch: {gram_err:.3e}"

    diag = G.diag().clamp(min=0.0)
    off = G - torch.diag(diag)
    e_neg = (-off.clamp(max=0.0)).sum().item()

    # Pairwise cosines among non-zero components
    norms = diag.sqrt()
    alive = norms > 1e-12
    if alive.sum() > 1:
        G_a = G[alive][:, alive]
        n_a = norms[alive]
        cos = G_a / (n_a[:, None] * n_a[None, :])
        off_cos = cos[~torch.eye(cos.shape[0], dtype=torch.bool)]
        cos_p01 = off_cos.quantile(0.01).item()
        cos_min = off_cos.min().item()
    else:
        cos_p01, cos_min = 0.0, 0.0

    return {
        "R2": diag.sum().item() / max(total_sq, 1e-12),
        "R1": norms.sum().item() / max(total_sq**0.5, 1e-12),
        "cancel_frac": e_neg / max(total_sq, 1e-12),
        "delta_rel": delta.norm().item() / max(W.norm().item(), 1e-12),
        "cos_p01": cos_p01,
        "cos_min": cos_min,
        "recon_err": recon_err,
    }


def audit_checkpoint(checkpoint: str) -> dict:
    model, _ = load_model(checkpoint, "cpu")
    per_matrix = {}
    for k in model.target_module_paths:
        U, V, W, delta = extract_uv_w_delta(model, k)
        per_matrix[k] = matrix_metrics(U, V, W, delta)
    keys = list(next(iter(per_matrix.values())).keys())
    mean = {m: sum(v[m] for v in per_matrix.values()) / len(per_matrix) for m in keys}
    return {"checkpoint": checkpoint, "mean": mean, "per_matrix": per_matrix}


def main(out_path: str = "jack/outputs/h1_cancellation_audit.json") -> None:
    targets = {
        "s-eab2ace8_400k": str(Path("~/goodfire/s-eab2ace8_local/model_400000.pth").expanduser()),
        **{
            f"T1_s0_{s}k": str(
                Path(f"~/param_decomp_out/decompositions/p-ecb4b4a3/model_{s}000.pth").expanduser()
            )
            for s in (20, 40, 60, 80, 100)
        },
        **{
            f"T1_s1_{s}k": str(
                Path(f"~/param_decomp_out/decompositions/p-50605c9a/model_{s}000.pth").expanduser()
            )
            for s in (20, 40, 60, 80, 100)
        },
    }
    results = {}
    print(
        f"{'name':<16} | {'R2':>7} | {'R1':>7} | {'cancel_frac':>11} | {'delta_rel':>9} | {'cos_p01':>8} | {'cos_min':>8}"
    )
    for name, path in targets.items():
        res = audit_checkpoint(path)
        results[name] = res
        m = res["mean"]
        print(
            f"{name:<16} | {m['R2']:7.3f} | {m['R1']:7.2f} | {m['cancel_frac']:11.3f} | {m['delta_rel']:9.4f} | {m['cos_p01']:8.4f} | {m['cos_min']:8.4f}"
        )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    fire.Fire(main)
