import fire
import torch
from jaxtyping import Float
from torch import Tensor

from jack.pgd_check import main
from param_decomp.models.components import GlobalSharedTransformerCiFn


def forward_without_rmsnorm(
    self: GlobalSharedTransformerCiFn, input_acts: dict[str, Float[Tensor, "... d_in"]]
) -> dict[str, Float[Tensor, "... C"]]:
    """`GlobalSharedTransformerCiFn.forward` as at 28f64360e: raw inputs, no `F.rms_norm`."""
    concatenated = torch.cat([input_acts[name] for name in self.layer_order], dim=-1)
    x = self._input_projector(concatenated)
    assert x.ndim == 3
    for block in self._blocks:
        x = block(x)
    split_outputs = torch.split(self._output_head(x), self.split_sizes, dim=-1)
    return {name: split_outputs[i] for i, name in enumerate(self.layer_order)}


if __name__ == "__main__":
    GlobalSharedTransformerCiFn.forward = forward_without_rmsnorm
    fire.Fire(main)
