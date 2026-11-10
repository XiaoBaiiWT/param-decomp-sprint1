from typing import Any

import fire
from torch import Tensor, nn

import param_decomp.experiments.tms.tms_decomposition as tms_decomposition
from param_decomp.models.batch_and_loss_fns import run_batch_first_element


def run_batch_tensor_or_first_element(model: nn.Module, batch: Any) -> Tensor:
    if isinstance(batch, Tensor):
        return model(batch)
    return run_batch_first_element(model, batch)


tms_decomposition.run_batch_first_element = run_batch_tensor_or_first_element

if __name__ == "__main__":
    fire.Fire(tms_decomposition.main)
