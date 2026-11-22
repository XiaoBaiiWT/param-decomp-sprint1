import fire
import torch

import param_decomp.persistent_pgd as persistent_pgd
from param_decomp.experiments.lm.lm_decomposition import main

original_init = persistent_pgd.PersistentPGDState.__init__


def per_document_init(self: persistent_pgd.PersistentPGDState, *args, **kwargs) -> None:
    original_init(self, *args, **kwargs)
    assert self._skip_all_reduce, "set the YAML scope to per_batch_per_position"
    with torch.no_grad():
        self.sources = {k: v[:, :1].clone().requires_grad_(True) for k, v in self.sources.items()}
    self.optimizer.init_state(self.sources)


persistent_pgd.PersistentPGDState.__init__ = per_document_init

if __name__ == "__main__":
    fire.Fire(main)
