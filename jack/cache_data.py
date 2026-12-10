from pathlib import Path

import fire
import yaml

from param_decomp.configs import Config, LMTaskConfig
from param_decomp.data import DatasetConfig, create_data_loader, input_ids_collate_fn


def main(*config_paths: str) -> None:
    """Tokenise and cache (in the Hugging Face cache) the train and eval splits each config will
    load, with the same shuffle seeds as lm_decomposition.py, so runs start without tokenising."""
    for path in config_paths:
        raw = yaml.safe_load(Path(path).read_text())
        for block in ("multilevel_ppgd", "branch_resume", "pool4"):
            raw.pop(block, None)
        config = Config(**raw)
        task_config = config.task_config
        assert isinstance(task_config, LMTaskConfig)
        for split, global_seed in (
            (task_config.train_data_split, config.seed),
            (task_config.eval_data_split, config.seed + 1),
        ):
            loader, _ = create_data_loader(
                dataset_config=DatasetConfig(
                    name=task_config.dataset_name,
                    hf_tokenizer_path=config.tokenizer_name,
                    split=split,
                    n_ctx=task_config.max_seq_len,
                    is_tokenized=task_config.is_tokenized,
                    streaming=task_config.streaming,
                    column_name=task_config.column_name,
                    shuffle_each_epoch=task_config.shuffle_each_epoch,
                    seed=task_config.dataset_seed,
                ),
                batch_size=config.batch_size,
                buffer_size=task_config.buffer_size,
                global_seed=global_seed,
                collate_fn=input_ids_collate_fn,
            )
            n_batches = len(loader)
            print(f"{path}: {split} (shuffle seed {global_seed}) cached, {n_batches} batches")


if __name__ == "__main__":
    fire.Fire(main)
