from pathlib import Path
from typing import Any

import yaml

from param_decomp.configs import Config

ARMS = ("T1_seed0", "T1_seed1", "T2a", "T2b", "T2c")
ARM_KEYS = {"multilevel_ppgd", "seed"}
SMOKE_KEYS = {"steps", "save_freq", "train_log_freq"}


def load(kind: str, arm: str) -> dict[str, Any]:
    return yaml.safe_load(Path(f"jack/configs/ss2L_{kind}_{arm}.yaml").read_text())


def differing_keys(a: dict[str, Any], b: dict[str, Any]) -> set[str]:
    return {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}


def main() -> None:
    for kind in ("full", "smoke"):
        base = load(kind, ARMS[0])
        for arm in ARMS:
            config = load(kind, arm)
            diff = differing_keys(base, config)
            assert diff <= ARM_KEYS, f"{kind} {arm} differs from {ARMS[0]} in {diff - ARM_KEYS}"
            Config(**{k: v for k, v in config.items() if k != "multilevel_ppgd"})
            print(
                f"{kind} {arm}: differs from {ARMS[0]} in {sorted(diff)}; seed {config['seed']}, levels {config['multilevel_ppgd']}"
            )
    for arm in ARMS:
        diff = differing_keys(load("full", arm), load("smoke", arm))
        assert diff == SMOKE_KEYS, f"smoke {arm} differs from full in {diff}"
    for arm, allowed in (("T5", {"langevin_T"}), ("T5b", {"level_settings", "sac"})):
        smoke_diff = differing_keys(load("full", arm), load("smoke", arm))
        assert smoke_diff <= SMOKE_KEYS, f"smoke {arm} differs from full in {smoke_diff}"
        for kind in ("full", "smoke"):
            base, config = load(kind, ARMS[0]), load(kind, arm)
            if kind == "smoke":
                base = {**base, **{k: config[k] for k in SMOKE_KEYS}}
            assert differing_keys(base, config) == {"multilevel_ppgd"}
            diff = differing_keys(base["multilevel_ppgd"], config["multilevel_ppgd"])
            assert diff == allowed, f"{kind} {arm}: multilevel_ppgd differs in {diff}"
            print(f"{kind} {arm}: differs from {ARMS[0]} only in multilevel_ppgd.{sorted(diff)}")
    full = load("full", ARMS[0])
    assert full["steps"] == 100_000 and full["batch_size"] == 24 and full["autocast_bf16"]
    assert full["steps"] // full["save_freq"] == 5 and full["train_log_freq"] == 100
    print(f"smoke configs differ from full only in {sorted(SMOKE_KEYS)}")


if __name__ == "__main__":
    main()
