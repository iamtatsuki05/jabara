"""Fine-tune a causal LM and save checkpoints. See scripts/llm/README.md.

usage: uv run python scripts/llm/train/run_train.py CONFIG.json [--field=value ...]
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import fire

from jabara_experiments.common.config import load_cli_config
from jabara_experiments.llm.train import TrainConfig, run_train


def main(config_file_path: str | Path, **overrides: Any) -> None:
    run_train(load_cli_config(TrainConfig, config_file_path, **overrides))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    fire.Fire(main)
