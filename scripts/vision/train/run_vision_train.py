"""Train resnet18 with SGD and momentum and save checkpoints. See scripts/vision/README.md.

usage: uv run python scripts/vision/train/run_vision_train.py CONFIG.json [--field=value ...]
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import fire

from jabara_experiments.common.config import load_cli_config
from jabara_experiments.vision.train import VisionTrainConfig, run_vision_train


def main(config_file_path: str | Path, **overrides: Any) -> None:
    run_vision_train(load_cli_config(VisionTrainConfig, config_file_path, **overrides))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    fire.Fire(main)
