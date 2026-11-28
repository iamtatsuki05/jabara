"""Compare every codec on the checkpoints of a vision training run: the stage of scripts/llm/compare. See
scripts/vision/README.md.

usage: uv run python scripts/vision/compare/run_vision_compare.py CONFIG.json [--field=value ...]
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import fire

from jabara_experiments.common.config import load_cli_config
from jabara_experiments.llm.compare import CompareConfig, run_compare


def main(config_file_path: str | Path, **overrides: Any) -> None:
    run_compare(load_cli_config(CompareConfig, config_file_path, **overrides))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    fire.Fire(main)
