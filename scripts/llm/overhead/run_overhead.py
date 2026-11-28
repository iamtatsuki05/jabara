"""Time checkpoint saves and loads of a Trainer with and without jabara.hf.attach. See scripts/llm/README.md.

usage: uv run python scripts/llm/overhead/run_overhead.py CONFIG.json [--field=value ...]
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import fire

from jabara_experiments.common.config import load_cli_config
from jabara_experiments.llm.overhead import OverheadConfig, run_overhead


def main(config_file_path: str | Path, **overrides: Any) -> None:
    run_overhead(load_cli_config(OverheadConfig, config_file_path, **overrides))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    fire.Fire(main)
