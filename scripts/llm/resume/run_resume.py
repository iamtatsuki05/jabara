"""Resume training from Jabara archives and from the original checkpoint. See scripts/llm/README.md.

usage: uv run python scripts/llm/resume/run_resume.py CONFIG.json [--field=value ...]
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import fire

from jabara_experiments.common.config import load_cli_config
from jabara_experiments.llm.resume import ResumeConfig, run_resume


def main(config_file_path: str | Path, **overrides: Any) -> None:
    run_resume(load_cli_config(ResumeConfig, config_file_path, **overrides))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    fire.Fire(main)
