"""Write every number of the paper from the result files of the runs a config lists. See scripts/llm/README.md.

usage: uv run python scripts/llm/report/run_report.py CONFIG.json [--field=value ...]
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import fire

from jabara_experiments.common.config import load_cli_config
from jabara_experiments.llm.report import run_report
from jabara_experiments.llm.report_runs import ReportConfig


def main(config_file_path: str | Path, **overrides: Any) -> None:
    run_report(load_cli_config(ReportConfig, config_file_path, **overrides))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    fire.Fire(main)
