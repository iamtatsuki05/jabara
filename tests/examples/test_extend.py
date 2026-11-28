"""The extension examples on the project page run as written: each defines something and round-trips it."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "extend"


@pytest.mark.parametrize("name", ["custom_codec", "custom_assigner", "custom_schema"])
def test_example_runs(name: str) -> None:
    runpy.run_path(str(EXAMPLES / f"{name}.py"), run_name="__main__")
