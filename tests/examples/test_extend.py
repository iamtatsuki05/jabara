"""The extension examples on the project page run as written: each defines something and round-trips it."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

import jabara.container
from jabara.files import SUFFIX

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "extend"


@pytest.mark.parametrize("name", ["custom_codec", "custom_assigner", "custom_schema"])
def test_example_runs(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    written: list[Path] = []
    write_archive = jabara.container.write_archive

    def recording(path: Any, *args: Any, **kwargs: Any) -> Any:
        written.append(Path(path))
        return write_archive(path, *args, **kwargs)

    monkeypatch.setattr(jabara.container, "write_archive", recording)
    runpy.run_path(str(EXAMPLES / f"{name}.py"), run_name="__main__")
    # The convention is `<name>.jbr`; the pages show these files as they are.
    assert written
    assert all(p.suffix == SUFFIX for p in written)
