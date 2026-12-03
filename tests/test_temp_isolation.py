"""Each test's directories reach no other test's archives (`tests/conftest.py`)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from jabara._bases import Scan


def reach(directory: Path) -> list[Path]:
    """The directories in which an archive of `directory` is looked for or guarded, hidden and linked ones too."""
    return [d for _, dirs in Scan()._groups(directory, every=True) for d in dirs]


def assert_only_its_own(top: Path, basetemp: Path) -> None:
    for directory in (top, top / "run" / "checkpoint-1"):
        directory.mkdir(parents=True, exist_ok=True)
        for d in reach(directory):
            assert d != basetemp, f"{directory} reaches every test's directory through {d}"
            if d != top and top not in d.parents:
                assert d in top.parents, d
                assert [p.name for p in d.iterdir()] == [top.relative_to(d).parts[0]], d


def test_tmp_path_reaches_no_other_test(tmp_path: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    assert_only_its_own(tmp_path, tmp_path_factory.getbasetemp())
    assert tmp_path.name == tmp_path.parent.parent.name, "the name pytest gives it, which some tests read"
    assert tmp_path.name.startswith("test_tmp_path_reaches_no_other"), tmp_path.name


def test_a_factory_directory_reaches_no_other_test(tmp_path_factory: pytest.TempPathFactory) -> None:
    shared = tmp_path_factory.mktemp("shared")
    assert_only_its_own(shared, tmp_path_factory.getbasetemp())
    assert re.fullmatch(r"shared\d+", shared.name), shared.name
    assert tmp_path_factory.mktemp("plain", numbered=False).name == "plain"
