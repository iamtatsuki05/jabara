from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest


class IsolatedTempPathFactory:
    """`tmp_path_factory` whose directories, `tmp_path`'s included, lie two levels below pytest's own. Jabara finds
    and protects base archives in an archive's directory, its parent, and the parent's other subdirectories, so
    directories that are siblings would find the archives other tests left behind."""

    def __init__(self, factory: pytest.TempPathFactory) -> None:
        self._factory = factory

    def mktemp(self, basename: str, numbered: bool = True) -> Path:
        outer = self._factory.mktemp(basename, numbered)
        path = outer / "isolated" / outer.name  # the name pytest gave it, which some tests read
        path.mkdir(parents=True)
        return path

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - everything else is pytest's factory, as it is
        return getattr(self._factory, name)


@pytest.fixture(scope="session")
def tmp_path_factory(tmp_path_factory: pytest.TempPathFactory) -> IsolatedTempPathFactory:
    return IsolatedTempPathFactory(tmp_path_factory)
