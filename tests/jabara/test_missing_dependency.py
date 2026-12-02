"""Reading an archive whose codec needs a package that is not installed raises `MissingDependencyError`."""

from __future__ import annotations

import shutil
from functools import partial
from pathlib import Path

import pytest

from jabara.container import Archive
from jabara.errors import MissingDependencyError


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("how", ["read", "verify"])
def test_a_missing_package_is_not_reported_as_corruption(
    tmp_path: Path, request: pytest.FixtureRequest, how: str, threads: int
) -> None:
    path = tmp_path / "z.jbr"
    shutil.copyfile(Path(__file__).parent / "data" / "zipnn.pt.jbr", path)  # committed: zipnn need not be installed
    request.getfixturevalue("no_zipnn")
    with Archive.open(path) as archive:
        run = partial(archive.read, "weight") if how == "read" else archive.verify
        with pytest.raises(MissingDependencyError, match=r"z\.jbr: tensor 'weight' chunk 0: codec zipnn/1 needs"):
            run(threads=threads)
