"""Reading an archive whose codec needs a package that is not installed raises `MissingDependencyError`."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import pytest

from jabara.assign import CodecChoice
from jabara.container import Archive, write_archive
from jabara.errors import MissingDependencyError
from tests.jabara.conftest import Fixed, make_record


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("how", ["read", "verify"])
def test_a_missing_package_is_not_reported_as_corruption(
    tmp_path: Path, request: pytest.FixtureRequest, how: str, threads: int
) -> None:
    pytest.importorskip("zipnn")
    path = tmp_path / "z.jbr"
    write_archive(path, [make_record("w", "float32", (1024,), seed=1)], assign=Fixed(CodecChoice(codec_id="zipnn/1")))
    request.getfixturevalue("no_zipnn")
    with Archive.open(path) as archive:
        run = partial(archive.read, "w") if how == "read" else archive.verify
        with pytest.raises(MissingDependencyError, match=r"z\.jbr: tensor 'w' chunk 0: codec zipnn/1 needs"):
            run(threads=threads)
