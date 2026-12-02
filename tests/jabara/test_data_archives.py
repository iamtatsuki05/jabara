"""The archives in `data/` that `data/make_archives.py` writes: the script still writes them, and what a deep skeleton
does on each platform."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

from jabara.container import Archive
from jabara.errors import ArchiveFormatError
from tests.jabara.conftest import require_zipnn
from tests.scripts import load_script

DATA = Path(__file__).parent / "data"
MAKE = load_script(DATA / "make_archives.py")


def data_area(path: Path) -> bytes:
    """The bytes before the index: the magic and every chunk's payload."""
    raw = path.read_bytes()
    (index_length,) = struct.unpack("<Q", raw[-20:-12])  # the trailer: index length, index CRC-32, end magic
    return raw[: len(raw) - 20 - index_length]


@pytest.mark.parametrize("name", sorted(MAKE.WRITERS))
def test_the_script_still_writes_the_committed_archive(tmp_path: Path, name: str) -> None:
    if name == "zipnn.pt.jbr":
        require_zipnn()
    MAKE.WRITERS[name](tmp_path / name)
    assert data_area(tmp_path / name) == data_area(DATA / name)
    with Archive.open(tmp_path / name) as fresh, Archive.open(DATA / name) as committed:
        # The writer field names the Jabara version, which a release changes.
        assert fresh.index.model_dump(exclude={"writer"}) == committed.index.model_dump(exclude={"writer"})


def test_a_skeleton_deeper_than_windows_reads_is_an_archive_error_there() -> None:
    """pydantic-core validates 99 levels on Windows and 255 elsewhere, so an archive written with a skeleton of 150
    levels on Linux or macOS reads there and not on Windows."""
    if sys.platform == "win32":
        with pytest.raises(ArchiveFormatError, match="malformed index"):
            Archive.open(DATA / "deep-skeleton.jbr")
    else:
        with Archive.open(DATA / "deep-skeleton.jbr") as archive:
            assert archive.index.skeleton == MAKE.nested(MAKE.DEEP)
