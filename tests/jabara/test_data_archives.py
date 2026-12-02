"""The archives in `data/` that `data/make_archives.py` writes: the script still writes them, and what a deep skeleton
does on each platform."""

from __future__ import annotations

import struct
import sys
from importlib.metadata import version
from pathlib import Path

import pytest

from jabara.container import Archive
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
    elif sys.platform == "win32":
        # write_archive's check builds the index from Python objects, which pydantic-core stops at 97 levels there.
        with pytest.raises(
            ValueError, match="skeleton or source is too deeply nested or otherwise cannot be written on this platform"
        ):
            MAKE.WRITERS[name](tmp_path / name)
        return
    MAKE.WRITERS[name](tmp_path / name)
    with Archive.open(tmp_path / name) as fresh, Archive.open(DATA / name) as committed:
        assert {n: fresh.read(n) for n in fresh.names()} == {n: committed.read(n) for n in committed.names()}
        # The writer field names the Jabara version, which a release changes; a zipnn of another release codes the
        # same bytes into payloads of other lengths.
        layout = {"tensors": {"__all__": {"chunks": {"__all__": {"offset", "length"}}}}}
        fields = {"writer": True} | ({} if same_coder(name) else layout)
        assert fresh.index.model_dump(exclude=fields) == committed.index.model_dump(exclude=fields)
    if same_coder(name):
        assert data_area(tmp_path / name) == data_area(DATA / name)


def same_coder(name: str) -> bool:
    return name != "zipnn.pt.jbr" or version("zipnn") == MAKE.ZIPNN_VERSION


def test_a_skeleton_deeper_than_windows_writes_reads_everywhere() -> None:
    """On Windows `write_archive` accepts 97 levels of skeleton, where pydantic-core's guard stops the model it builds
    to check the index; reading the index from JSON goes deeper, so an archive written with 150 levels on Linux or macOS
    opens there too."""
    with Archive.open(DATA / "deep-skeleton.jbr") as archive:
        assert archive.index.skeleton == MAKE.nested(MAKE.DEEP)
