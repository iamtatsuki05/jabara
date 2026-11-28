from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from jabara.container import write_archive
from tests.jabara.conftest import make_record


@pytest.fixture
def os_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What reaches the OS, in order: 'fsync file', 'fsync dir', and 'rename <name>'."""
    calls: list[str] = []
    fsync, replace = os.fsync, os.replace

    def logged_fsync(fd: int) -> None:
        calls.append("fsync dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "fsync file")
        fsync(fd)

    def logged_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        calls.append(f"rename {Path(dst).name}")
        replace(src, dst)

    monkeypatch.setattr(os, "fsync", logged_fsync)
    monkeypatch.setattr(os, "replace", logged_replace)
    return calls


@pytest.mark.skipif(os.name != "posix", reason="a directory can be fsynced on POSIX only")
def test_archive_is_on_disk_before_its_name_and_name_before_return(tmp_path: Path, os_calls: list[str]) -> None:
    write_archive(tmp_path / "a.jbr", [make_record("w", "float32", (64,))])
    i = os_calls.index("rename a.jbr")
    assert os_calls[i - 1] == "fsync file" and os_calls[i + 1] == "fsync dir"
