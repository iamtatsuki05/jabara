from __future__ import annotations

import os
import stat
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from jabara.container import write_archive
from jabara.files import compress_file, decompress_file
from jabara.formats.safetensors import read_safetensors, write_safetensors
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


def archive(tmp_path: Path) -> str:
    write_archive(tmp_path / "a.jbr", [make_record("w", "float32", (64,))])
    return "a.jbr"


def safetensors(tmp_path: Path) -> str:
    save_file({"w": np.ones(3, dtype=np.float32)}, str(tmp_path / "src.safetensors"))
    header, records = read_safetensors(tmp_path / "src.safetensors")
    write_safetensors(tmp_path / "copy.safetensors", header, (bytes(r.data) for r in records))
    return "copy.safetensors"


def torch_file(tmp_path: Path) -> str:
    torch.save({"w": torch.ones(3)}, tmp_path / "optimizer.pt")
    compress_file(tmp_path / "optimizer.pt")
    decompress_file(tmp_path / "optimizer.pt.jbr")
    return "optimizer.pt"


@pytest.mark.parametrize("write", [archive, safetensors, torch_file])
@pytest.mark.skipif(os.name != "posix", reason="a directory can be fsynced on POSIX only")
def test_file_is_on_disk_before_its_name_and_name_before_return(
    tmp_path: Path, os_calls: list[str], write: Callable[[Path], str]
) -> None:
    # compress_file and decompress_file delete the source once the new file is written, so the new file's data
    # and its directory entry must be on stable storage first.
    name = write(tmp_path)
    i = os_calls.index(f"rename {name}")
    assert os_calls[i - 1] == "fsync file" and os_calls[i + 1] == "fsync dir"
