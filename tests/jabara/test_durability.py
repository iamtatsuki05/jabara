from __future__ import annotations

import mmap
import os
import stat
import weakref
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from jabara._durable import writing
from jabara.container import Archive, write_archive
from jabara.files import compress_dir, compress_file, decompress_file, split_archive
from jabara.formats.safetensors import read_safetensors, write_safetensors
from tests.jabara.conftest import make_record
from tests.jabara.test_cli import Capture, fails_in_one_line
from tests.jabara.test_files import write_safetensors_file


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
    assert os_calls[i - 1] == "fsync file"
    assert os_calls[i + 1] == "fsync dir"


def test_interrupted_write_leaves_the_old_file_and_no_temporary_file(tmp_path: Path) -> None:
    final = tmp_path / "a.bin"
    final.write_bytes(b"old")
    with pytest.raises(KeyboardInterrupt), writing(final) as tmp:  # noqa: PT012 - interrupted inside the block, after a partial write
        tmp.write_bytes(b"half")
        raise KeyboardInterrupt
    assert [p.name for p in tmp_path.iterdir()] == ["a.bin"]
    assert final.read_bytes() == b"old"


def test_failed_rename_leaves_the_old_file_and_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        raise PermissionError(dst)

    final = tmp_path / "a.bin"
    final.write_bytes(b"old")
    monkeypatch.setattr(os, "replace", refused)
    with pytest.raises(PermissionError), writing(final) as tmp:
        tmp.write_bytes(b"new")
    assert [p.name for p in tmp_path.iterdir()] == ["a.bin"]
    assert final.read_bytes() == b"old"


def test_written_file_gets_the_name_and_the_mode_of_a_new_file(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.touch()
    with writing(tmp_path / "a.bin") as tmp:
        tmp.write_bytes(b"new")
    assert [p.name for p in sorted(tmp_path.iterdir())] == ["a.bin", "plain"]
    assert (tmp_path / "a.bin").read_bytes() == b"new"
    assert (tmp_path / "a.bin").stat().st_mode == plain.stat().st_mode


@pytest.fixture
def held_files_cannot_be_deleted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deleting a file fails while this process still maps it, as on Windows (`PermissionError: [WinError 32]`);
    POSIX allows it, so without this the delete of a mapped original passes unnoticed here."""
    maps: list[tuple[os.stat_result, weakref.ref[mmap.mmap]]] = []

    class Tracked(mmap.mmap):
        def __init__(self, fileno: int, *args: object, **kwargs: object) -> None:
            maps.append((os.fstat(fileno), weakref.ref(self)))

    unlink = Path.unlink

    def refusing(self: Path, missing_ok: bool = False) -> None:
        if self.exists():
            st = self.stat()
            if any(os.path.samestat(st, at) and (m := ref()) is not None and not m.closed for at, ref in maps):
                raise PermissionError(13, "the file is mapped by this process", str(self))
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(mmap, "mmap", Tracked)
    monkeypatch.setattr(Path, "unlink", refusing)


@pytest.mark.usefixtures("held_files_cannot_be_deleted")
@pytest.mark.parametrize("name", ["model.safetensors", "optimizer.pt"])
def test_compress_lets_go_of_the_original_before_it_deletes_it(tmp_path: Path, name: str) -> None:
    for directory in (tmp_path / "file", tmp_path / "dir"):
        directory.mkdir()
        if name == "optimizer.pt":
            torch.save({"w": torch.ones(64), "step": torch.tensor(3)}, directory / name)
        else:
            save_file({"w": np.ones(64, dtype=np.float32)}, str(directory / name))
    compress_file(tmp_path / "file" / name)
    compress_dir(tmp_path / "dir")
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == [f"{name}.jbr", f"{name}.jbr"]


@pytest.fixture
def held_by_another_program(monkeypatch: pytest.MonkeyPatch) -> Callable[[Path], None]:
    """Deleting a file that this returns a function to name fails, as on Windows while another program holds the file
    open (`PermissionError: [WinError 32]`)."""
    held: set[Path] = set()
    unlink = Path.unlink

    def refusing(self: Path, missing_ok: bool = False) -> None:
        if self.exists() and self.resolve() in held:
            raise PermissionError(13, "the file is held open by another program", str(self))
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", refusing)
    return lambda path: held.add(path.resolve())


def test_compress_that_cannot_delete_its_source_keeps_it_beside_a_complete_archive(
    tmp_path: Path, held_by_another_program: Callable[[Path], None], capsys: Capture
) -> None:
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    before = src.read_bytes()
    held_by_another_program(src)
    assert "held open by another program" in fails_in_one_line(capsys, "compress", str(src))
    assert src.read_bytes() == before
    with Archive.open(tmp_path / "model.safetensors.jbr") as archive:
        archive.verify()


def test_decompress_that_cannot_delete_its_archive_keeps_it_beside_a_complete_file(
    tmp_path: Path, held_by_another_program: Callable[[Path], None], capsys: Capture
) -> None:
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    original = src.read_bytes()
    compress_file(src)
    archive = tmp_path / "model.safetensors.jbr"
    held_by_another_program(archive)
    assert "held open by another program" in fails_in_one_line(capsys, "decompress", str(archive))
    assert src.read_bytes() == original
    with Archive.open(archive) as kept:
        kept.verify()


def test_join_that_cannot_delete_a_part_keeps_it_beside_a_complete_archive(
    tmp_path: Path, held_by_another_program: Callable[[Path], None], capsys: Capture
) -> None:
    path = tmp_path / "x.jbr"
    write_archive(path, [make_record(f"t{i}", "float32", (256,), seed=i) for i in range(4)], chunk_size=256)
    split_archive(path, parts=2)
    second = tmp_path / "x.jbr.002"
    held_by_another_program(second)
    assert "held open by another program" in fails_in_one_line(capsys, "join", str(path))
    assert second.exists()
    with Archive.open(path) as joined:
        joined.verify()
        assert joined.names() == ["t0", "t1", "t2", "t3"]
