"""Archives laid out as several files: `split_archive`, `join_archive`, `compress --part-size`, and the reader."""

from __future__ import annotations

import errno
import hashlib
import os
import random
import re
import shutil
import stat
import sys
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

import pytest

from jabara import _durable, parts
from jabara.container import Archive, write_archive
from jabara.errors import ArchiveFormatError, BaseMismatchError, JabaraError
from jabara.files import (
    compress_dir,
    compress_file,
    decompress_dir,
    decompress_file,
    join_archive,
    split_archive,
)
from jabara.parts import HEADER_SIZE, PART_MAGIC, parse_size, part_path, plan_cuts
from tests.jabara.conftest import make_record
from tests.jabara.test_cli import Capture, fails, fails_in_one_line, run
from tests.jabara.test_delta_archive import delta, perturbed
from tests.jabara.test_files import write_safetensors_file

RECORDS = [
    make_record("a", "float32", (200,), seed=1),
    make_record("b", "bfloat16", (150,), seed=2),
    make_record("c", "uint8", (300,), seed=3),
]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make(tmp_path: Path, name: str = "x.jbr", *, seed: int = 0, chunk_size: int = 100) -> Path:
    """An archive of many small chunks, so that it can be cut in many places."""
    records = [make_record(r.meta.name, r.meta.dtype, r.meta.shape, seed=seed + i) for i, r in enumerate(RECORDS)]
    path = tmp_path / name
    write_archive(path, records, chunk_size=chunk_size)
    return path


def files(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir())


def tensors(path: Path) -> dict[str, bytes]:
    with Archive.open(path) as a:
        a.verify()
        return {n: a.read(n) for n in a.names()}


# --- sizes ---


@pytest.mark.parametrize(
    ("text", "nbytes"),
    [
        ("1", 1),
        ("512B", 512),
        ("2KB", 2_000),
        ("3MB", 3_000_000),
        ("2GB", 2_000_000_000),
        ("1TB", 10**12),
        ("2KiB", 2048),
        ("500MiB", 500 << 20),
        ("2GiB", 2 << 30),
        ("1TiB", 1 << 40),
        ("2gib", 2 << 30),
        ("2Gb", 2_000_000_000),
        (" 7 ".strip(), 7),
    ],
)
def test_parse_size_units(text: str, nbytes: int) -> None:
    assert parse_size(text) == nbytes


@pytest.mark.parametrize("text", ["", "0", "0MiB", "-1", "1.5GB", "GB", "2G", "2 GB", "2XB", "٣", "1e3", "0x10"])
def test_parse_size_refuses_what_is_not_a_size(text: str) -> None:
    with pytest.raises(ValueError, match="not a size"):
        parse_size(text)


# --- where to cut ---


def test_cuts_fall_on_boundaries_and_every_part_fits() -> None:
    bounds = [0, 40, 100, 130, 260, 300, 410, 420]
    for size in range(HEADER_SIZE + 130, 420):
        cuts = plan_cuts(bounds, part_size=size, parts=None)
        edges = [0, *cuts, 420]
        assert set(cuts) <= set(bounds)
        assert all(b - a + HEADER_SIZE <= size for a, b in pairwise(edges))
        assert cuts == sorted(set(cuts))


def test_an_archive_that_fits_has_no_cuts() -> None:
    assert plan_cuts([0, 50, 100], part_size=100 + HEADER_SIZE, parts=None) == []


def test_a_chunk_larger_than_a_part_is_refused() -> None:
    with pytest.raises(ValueError, match="does not fit in a part"):
        plan_cuts([0, 50, 400, 450], part_size=200, parts=None)


@pytest.mark.parametrize("n", [2, 3, 4, 7])
def test_a_number_of_parts_is_exact_and_near_equal(n: int) -> None:
    bounds = list(range(0, 1001, 10))
    cuts = plan_cuts(bounds, part_size=None, parts=n)
    edges = [0, *cuts, 1000]
    assert len(edges) - 1 == n
    assert set(cuts) <= set(bounds)
    assert max(b - a for a, b in pairwise(edges)) - min(b - a for a, b in pairwise(edges)) <= 20


def test_more_parts_than_places_to_cut_is_refused() -> None:
    with pytest.raises(ValueError, match="at most 3 parts"):
        plan_cuts([0, 10, 20, 30], part_size=None, parts=4)
    assert len(plan_cuts([0, 10, 20, 30], part_size=None, parts=3)) == 2


@pytest.mark.parametrize("kwargs", [{}, {"part_size": 500, "parts": 2}, {"parts": 1}, {"part_size": 0}])
def test_the_request_is_one_size_or_one_count(tmp_path: Path, kwargs: dict[str, int]) -> None:
    path = make(tmp_path)
    before = sha(path)
    with pytest.raises(ValueError, match=r"part_size|parts|either"):
        split_archive(path, **kwargs)
    assert sha(path) == before
    assert files(tmp_path) == ["x.jbr"]


# --- round trip ---


@pytest.mark.parametrize("request_", [{"parts": 2}, {"parts": 5}, {"part_size": 1600}, {"part_size": "2KiB"}])
def test_split_then_join_gives_the_same_bytes_and_a_split_archive_reads_as_one(
    tmp_path: Path, request_: dict[str, int | str]
) -> None:
    path = make(tmp_path)
    original, expected = path.read_bytes(), tensors(path)
    with Archive.open(path) as a:
        names, bounds = a.names(), a.boundaries()
    made = split_archive(path, **request_)  # type: ignore[arg-type]
    assert made[0] == path
    assert len(made) > 1
    assert files(tmp_path) == sorted(p.name for p in made)
    assert all(p.read_bytes()[: len(PART_MAGIC)] == PART_MAGIC for p in made)
    # the first part is what the archive is called, and it reads as the archive
    with Archive.open(path) as a:
        assert a.names() == names
        assert a.boundaries() == bounds
    assert tensors(path) == expected
    joined = join_archive(path)
    assert joined == path
    assert files(tmp_path) == ["x.jbr"]
    assert path.read_bytes() == original


def test_no_chunk_is_cut(tmp_path: Path) -> None:
    path = make(tmp_path)
    with Archive.open(path) as a:
        spans = [(c.offset, c.offset + c.length) for t in a.index.tensors for c in t.chunks]
    split_archive(path, parts=6)
    ranges = [(p.start, p.start + p.length) for p in parts.describe(path)]
    for lo, hi in spans:
        assert any(a <= lo and hi <= b for a, b in ranges), (lo, hi, ranges)


def test_the_cuts_are_the_same_every_time(tmp_path: Path) -> None:
    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    one, two = make(tmp_path / "one"), make(tmp_path / "two")
    split_archive(one, part_size=1600)
    split_archive(two, part_size=1600)
    names = files(one.parent)
    assert names == files(two.parent)
    assert [sha(one.parent / n) for n in names] == [sha(two.parent / n) for n in names]


def test_an_archive_that_fits_stays_a_single_file(tmp_path: Path) -> None:
    path = make(tmp_path)
    before = path.read_bytes()
    assert split_archive(path, part_size="1GiB") == [path]
    assert path.read_bytes() == before
    assert files(tmp_path) == ["x.jbr"]


def test_splitting_a_split_archive_or_joining_a_whole_one_is_refused(tmp_path: Path) -> None:
    path = make(tmp_path)
    with pytest.raises(ValueError, match="is not split"):
        join_archive(path)
    split_archive(path, parts=2)
    before = {n: sha(tmp_path / n) for n in files(tmp_path)}
    with pytest.raises(ValueError, match="already split"):
        split_archive(path, parts=3)
    assert {n: sha(tmp_path / n) for n in files(tmp_path)} == before


def test_a_part_that_is_not_the_first_is_not_an_archive(tmp_path: Path) -> None:
    path = make(tmp_path)
    split_archive(path, parts=3)
    with pytest.raises(ArchiveFormatError, match="is part 2 of 3 of a split archive; open its first part"):
        Archive.open(part_path(path, 2))


# --- damage ---


def three_parts(tmp_path: Path, name: str = "x.jbr", seed: int = 0) -> list[Path]:
    return split_archive(make(tmp_path, name, seed=seed), parts=3)


def test_a_missing_part_is_named(tmp_path: Path) -> None:
    for number in (2, 3):
        folder = tmp_path / str(number)
        folder.mkdir()
        made = three_parts(folder)
        made[number - 1].unlink()
        with pytest.raises(ArchiveFormatError, match=rf"part {number} of 3 is missing"):
            Archive.open(made[0])
        with pytest.raises(ArchiveFormatError, match="is missing"):
            join_archive(made[0])


def test_reordered_parts_are_refused(tmp_path: Path) -> None:
    made = three_parts(tmp_path)
    second, third = made[1], made[2]
    swap = tmp_path / "swap"
    second.rename(swap)
    third.rename(second)
    swap.rename(third)
    with pytest.raises(ArchiveFormatError, match="is part 3 of 3, not part 2"):
        Archive.open(made[0])
    with pytest.raises(ArchiveFormatError):
        join_archive(made[0])


def test_a_part_of_another_archive_is_refused(tmp_path: Path) -> None:
    (tmp_path / "mine").mkdir()
    (tmp_path / "theirs").mkdir()
    mine = three_parts(tmp_path / "mine", seed=0)
    theirs = three_parts(tmp_path / "theirs", seed=50)
    shutil.copy(theirs[1], mine[1])
    with pytest.raises(ArchiveFormatError, match="part of another archive"):
        Archive.open(mine[0])


@pytest.mark.parametrize("number", [1, 2, 3])
def test_a_truncated_or_extended_part_is_refused(tmp_path: Path, number: int) -> None:
    for cut in (1, 7, HEADER_SIZE - 1, HEADER_SIZE, HEADER_SIZE + 3):
        folder = tmp_path / f"cut{cut}"
        folder.mkdir()
        made = three_parts(folder)
        data = made[number - 1].read_bytes()
        made[number - 1].write_bytes(data[: len(data) - cut])
        with pytest.raises(ArchiveFormatError):
            Archive.open(made[0])
    folder = tmp_path / "longer"
    folder.mkdir()
    made = three_parts(folder)
    made[number - 1].write_bytes(made[number - 1].read_bytes() + b"\0")
    with pytest.raises(ArchiveFormatError, match="truncated or changed"):
        Archive.open(made[0])


def test_no_flipped_byte_goes_unnoticed(tmp_path: Path) -> None:
    # Every byte of every part is covered by a header CRC, the index CRC, a chunk CRC, or a magic that is compared.
    base = tmp_path / "base"
    base.mkdir()
    made = split_archive(make(base, chunk_size=64), parts=3)
    originals = [p.read_bytes() for p in made]
    for p, data in zip(made, originals, strict=True):
        for i in range(len(data)):
            p.write_bytes(data[:i] + bytes([data[i] ^ 0xFF]) + data[i + 1 :])
            with pytest.raises(JabaraError), Archive.open(made[0]) as a:
                a.verify()
        p.write_bytes(data)
    assert tensors(made[0])


def test_a_random_set_of_damaged_parts_never_crashes(tmp_path: Path) -> None:
    rng = random.Random(7)
    base = tmp_path / "base"
    base.mkdir()
    made = split_archive(make(base), parts=4)
    originals = [p.read_bytes() for p in made]
    for _ in range(80):
        for p, data in zip(made, originals, strict=True):
            p.write_bytes(data)
        victim = rng.randrange(len(made))
        damaged = bytearray(originals[victim])
        action = rng.choice(["flip", "cut", "grow", "zero", "drop"] if victim else ["flip", "cut", "grow", "zero"])
        if action == "flip":
            damaged[rng.randrange(len(damaged))] ^= 1 << rng.randrange(8)
        elif action == "cut":
            del damaged[rng.randrange(len(damaged)) :]
        elif action == "grow":
            damaged += bytes(rng.randrange(256) for _ in range(rng.randrange(1, 9)))
        elif action == "zero":
            damaged[:] = bytes(len(damaged))
        if action == "drop":
            made[victim].unlink()
        else:
            made[victim].write_bytes(damaged)
        with pytest.raises(JabaraError), Archive.open(made[0]) as a:
            a.verify()


def test_a_part_that_changes_after_it_was_opened_is_a_clean_error(tmp_path: Path) -> None:
    made = three_parts(tmp_path)
    with Archive.open(made[0]) as a:
        data = made[1].read_bytes()
        made[1].write_bytes(data[:HEADER_SIZE])
        with pytest.raises((ArchiveFormatError, JabaraError)):
            a.verify()


# --- writes ---


def test_the_first_part_is_replaced_last_and_a_failure_leaves_the_archive_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = make(tmp_path)
    before = path.read_bytes()
    renamed: list[str] = []
    real = os.replace

    def failing(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        renamed.append(Path(dst).name)
        if len(renamed) == 2:
            raise OSError("disk full")
        real(src, dst)

    monkeypatch.setattr(os, "replace", failing)
    with pytest.raises(OSError, match="disk full"):
        split_archive(path, parts=3)
    monkeypatch.setattr(os, "replace", real)
    assert renamed == ["x.jbr.002", "x.jbr.003"]  # the first part had not been reached
    assert files(tmp_path) == ["x.jbr"]
    assert path.read_bytes() == before


def test_the_renames_end_with_the_first_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = make(tmp_path)
    renamed: list[str] = []
    real = os.replace

    def logged(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        renamed.append(Path(dst).name)
        real(src, dst)

    monkeypatch.setattr(os, "replace", logged)
    split_archive(path, parts=3)
    assert renamed[-1] == "x.jbr"
    assert sorted(renamed[:-1]) == ["x.jbr.002", "x.jbr.003"]


def held_by_this_process(path: Path) -> bool:
    """Whether a descriptor of this process refers to the file at `path`. On POSIX a memory map keeps one too."""
    try:
        target = path.stat()
    except FileNotFoundError:
        return False
    for fd in Path("/dev/fd").iterdir():
        try:
            if os.path.samestat(os.fstat(int(fd.name)), target):
                return True
        except OSError:  # the descriptor that listed /dev/fd, closed by now
            continue
    return False


@pytest.fixture
def windows_renames(monkeypatch: pytest.MonkeyPatch) -> None:
    """A rename fails while this process holds either file open, as on Windows (`PermissionError: [WinError 5]`).
    POSIX allows it, so without this a rename over an archive that is still open passes unnoticed here."""
    if os.name != "posix":
        return  # Windows refuses by itself
    replace = os.replace

    def refusing(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        for p in (Path(src), Path(dst)):
            if held_by_this_process(p):
                raise PermissionError(errno.EACCES, "the file is open in this process", str(p))
        replace(src, dst)

    monkeypatch.setattr(os, "replace", refusing)


@pytest.mark.usefixtures("windows_renames")
def test_nothing_holds_an_archive_open_while_a_part_replaces_it(tmp_path: Path) -> None:
    path = make(tmp_path)
    whole = tensors(path)
    assert len(split_archive(path, parts=3)) == 3
    assert tensors(path) == whole
    join_archive(path)
    assert files(tmp_path) == ["x.jbr"]
    assert tensors(path) == whole
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    compress_file(src, keep=True, parts=3)
    compress_file(src, keep=True, parts=2)
    assert files(tmp_path) == ["model.safetensors", "model.safetensors.jbr", "model.safetensors.jbr.002", "x.jbr"]
    tensors(tmp_path / "model.safetensors.jbr")


@pytest.mark.usefixtures("windows_renames")
def test_splitting_an_archive_that_a_caller_holds_open_fails_and_keeps_it(tmp_path: Path) -> None:
    """Where an open file cannot be replaced (Windows), the split fails and the archive stays as it was."""
    path = make(tmp_path)
    before = state(tmp_path)
    with Archive.open(path), pytest.raises(PermissionError):
        split_archive(path, parts=3)
    assert state(tmp_path) == before
    tensors(path)


def test_a_file_in_the_way_of_a_part_is_not_overwritten(tmp_path: Path) -> None:
    path = make(tmp_path)
    (tmp_path / "x.jbr.002").write_bytes(b"mine")
    before = path.read_bytes()
    with pytest.raises(FileExistsError, match=r"x\.jbr\.002: already exists"):
        split_archive(path, parts=3)
    assert path.read_bytes() == before
    assert (tmp_path / "x.jbr.002").read_bytes() == b"mine"
    assert files(tmp_path) == ["x.jbr", "x.jbr.002"]


def test_no_temporary_file_is_left(tmp_path: Path) -> None:
    path = make(tmp_path)
    split_archive(path, parts=3)
    join_archive(path)
    assert files(tmp_path) == ["x.jbr"]


def test_join_fails_without_changing_anything_when_a_part_is_damaged(tmp_path: Path) -> None:
    made = three_parts(tmp_path)
    made[2].write_bytes(made[2].read_bytes()[:-1])
    before = {n: sha(tmp_path / n) for n in files(tmp_path)}
    with pytest.raises(ArchiveFormatError):
        join_archive(made[0])
    assert {n: sha(tmp_path / n) for n in files(tmp_path)} == before


# --- compress and decompress ---


def test_compress_writes_parts_that_restore_the_file(tmp_path: Path) -> None:
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    digest = sha(src)
    info = compress_file(src, keep=True, parts=3)
    out = tmp_path / "model.safetensors.jbr"
    assert info.path == str(out)
    assert files(tmp_path) == [
        "model.safetensors",
        "model.safetensors.jbr",
        "model.safetensors.jbr.002",
        "model.safetensors.jbr.003",
    ]
    with Archive.open(out) as a:
        a.verify()
    src.unlink()
    assert decompress_file(out, keep=True) == src
    assert sha(src) == digest
    assert len(files(tmp_path)) == 4
    src.unlink()
    decompress_file(out)
    assert files(tmp_path) == ["model.safetensors"]
    assert sha(src) == digest


def test_compress_with_a_size_that_fits_writes_one_file(tmp_path: Path) -> None:
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    compress_file(src, part_size="1GiB")
    assert files(tmp_path) == ["model.safetensors.jbr"]
    assert not parts.is_split(tmp_path / "model.safetensors.jbr")


def test_a_failed_layout_leaves_no_output_and_keeps_the_input(tmp_path: Path) -> None:
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    with pytest.raises(ValueError, match="does not fit in a part"):
        compress_file(src, part_size=200)
    with pytest.raises(ValueError, match="at most"):
        compress_file(src, parts=50)
    assert files(tmp_path) == ["model.safetensors"]


def test_compress_replaces_an_existing_split_archive_without_leaving_its_parts(tmp_path: Path) -> None:
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    compress_file(src, keep=True, parts=4)
    assert "model.safetensors.jbr.004" in files(tmp_path)
    compress_file(src, keep=True, parts=2)
    assert files(tmp_path) == ["model.safetensors", "model.safetensors.jbr", "model.safetensors.jbr.002"]
    compress_file(src, keep=True)
    assert files(tmp_path) == ["model.safetensors", "model.safetensors.jbr"]
    assert not parts.is_split(tmp_path / "model.safetensors.jbr")


def test_compress_dir_and_decompress_dir_all_or_nothing_with_parts(tmp_path: Path) -> None:
    write_safetensors_file(tmp_path / "model.safetensors")
    shutil.copy(tmp_path / "model.safetensors", tmp_path / "other.safetensors")
    digests = {n: sha(tmp_path / n) for n in ("model.safetensors", "other.safetensors")}
    infos = compress_dir(tmp_path, part_size="7500")
    assert [Path(i.path).name for i in infos] == ["model.safetensors.jbr", "other.safetensors.jbr"]
    assert all(parts.is_split(Path(i.path)) for i in infos)
    decompress_dir(tmp_path)
    assert files(tmp_path) == ["model.safetensors", "other.safetensors"]
    assert {n: sha(tmp_path / n) for n in files(tmp_path)} == digests


def test_a_directory_that_fails_deletes_the_parts_it_wrote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_safetensors_file(tmp_path / "a.safetensors")
    shutil.copy(tmp_path / "a.safetensors", tmp_path / "b.safetensors")
    real = _durable.replace
    calls = []

    def failing(tmp: str | os.PathLike[str], final: str | os.PathLike[str]) -> None:
        calls.append(final)
        if Path(final).name == "b.safetensors.jbr":
            raise OSError("boom")
        real(tmp, final)

    monkeypatch.setattr(_durable, "replace", failing)
    with pytest.raises(OSError, match="boom"):
        compress_dir(tmp_path, parts=2)
    assert files(tmp_path) == ["a.safetensors", "b.safetensors"]


def test_decompress_dir_that_fails_keeps_every_part(tmp_path: Path) -> None:
    write_safetensors_file(tmp_path / "a.safetensors")
    shutil.copy(tmp_path / "a.safetensors", tmp_path / "b.safetensors")
    compress_dir(tmp_path, parts=2)
    before = {n: sha(tmp_path / n) for n in files(tmp_path)}
    last = tmp_path / "b.safetensors.jbr.002"
    last.write_bytes(last.read_bytes()[:-1])
    with pytest.raises(ArchiveFormatError):
        decompress_dir(tmp_path)
    assert files(tmp_path) == sorted(before)


# --- delta archives ---


def delta_pair(tmp_path: Path) -> tuple[Path, Path, list[bytes]]:
    base = make(tmp_path, "base.jbr")
    with Archive.open(base) as b:
        new = [perturbed(make_record(n, b.meta(n).dtype, b.meta(n).shape, seed=i), 9) for i, n in enumerate(b.names())]
        write_archive(tmp_path / "next.jbr", new, assign=delta("xor-delta/1"), base=b, chunk_size=100)
    return base, tmp_path / "next.jbr", [bytes(r.data) for r in new]


def test_a_split_archive_is_a_base_and_has_a_base(tmp_path: Path) -> None:
    base, nxt, expected = delta_pair(tmp_path)
    split_archive(base, parts=3)
    with Archive.open(base) as b, Archive.open(nxt, base=b) as n:
        assert [n.read(name) for name in n.names()] == expected
    split_archive(nxt, parts=2)
    with Archive.open(base) as b, Archive.open(nxt, base=b) as n:
        n.verify()
        assert [n.read(name) for name in n.names()] == expected
    # the delta archive is still matched to its base by index CRC, and a wrong base is still refused
    other = make(tmp_path, "other.jbr", seed=70)
    with Archive.open(other) as o, pytest.raises(BaseMismatchError), Archive.open(nxt, base=o):
        pass
    join_archive(base)
    join_archive(nxt)
    with Archive.open(base) as b, Archive.open(nxt, base=b) as n:
        assert [n.read(name) for name in n.names()] == expected


@pytest.mark.parametrize("use", ["read", "verify", "read through a delta archive"])
def test_a_split_archive_opened_by_a_relative_path_reads_after_the_directory_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use: str
) -> None:
    # A training script opens an archive by a relative path and changes directory before it reads.
    (tmp_path / "run").mkdir()
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path)
    base, nxt, expected = delta_pair(Path("run"))
    whole = tensors(base)
    assert len(split_archive(base, parts=3)) == 3
    with Archive.open(base) as b, Archive.open(nxt, base=b) as n:
        monkeypatch.chdir("elsewhere")
        if use == "read":
            assert {name: b.read(name) for name in b.names()} == whole
        elif use == "verify":
            b.verify()
        else:
            assert [n.read(name) for name in n.names()] == expected
        assert b.path == os.fspath(base)


def test_a_damaged_part_of_an_archive_opened_by_a_relative_path_is_named_as_it_was_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path)
    made = split_archive(make(Path()), parts=3)
    with Archive.open(made[0]) as a:
        monkeypatch.chdir("elsewhere")
        second = tmp_path / made[1]
        second.write_bytes(second.read_bytes()[: HEADER_SIZE + 1])
        with pytest.raises(ArchiveFormatError, match=f"^{re.escape(os.fspath(made[1]))}: part is shorter"):
            a.verify()


def test_a_part_that_disappears_after_the_archive_was_opened_is_named_as_it_was_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    made = split_archive(make(Path()), parts=3)
    with Archive.open(made[0]) as a:
        (tmp_path / made[1]).unlink()
        with pytest.raises(ArchiveFormatError, match=f"^{re.escape(os.fspath(made[1]))}: part 2 of 3 is missing"):
            a.verify()


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX permission bits that apply to the caller"
)
def test_a_part_that_cannot_be_read_after_the_archive_was_opened_raises_the_system_error(tmp_path: Path) -> None:
    made = split_archive(make(tmp_path), parts=3)
    with Archive.open(made[0]) as a:
        made[1].chmod(0)
        try:
            with pytest.raises(PermissionError):
                a.verify()
        finally:
            made[1].chmod(0o644)


def test_a_split_base_is_not_replaced_while_something_needs_it(tmp_path: Path) -> None:
    first, second = tmp_path / "run" / "checkpoint-1", tmp_path / "run" / "checkpoint-2"
    first.mkdir(parents=True)
    second.mkdir()
    write_safetensors_file(first / "model.safetensors")
    shutil.copy(first / "model.safetensors", second / "model.safetensors")
    compress_dir(first, keep=True, parts=2)
    compress_dir(second, base=first, parts=2)
    before = {p.name: sha(p) for p in first.iterdir()}
    with pytest.raises(ValueError, match="is the base of"):
        compress_file(first / "model.safetensors", parts=3)
    assert {p.name: sha(p) for p in first.iterdir()} == before


def test_decompress_refuses_to_delete_a_split_base(tmp_path: Path, capsys: Capture) -> None:
    run_dir = tmp_path / "run"
    first, second = run_dir / "checkpoint-1", run_dir / "checkpoint-2"
    first.mkdir(parents=True)
    second.mkdir()
    write_safetensors_file(first / "model.safetensors")
    shutil.copy(first / "model.safetensors", second / "model.safetensors")
    compress_dir(first, parts=2)
    compress_dir(second, base=first, parts=2)
    before = {p.name: sha(p) for d in (first, second) for p in d.iterdir()}
    err = fails_in_one_line(capsys, "decompress", str(first))
    assert "are delta archives written against archives that this would delete" in err
    assert {p.name: sha(p) for d in (first, second) for p in d.iterdir()} == before
    run("decompress", str(second), "--base", str(first))
    run("decompress", str(first))
    assert files(first) == files(second) == ["model.safetensors"]


# --- the command line ---


def test_split_and_join_commands(tmp_path: Path, capsys: Capture) -> None:
    write_safetensors_file(tmp_path / "model.safetensors")
    run("compress", str(tmp_path / "model.safetensors"))
    archive = tmp_path / "model.safetensors.jbr"
    original = sha(archive)
    capsys.readouterr()
    run("split", str(archive), "--parts", "2")
    assert capsys.readouterr().out == f"{archive}: 2 parts\n"
    run("ls", str(archive))
    assert capsys.readouterr().out.startswith(f"{archive}: 4 tensors")
    run("verify", str(tmp_path))
    assert capsys.readouterr().out == f"ok {archive}\n"
    run("join", str(archive))
    assert capsys.readouterr().out == f"{archive}: joined 2 parts\n"
    assert sha(archive) == original
    run("split", str(archive), "--part-size", "1GiB")
    assert capsys.readouterr().out == f"{archive}: 1 part\n"
    assert sha(archive) == original


def test_a_directory_takes_the_archives_in_the_right_state(tmp_path: Path, capsys: Capture) -> None:
    write_safetensors_file(tmp_path / "a.safetensors")
    shutil.copy(tmp_path / "a.safetensors", tmp_path / "b.safetensors")
    run("compress", str(tmp_path))
    run("split", str(tmp_path / "a.safetensors.jbr"), "--parts", "2")
    capsys.readouterr()
    run("split", str(tmp_path), "--parts", "3")
    assert capsys.readouterr().out == (
        f"{tmp_path / 'a.safetensors.jbr'}: skipped, already split\n{tmp_path / 'b.safetensors.jbr'}: 3 parts\n"
    )
    run("join", str(tmp_path))
    assert capsys.readouterr().out == (
        f"{tmp_path / 'a.safetensors.jbr'}: joined 2 parts\n{tmp_path / 'b.safetensors.jbr'}: joined 3 parts\n"
    )
    run("join", str(tmp_path))
    assert capsys.readouterr().out.count("skipped, not split") == 2
    assert files(tmp_path) == ["a.safetensors.jbr", "b.safetensors.jbr"]


def test_a_named_archive_in_the_wrong_state_is_an_error(tmp_path: Path, capsys: Capture) -> None:
    write_safetensors_file(tmp_path / "model.safetensors")
    run("compress", str(tmp_path / "model.safetensors"))
    archive = str(tmp_path / "model.safetensors.jbr")
    assert fails_in_one_line(capsys, "join", archive).endswith("is not split\n")
    run("split", archive, "--parts", "2")
    assert "is already split; join it first" in fails_in_one_line(capsys, "split", archive, "--parts", "2")
    capsys.readouterr()


def test_a_damaged_set_is_one_line_and_status_1(tmp_path: Path, capsys: Capture) -> None:
    write_safetensors_file(tmp_path / "model.safetensors")
    run("compress", str(tmp_path / "model.safetensors"), "--parts", "3")
    (tmp_path / "model.safetensors.jbr.002").unlink()
    for command in ("verify", "ls", "decompress", "join"):
        assert "part 2 of 3 is missing" in fails_in_one_line(capsys, command, str(tmp_path / "model.safetensors.jbr"))
    assert "part 2 of 3 is missing" in fails_in_one_line(capsys, "verify", str(tmp_path))


@pytest.mark.parametrize(
    "argv",
    [
        ["split", "x.jbr"],
        ["split", "x.jbr", "--parts", "2", "--part-size", "1MB"],
        ["split", "x.jbr", "--parts", "1"],
        ["split", "x.jbr", "--parts", "0"],
        ["split", "x.jbr", "--part-size", "2G"],
        ["split", "x.jbr", "--part-size", "0"],
        ["compress", "x", "--parts", "1"],
        ["compress", "x", "--parts", "2", "--part-size", "1MB"],
        ["compress", "x", "--part-size", "big"],
        ["join", "x.jbr", "--parts", "2"],
    ],
)
def test_usage_errors_run_nothing(argv: list[str], capsys: Capture) -> None:
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        run(*argv)
    assert exc.value.code == 2
    assert capsys.readouterr().out == ""


def test_the_layout_comes_from_a_config_file_too(tmp_path: Path, capsys: Capture) -> None:
    write_safetensors_file(tmp_path / "model.safetensors")
    config = tmp_path / "c.toml"
    config.write_text('part-size = "7500"\n'.replace("-", "_"), encoding="utf-8")
    run("compress", str(tmp_path / "model.safetensors"), "--config", str(config))
    assert (tmp_path / "model.safetensors.jbr.002").exists()
    capsys.readouterr()
    config.write_text("parts = 1\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        run("compress", str(tmp_path / "model.safetensors"), "--config", str(config))
    assert exc.value.code == 2
    assert "needs 2 or more" in capsys.readouterr().err


def test_a_size_that_leaves_no_room_beside_the_header_is_refused() -> None:
    with pytest.raises(ValueError, match="no room beside its"):
        plan_cuts([0, 50, 100], part_size=HEADER_SIZE, parts=None)


def test_a_first_part_that_does_not_start_at_zero_is_refused(tmp_path: Path) -> None:
    import struct
    import zlib

    made = three_parts(tmp_path)
    data = bytearray(made[0].read_bytes())
    data[28:36] = struct.pack("<Q", 5)  # start; the header CRC is made again so that only this is wrong
    data[48:52] = struct.pack("<I", zlib.crc32(bytes(data[:48])))
    made[0].write_bytes(bytes(data))
    with pytest.raises(ArchiveFormatError, match="starts at byte 5, not 0"):
        Archive.open(made[0])


def test_join_stops_on_a_changed_byte_inside_a_part_and_changes_nothing(tmp_path: Path) -> None:
    made = three_parts(tmp_path)
    data = bytearray(made[1].read_bytes())
    data[HEADER_SIZE + 5] ^= 0xFF
    made[1].write_bytes(bytes(data))
    before = {n: sha(tmp_path / n) for n in files(tmp_path)}
    with pytest.raises(ArchiveFormatError, match="data checksum mismatch"):
        join_archive(made[0])
    assert {n: sha(tmp_path / n) for n in files(tmp_path)} == before


def test_join_checks_a_delta_archive_without_its_base(tmp_path: Path) -> None:
    _, nxt, _ = delta_pair(tmp_path)
    split_archive(nxt, parts=3)
    part = part_path(nxt, 2)
    data = bytearray(part.read_bytes())
    data[-1] ^= 1
    part.write_bytes(bytes(data))
    with pytest.raises(ArchiveFormatError, match="data checksum mismatch"):
        join_archive(nxt)


def other_file(tmp_path: Path) -> Path:
    import torch
    from safetensors.torch import save_file

    path = tmp_path / "model.safetensors"
    save_file({"w": torch.ones(64, 32), "b": torch.zeros(64), "s": torch.tensor(2.0)}, str(path))
    return path


@pytest.mark.parametrize("failing_call", [1, 2, 3])
def test_a_failed_rename_while_replacing_a_split_archive_leaves_the_old_one_readable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_call: int
) -> None:
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    compress_file(src, keep=True, parts=3)
    out = tmp_path / "model.safetensors.jbr"
    before = {n: sha(tmp_path / n) for n in files(tmp_path) if n != "model.safetensors"}
    expected = tensors(out)
    src.unlink()
    other_file(tmp_path)  # another file of the same name: the new archive differs from the old
    calls = []
    real = _durable.replace

    def failing(tmp: str | os.PathLike[str], final: str | os.PathLike[str]) -> None:
        calls.append(Path(final).name)
        if len(calls) == failing_call:
            raise OSError("disk full")
        real(tmp, final)

    monkeypatch.setattr(_durable, "replace", failing)
    with pytest.raises(OSError, match="disk full"):
        compress_file(src, keep=True, parts=3)
    monkeypatch.setattr(_durable, "replace", real)
    assert {n: sha(tmp_path / n) for n in files(tmp_path) if n != "model.safetensors"} == before
    assert tensors(out) == expected


def test_a_part_that_cannot_be_read_is_an_archive_error(tmp_path: Path) -> None:
    made = three_parts(tmp_path)
    made[1].unlink()
    made[1].mkdir()
    with pytest.raises(ArchiveFormatError, match="cannot read this part"):
        Archive.open(made[0])


def test_an_archive_of_exactly_the_size_stays_one_file(tmp_path: Path) -> None:
    path = make(tmp_path)
    size = path.stat().st_size
    before = path.read_bytes()
    assert split_archive(path, part_size=size) == [path]
    assert path.read_bytes() == before
    assert len(split_archive(path, part_size=size - 1)) == 2


def test_split_on_a_directory_reports_a_torn_first_part_as_an_error(tmp_path: Path, capsys: Capture) -> None:
    made = three_parts(tmp_path)
    made[0].write_bytes(made[0].read_bytes()[:-3])
    assert "truncated or changed" in fails_in_one_line(capsys, "split", str(tmp_path), "--parts", "2")


# --- linked archives ---

LINKS = ["symbolic", "hard"]


def link(target: Path, name: Path, kind: str) -> Path:
    if kind == "symbolic":
        name.symlink_to(target)
    else:
        os.link(target, name)
    return name


def disk(directory: Path) -> dict[str, tuple[bool, int, str]]:
    """Every name under `directory`: whether it is a symbolic link, the inode it reaches, and its data's SHA-256."""
    return {
        os.fspath(p.relative_to(directory)): (p.is_symlink(), p.stat().st_ino, sha(p))
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def linked_whole(tmp_path: Path, kind: str) -> Path:
    """An archive in one file reached by a link `snapshot/x.jbr`: to a blob in another directory for a symbolic
    link, or with a second name in that directory for a hard link."""
    (tmp_path / "blobs").mkdir()
    (tmp_path / "snapshot").mkdir()
    return link(make(tmp_path / "blobs"), tmp_path / "snapshot" / "x.jbr", kind)


def linked_parts(tmp_path: Path, kind: str, numbers: tuple[int, ...]) -> Path:
    """A split archive of three parts in `snapshot/`, where the parts `numbers` are links (symbolic, to a blob in
    another directory, or hard, with a second name there) and the others regular files. Returns the first part."""
    (blobs := tmp_path / "blobs").mkdir()
    (snapshot := tmp_path / "snapshot").mkdir()
    made = three_parts(blobs)
    for number, part in enumerate(made, start=1):
        name = snapshot / part.name
        if number in numbers:
            link(part, name, kind)
        else:
            part.replace(name)
    return snapshot / made[0].name


@pytest.mark.parametrize("kind", LINKS)
@pytest.mark.parametrize("request_", [{"parts": 3}, {"part_size": 1600}])
def test_split_refuses_a_linked_archive_and_changes_nothing(
    tmp_path: Path, kind: str, request_: dict[str, int]
) -> None:
    archive = linked_whole(tmp_path, kind)
    before = disk(tmp_path)
    reason = "a symbolic link" if kind == "symbolic" else "one of 2 hard links to its data"
    with pytest.raises(ValueError, match=f"^{re.escape(f'{archive}: is {reason}; split and join leave such a file')}"):
        split_archive(archive, **request_)
    assert disk(tmp_path) == before


@pytest.mark.parametrize("kind", LINKS)
@pytest.mark.parametrize("numbers", [(1,), (2,), (3,), (1, 3)], ids=["first", "second", "last", "first and last"])
def test_join_refuses_a_split_archive_with_a_linked_part_and_changes_nothing(
    tmp_path: Path, kind: str, numbers: tuple[int, ...]
) -> None:
    """A linked later part is refused as well: join deletes it, which would leave its target behind or keep its data
    under the other name, and the joined archive would duplicate the data."""
    first = linked_parts(tmp_path, kind, numbers)
    before = disk(tmp_path)
    named = part_path(first, numbers[0])
    with pytest.raises(ValueError, match=f"^{re.escape(f'{named}: is ')}.*; split and join leave such a file alone$"):
        join_archive(first)
    assert disk(tmp_path) == before
    tensors(first)


@pytest.mark.parametrize("kind", LINKS)
def test_split_and_join_commands_refuse_a_linked_archive_in_one_line(
    tmp_path: Path, kind: str, capsys: Capture
) -> None:
    archive = linked_whole(tmp_path, kind)
    before = disk(tmp_path)
    for layout in (["--parts", "2"], ["--part-size", "1600"]):
        err = fails_in_one_line(capsys, "split", str(archive), *layout)
        assert err.endswith("; split and join leave such a file alone\n")
    assert disk(tmp_path) == before
    (tmp_path / "parts").mkdir()
    first = linked_parts(tmp_path / "parts", kind, (2,))
    before = disk(tmp_path)
    err = fails_in_one_line(capsys, "join", str(first))
    assert err.startswith(f"jabara: {part_path(first, 2)}: is ")
    assert disk(tmp_path) == before


@pytest.mark.parametrize("kind", LINKS)
def test_split_and_join_on_a_directory_leave_a_linked_archive_alone_and_say_so(
    tmp_path: Path, kind: str, capsys: Capture
) -> None:
    """As `compress` on a directory of links beside regular files: one line for each link, the rest taken, exit 0."""
    archive = linked_whole(tmp_path, kind)
    other = make(archive.parent, "y.jbr", seed=5)
    left = disk(tmp_path / "blobs")
    run("split", str(archive.parent), "--parts", "2")
    out, err = capsys.readouterr()
    assert out == f"{other}: 2 parts\n"
    assert re.fullmatch(re.escape(f"jabara: {archive}: is ") + r".*; left alone\n", err)
    assert is_split_file(other)
    assert archive.is_symlink() == (kind == "symbolic")
    assert disk(tmp_path / "blobs") == left
    (tmp_path / "parts").mkdir()
    first = linked_parts(tmp_path / "parts", kind, (3,))
    other = split_archive(make(first.parent, "y.jbr", seed=5), parts=2)[0]
    before = {k: v for k, v in disk(tmp_path / "parts").items() if "y.jbr" not in k}
    run("join", str(first.parent))
    out, err = capsys.readouterr()
    assert out == f"{other}: joined 2 parts\n"
    assert re.fullmatch(re.escape(f"jabara: {part_path(first, 3)}: is ") + r".*; left alone\n", err)
    assert {k: v for k, v in disk(tmp_path / "parts").items() if "y.jbr" not in k} == before
    assert not is_split_file(other)


@pytest.mark.parametrize("kind", LINKS)
def test_split_and_join_on_a_directory_of_linked_archives_only_fail_and_change_nothing(
    tmp_path: Path, kind: str, capsys: Capture
) -> None:
    """As `compress` on a directory whose checkpoint files are all links: the lines, then an error, exit 1."""
    archive = linked_whole(tmp_path, kind)
    before = disk(tmp_path)
    err = fails(capsys, "split", str(archive.parent), "--parts", "2")
    assert re.fullmatch(
        re.escape(f"jabara: {archive}: is ")
        + r".*; left alone\n"
        + re.escape(f"jabara: {archive.parent}: no archives to split, only links to them, which split leaves alone\n"),
        err,
    )
    assert disk(tmp_path) == before
    (tmp_path / "parts").mkdir()
    first = linked_parts(tmp_path / "parts", kind, (2,))
    before = disk(tmp_path)
    err = fails(capsys, "join", str(first.parent))
    assert re.fullmatch(
        re.escape(f"jabara: {part_path(first, 2)}: is ")
        + r".*; left alone\n"
        + re.escape(f"jabara: {first.parent}: no archives to join, only links to them, which join leaves alone\n"),
        err,
    )
    assert disk(tmp_path) == before


@pytest.mark.parametrize("kind", LINKS)
def test_compress_and_decompress_keep_their_message_for_a_linked_file(tmp_path: Path, kind: str) -> None:
    archive = linked_whole(tmp_path, kind)
    reason = "a symbolic link" if kind == "symbolic" else "one of 2 hard links to its data"
    message = f"{archive}: is {reason}; compress and decompress leave such a file alone"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        decompress_file(archive)


@pytest.mark.parametrize("kind", LINKS)
def test_split_and_join_on_a_directory_skip_a_linked_archive_they_would_not_change_as_before(
    tmp_path: Path, kind: str, capsys: Capture
) -> None:
    """An archive that `split` or `join` would leave as it is gets its `skipped` line, links or not, and exit 0."""
    archive = linked_whole(tmp_path, kind)
    before = disk(tmp_path)
    run("join", str(archive.parent))
    assert capsys.readouterr() == (f"{archive}: skipped, not split\n", "")
    assert disk(tmp_path) == before
    (tmp_path / "parts").mkdir()
    first = linked_parts(tmp_path / "parts", kind, (1, 2, 3))
    before = disk(tmp_path)
    run("split", str(first.parent), "--parts", "2")
    assert capsys.readouterr() == (f"{first}: skipped, already split\n", "")
    assert disk(tmp_path) == before


@pytest.mark.parametrize("kind", LINKS)
def test_join_on_a_directory_names_the_first_linked_part_in_one_line(
    tmp_path: Path, kind: str, capsys: Capture
) -> None:
    first = linked_parts(tmp_path, kind, (2, 3))
    err = fails(capsys, "join", str(first.parent))
    assert re.fullmatch(
        re.escape(f"jabara: {part_path(first, 2)}: is ")
        + r".*; left alone\n"
        + re.escape(f"jabara: {first.parent}: no archives to join, only links to them, which join leaves alone\n"),
        err,
    )


def test_split_and_join_of_a_directory_or_a_dangling_link_raise_what_they_raised_before(tmp_path: Path) -> None:
    (directory := tmp_path / "d.jbr").mkdir()
    with pytest.raises(PermissionError if sys.platform == "win32" else IsADirectoryError):
        split_archive(directory, parts=2)
    with pytest.raises(ValueError, match=r"is not split$"):
        join_archive(directory)
    (dangling := tmp_path / "x.jbr").symlink_to(tmp_path / "gone.jbr")
    with pytest.raises(FileNotFoundError):
        split_archive(dangling, parts=2)
    with pytest.raises(FileNotFoundError):
        join_archive(dangling)
    assert dangling.is_symlink()


def is_split_file(path: Path) -> bool:
    return path.read_bytes()[: len(PART_MAGIC)] == PART_MAGIC


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX permission bits that apply to the caller"
)
def test_a_part_that_cannot_be_read_after_the_archive_was_opened_is_named_as_it_was_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    made = split_archive(make(Path()), parts=3)
    with Archive.open(made[0]) as a:
        made[1].chmod(0)
        try:
            with pytest.raises(PermissionError) as raised:
                a.verify()
        finally:
            made[1].chmod(0o644)
    assert raised.value.filename == os.fspath(made[1])
    assert str(raised.value) == f"[Errno {errno.EACCES}] {os.strerror(errno.EACCES)}: {os.fspath(made[1])!r}"


# --- a failure or an interrupt at every step ---


def with_fault(action: Callable[[], object], at: int | None, exc: BaseException) -> list[str]:
    """Run `action` and number the steps where it reaches the disk: opening a temporary file to write it, each fsync,
    and each rename, which is two steps, before and right after it renames. Step number `at` raises `exc` instead
    of going on. Returns the names of the steps reached, in order."""
    steps: list[str] = []

    def step(name: str) -> None:
        steps.append(re.sub(r"\.[0-9a-f]{8}\.tmp", ".<hex>.tmp", name))
        if len(steps) - 1 == at:
            raise exc

    fsync, replace, open_ = os.fsync, os.replace, Path.open

    def opened(self: Path, mode: str = "r", buffering: int = -1, encoding: str | None = None) -> object:
        if mode == "wb" and self.name.endswith(".tmp"):
            step(f"write {self.name}")
        return open_(self, mode, buffering, encoding)

    def synced(fd: int) -> None:
        step("fsync dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "fsync file")
        fsync(fd)

    def renamed(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        step(f"rename to {Path(dst).name}")
        replace(src, dst)
        step(f"renamed to {Path(dst).name}")

    with pytest.MonkeyPatch.context() as m:
        m.setattr(Path, "open", opened)
        m.setattr(os, "fsync", synced)
        m.setattr(os, "replace", renamed)
        action()
    return steps


def state(directory: Path) -> dict[str, str]:
    return {p.name: sha(p) for p in directory.iterdir()}


def split_in_three(directory: Path) -> tuple[Path, Callable[[], object]]:
    path = make(directory)
    return path, lambda: split_archive(path, parts=3)


def recompress(old: int, new: int | None) -> Callable[[Path], tuple[Path, Callable[[], object]]]:
    """Replace an archive split in `old` parts by an archive of other tensors in `new` parts, or in one file for None,
    as `compress` does."""

    def setup(directory: Path) -> tuple[Path, Callable[[], object]]:
        src = directory / "model.safetensors"
        write_safetensors_file(src)
        compress_file(src, keep=True, parts=old)
        src.unlink()
        other_file(directory)
        return directory / "model.safetensors.jbr", lambda: compress_file(src, keep=True, parts=new)

    return setup


@pytest.mark.parametrize(
    "exc", [OSError(errno.EIO, "Input/output error"), KeyboardInterrupt()], ids=["OSError", "Ctrl-C"]
)
@pytest.mark.parametrize(
    "setup",
    [split_in_three, recompress(3, 2), recompress(2, 4), recompress(3, None)],
    ids=["split into 3", "3 parts replaced by 2", "2 parts replaced by 4", "3 parts replaced by one file"],
)
def test_a_failure_at_any_step_leaves_the_old_archive_or_the_new_one(
    tmp_path: Path, setup: Callable[[Path], tuple[Path, Callable[[], object]]], exc: BaseException
) -> None:
    """Each step where the write reaches the disk fails in turn, with an I/O error and with Ctrl-C. Afterwards the
    directory holds exactly the files of the old archive or exactly those of the new one (no stray part, no `.tmp`
    file), the archive verifies, and from the old state a second run gives the new one."""
    (ref := tmp_path / "ref").mkdir()
    first, action = setup(ref)
    old = state(ref)
    steps = with_fault(action, None, exc)
    new = state(ref)
    tensors(first)
    assert old != new
    outcomes: dict[str, str] = {}
    for at, name in enumerate(steps):
        (directory := tmp_path / f"{at:02d}").mkdir()
        first, action = setup(directory)
        with pytest.raises(type(exc)):
            with_fault(action, at, exc)
        now = state(directory)
        if now == old:
            tensors(first)
            action()
            outcome = (
                "old, rerun gives new" if state(directory) == new else f"old, rerun gives {sorted(state(directory))}"
            )
        elif now == new:
            outcome = "new"
        else:
            outcome = f"neither: {sorted(now)}"
        outcomes[f"{at:02d} {name}"] = outcome
    assert {k: v for k, v in outcomes.items() if v not in ("old, rerun gives new", "new")} == {}
    assert set(outcomes.values()) == {"old, rerun gives new", "new"}


def test_a_rename_that_changes_the_inode_does_not_undo_a_finished_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Identity decides only when the renames were cut short. Where a rename gives a file another identity (here a
    stand-in derived from the name), replacing a split archive that ran to the end keeps the new archive."""
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    compress_file(src, keep=True, parts=3)
    src.unlink()
    other_file(tmp_path)
    monkeypatch.setattr(parts, "_identity", lambda path: (0, hash(os.fspath(path))) if path.exists() else None)
    compress_file(src, parts=2)
    assert files(tmp_path) == ["model.safetensors.jbr", "model.safetensors.jbr.002"]
    tensors(tmp_path / "model.safetensors.jbr")


def test_without_inode_numbers_a_failure_loses_neither_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a file system that reports no inode number, the cleanup after a failure cannot tell which first part is on
    disk, so it touches nothing: at every step, every file of the old archive or every file of the new one is still
    there, under some name."""
    real_stat = Path.stat

    def no_inode(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        st = real_stat(self, follow_symlinks=follow_symlinks)
        return os.stat_result((st.st_mode, 0, *st[2:]))

    monkeypatch.setattr(Path, "stat", no_inode)
    setup = recompress(3, 2)
    (ref := tmp_path / "ref").mkdir()
    _, action = setup(ref)
    old = set(state(ref).values())
    steps = with_fault(action, None, KeyboardInterrupt())
    new = set(state(ref).values())
    for at, name in enumerate(steps):
        (directory := tmp_path / f"{at:02d}").mkdir()
        _, action = setup(directory)
        with pytest.raises(KeyboardInterrupt):
            with_fault(action, at, KeyboardInterrupt())
        now = set(state(directory).values())
        assert old <= now or new <= now, name
