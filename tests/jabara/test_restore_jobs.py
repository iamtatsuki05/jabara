"""`decompress --jobs N`: archives of a directory restored at the same time, with the results of one at a time."""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

import pytest

from jabara import files
from jabara.errors import ChecksumError, JabaraError
from jabara.files import SUFFIX, compress_dir, decompress_dir
from tests.jabara.test_directory_base import checkpoint
from tests.jabara.test_files import write_safetensors_file
from tests.jabara.test_parent_dirs import fails, make, run, snapshot

Capture = pytest.CaptureFixture[str]
JOBS = [1, 2, 8]


@pytest.fixture
def archived(tmp_path: Path) -> Path:
    """A checkpoint directory of several shards and an `optimizer.pt`, compressed."""
    directory = tmp_path / "ckpt"
    checkpoint(directory, step=1, shard="30KB")
    compress_dir(directory)
    assert len(list(directory.glob(f"*{SUFFIX}"))) >= 4
    return directory


def restored_with(
    source: Path, jobs: int, *, keep: bool = False, threads: int | None = None
) -> tuple[Path, list[Path]]:
    copy = source.with_name(f"{source.name}-{jobs}-{keep}-{threads}")
    shutil.copytree(source, copy)
    return copy, decompress_dir(copy, jobs=jobs, keep=keep, threads=threads)


@pytest.mark.parametrize("jobs", JOBS)
def test_every_restored_file_has_the_bytes_of_the_sequential_restore(archived: Path, jobs: int) -> None:
    one, listed_one = restored_with(archived, 1)
    many, listed_many = restored_with(archived, jobs, threads=4)
    assert [p.name for p in listed_many] == [p.name for p in listed_one]
    assert snapshot(many) == snapshot(one)
    assert not list(many.glob(f"*{SUFFIX}"))


@pytest.mark.parametrize("jobs", JOBS)
def test_keep_leaves_every_archive_beside_its_file(archived: Path, jobs: int) -> None:
    before = {k: v for k, v in snapshot(archived).items() if ".jbr" in k}
    copy, outs = restored_with(archived, jobs, keep=True)
    assert {k: v for k, v in snapshot(copy).items() if ".jbr" in k} == before
    assert all(p.exists() for p in outs)


@pytest.mark.parametrize("jobs", [2, 8])
def test_split_archives_are_restored_and_all_their_parts_deleted(tmp_path: Path, jobs: int) -> None:
    directory = tmp_path / "split"
    directory.mkdir()
    for name in ("a", "b", "c", "d"):
        write_safetensors_file(directory / f"{name}.safetensors")
    compress_dir(directory, part_size="7500")
    assert len(list(directory.iterdir())) > 4
    sequential = tmp_path / "sequential"
    shutil.copytree(directory, sequential)
    decompress_dir(sequential)
    decompress_dir(directory, jobs=jobs)
    assert snapshot(directory) == snapshot(sequential)
    assert sorted(p.name for p in directory.iterdir()) == [f"{n}.safetensors" for n in "abcd"]


@pytest.mark.parametrize("jobs", [2, 8])
@pytest.mark.parametrize("bad", [0, 2, -1])
def test_one_failing_archive_changes_nothing(archived: Path, jobs: int, bad: int) -> None:
    victim = sorted(archived.glob(f"*{SUFFIX}"))[bad]
    blob = bytearray(victim.read_bytes())
    blob[200] ^= 0xFF
    victim.write_bytes(blob)
    before = snapshot(archived)
    with pytest.raises(ChecksumError):
        decompress_dir(archived, jobs=jobs)
    assert snapshot(archived) == before


def test_the_error_is_the_one_of_the_first_failing_archive_in_name_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("a", "b", "c"):
        (tmp_path / f"{name}.safetensors{SUFFIX}").write_bytes(b"")

    def decompress_file(path: Path, **_: object) -> Path:
        if path.name.startswith("a"):
            time.sleep(0.3)  # the later archives fail first in time
        raise JabaraError(f"{path.name} failed")

    monkeypatch.setattr(files, "decompress_file", decompress_file)
    with pytest.raises(JabaraError, match=r"^a\.safetensors\.jbr failed$"):
        decompress_dir(tmp_path, jobs=3)


def test_archives_not_started_when_one_fails_are_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for i in range(6):
        (tmp_path / f"{i}.safetensors{SUFFIX}").write_bytes(b"")
    started: list[str] = []

    def decompress_file(path: Path, **_: object) -> Path:
        started.append(path.name)
        raise JabaraError("failed")

    monkeypatch.setattr(files, "decompress_file", decompress_file)
    with pytest.raises(JabaraError):
        decompress_dir(tmp_path, jobs=1)
    assert started == ["0.safetensors.jbr"]
    started.clear()
    with pytest.raises(JabaraError):
        decompress_dir(tmp_path, jobs=2)
    assert started[0] == "0.safetensors.jbr"
    assert len(started) < 6


def test_no_more_than_jobs_archives_run_at_once_and_the_threads_are_shared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for i in range(8):
        (tmp_path / f"{i}.safetensors{SUFFIX}").write_bytes(b"")
    lock = threading.Lock()
    running = peak = 0
    given: list[int | None] = []

    def decompress_file(path: Path, *, threads: int | None, **_: object) -> Path:
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
            given.append(threads)
        time.sleep(0.05)
        with lock:
            running -= 1
        return path.with_suffix("")

    monkeypatch.setattr(files, "decompress_file", decompress_file)
    for jobs, threads, per_archive in [
        (1, None, None),
        (1, 6, 6),
        (2, 8, 4),
        (3, 8, 2),
        (4, 3, 1),
        (8, 8, 1),
        (16, 8, 1),
    ]:
        running = peak = 0
        given.clear()
        decompress_dir(tmp_path, jobs=jobs, threads=threads, keep=True)
        assert (peak <= min(jobs, 8), set(given)) == (True, {per_archive})
    running = peak = 0
    decompress_dir(tmp_path, jobs=4, keep=True)
    assert peak == 4
    given.clear()
    for extra in tmp_path.glob("[4-7].*"):
        extra.unlink()
    decompress_dir(tmp_path, jobs=8, threads=8, keep=True)  # 4 archives: the threads are shared by 4, not by 8
    assert set(given) == {2}


@pytest.mark.parametrize("jobs", [0, -3])
def test_jobs_below_one_is_a_value_error_before_anything_is_touched(archived: Path, jobs: int) -> None:
    before = snapshot(archived)
    with pytest.raises(ValueError, match="jobs must be at least 1"):
        decompress_dir(archived, jobs=jobs)
    assert snapshot(archived) == before


@pytest.mark.parametrize("value", ["0", "-1", "two", "1.5"])
def test_jobs_below_one_is_a_usage_error(archived: Path, capsys: Capture, value: str) -> None:
    before = snapshot(archived)
    _, err = fails(capsys, "decompress", str(archived), "--jobs", value, code=2)
    assert "--jobs" in err
    assert snapshot(archived) == before


def test_the_cli_prints_the_same_lines_for_any_jobs(archived: Path, tmp_path: Path, capsys: Capture) -> None:
    runs = []
    for jobs in ("1", "4"):
        copy = tmp_path / f"cli-{jobs}"
        shutil.copytree(archived, copy)
        runs.append((run(capsys, "decompress", str(copy), "--jobs", jobs, "--threads", "4"), snapshot(copy)))
    (lines_one, bytes_one), (lines_four, bytes_four) = runs
    assert [ln.replace("cli-1", "cli-4") for ln in lines_one] == lines_four
    assert bytes_one == bytes_four


@pytest.mark.parametrize("mode", ["first", "previous"])
@pytest.mark.parametrize("jobs", ["2", "8"])
def test_delta_chains_restore_as_they_do_one_at_a_time(tmp_path: Path, capsys: Capture, mode: str, jobs: str) -> None:
    parent = tmp_path / "run"
    make(parent, ["checkpoint-1", "checkpoint-2", "checkpoint-3", "checkpoint-4"])
    run(capsys, "compress", str(parent), "--recursive", "--delta", mode)
    sequential = tmp_path / "sequential"
    shutil.copytree(parent, sequential)
    lines_one = run(capsys, "decompress", str(sequential), "--recursive")
    lines_many = run(capsys, "decompress", str(parent), "--recursive", "--jobs", jobs, "--threads", "4")
    assert [ln.replace("sequential", "run") for ln in lines_one] == lines_many
    assert snapshot(parent) == snapshot(sequential)
    assert not list(parent.rglob(f"*{SUFFIX}"))


def test_a_delta_directory_with_its_base_directory(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    checkpoint(old, step=1, shard="30KB")
    checkpoint(new, step=2, shard="30KB")
    compress_dir(old)
    compress_dir(new, base=old)
    shutil.copytree(new, tmp_path / "new-1")
    decompress_dir(tmp_path / "new-1", base=old, keep=True)
    decompress_dir(new, base=old, keep=True, jobs=4, threads=4)
    assert snapshot(new) == snapshot(tmp_path / "new-1")


def test_main_accepts_jobs_with_a_single_archive(archived: Path, capsys: Capture) -> None:
    one = min(archived.glob(f"*{SUFFIX}"))
    assert run(capsys, "decompress", str(one), "--jobs", "4", "--keep") == [str(one.with_suffix(""))]


def test_an_empty_directory_restores_nothing_for_any_jobs(tmp_path: Path) -> None:
    assert decompress_dir(tmp_path, jobs=4) == []
