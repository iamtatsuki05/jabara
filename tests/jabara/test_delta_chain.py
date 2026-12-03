"""Chained deltas: each checkpoint of a parent is coded against the one before it (`--delta previous`)."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from itertools import pairwise
from pathlib import Path

import pytest

from jabara._bases import ParentScan
from jabara.container import MAX_CHAIN, Archive, write_archive
from jabara.errors import BaseMismatchError, JabaraError
from jabara.files import SUFFIX, checkpoint_dirs, compress_dir, decompress_dir, decompress_file
from jabara.types import TensorRecord
from tests.jabara.conftest import make_record
from tests.jabara.test_delta_archive import delta, perturbed
from tests.jabara.test_directory_base import checkpoint
from tests.jabara.test_parent_dirs import digests, fails, make, run, snapshot

Capture = pytest.CaptureFixture[str]
NAMES = ["checkpoint-1", "checkpoint-2", "checkpoint-10", "checkpoint-30"]
SHARD = f"model-00001-of-00004.safetensors{SUFFIX}"


@pytest.fixture
def chain(tmp_path: Path, capsys: Capture) -> Path:
    make(tmp_path / "run", NAMES)
    run(capsys, "compress", str(tmp_path / "run"), "--recursive", "--delta", "previous")
    return tmp_path / "run"


def refs(archive: Path) -> list[tuple[str, int]]:
    with Archive.open(archive) as a:
        return [(r.name, r.index_crc) for r in a.index.base_refs()]


def crc(archive: Path) -> int:
    with Archive.open(archive) as a:
        return a.index_crc


def test_an_archive_can_be_written_against_a_delta_archive_that_was_opened_with_its_base(tmp_path: Path) -> None:
    r0 = [make_record("a", "float32", (500,), seed=1), make_record("b", "bfloat16", (333,), seed=2)]
    r1 = [perturbed(r, 3) for r in r0]
    r2 = [perturbed(r, 4) for r in r1]
    write_archive(tmp_path / "0.jbr", r0, chunk_size=300)
    with Archive.open(tmp_path / "0.jbr") as a0:
        write_archive(tmp_path / "1.jbr", r1, assign=delta("xor-delta/1"), base=a0)
        with Archive.open(tmp_path / "1.jbr", base=a0) as a1:
            write_archive(tmp_path / "2.jbr", r2, assign=delta("xor-delta/1"), base=a1)
            with Archive.open(tmp_path / "2.jbr", base=a1) as a2:
                assert [x.base_refs()[0].index_crc for x in (a1.index, a2.index)] == [a0.index_crc, a1.index_crc]
                for r in r2:
                    assert a2.read(r.meta.name, threads=2) == bytes(r.data)
                a2.verify()


def test_a_delta_archive_opened_without_its_base_cannot_be_a_base(tmp_path: Path) -> None:
    r0 = [make_record("a", "float32", (64,), seed=1)]
    write_archive(tmp_path / "0.jbr", r0)
    with Archive.open(tmp_path / "0.jbr") as a0:
        write_archive(tmp_path / "1.jbr", [perturbed(r0[0], 2)], assign=delta("xor-delta/1"), base=a0)
    with Archive.open(tmp_path / "1.jbr") as bare, pytest.raises(BaseMismatchError, match=r"1\.jbr.*its own base"):
        write_archive(tmp_path / "2.jbr", [perturbed(r0[0], 3)], assign=delta("xor-delta/1"), base=bare)
    assert not (tmp_path / "2.jbr").exists()


def test_delta_previous_codes_each_checkpoint_against_the_one_before(chain: Path, capsys: Capture) -> None:
    dirs = [chain / n for n in NAMES]
    for earlier, later in pairwise(dirs):
        for a in later.glob(f"*{SUFFIX}"):
            assert refs(a) == [(a.name, crc(earlier / a.name))]
    assert not any(refs(a) for a in dirs[0].glob(f"*{SUFFIX}"))
    out = run(capsys, "verify", str(chain), "--recursive")
    assert len(out) == 20
    assert all(ln.startswith("ok ") for ln in out)


def test_delta_previous_round_trips_and_restores_the_last_checkpoint_first(tmp_path: Path, capsys: Capture) -> None:
    dirs = make(tmp_path / "run", NAMES)
    before = [digests(d) for d in dirs]
    run(capsys, "compress", str(tmp_path / "run"), "--recursive", "--delta", "previous")
    lines = run(capsys, "decompress", str(tmp_path / "run"), "--recursive")
    summaries = [ln.split(": ")[0] for ln in lines if " archives, " in ln]
    assert summaries == [str(d) for d in reversed(dirs)]
    assert [digests(d) for d in dirs] == before
    assert not list((tmp_path / "run").glob(f"*/*{SUFFIX}"))


def test_dry_run_names_the_previous_checkpoint(tmp_path: Path, capsys: Capture) -> None:
    dirs = make(tmp_path / "run", NAMES)
    lines = run(capsys, "compress", str(tmp_path / "run"), "--recursive", "--delta", "previous", "--dry-run")
    assert not any(", delta against" in ln for ln in lines if ln.startswith(f"{dirs[0]}: "))
    for earlier, later in pairwise(dirs):
        assert any(ln.startswith(f"{later}: ") and ln.endswith(f", delta against {earlier}") for ln in lines)
    assert not list((tmp_path / "run").glob(f"*/*{SUFFIX}"))


def test_a_checkpoint_added_later_is_coded_against_the_last_one(tmp_path: Path, capsys: Capture) -> None:
    run_dir = tmp_path / "run"
    make(run_dir, NAMES[:3])
    run(capsys, "compress", str(run_dir), "--recursive", "--delta", "previous")
    checkpoint(run_dir / NAMES[3], step=4, shard="40KB")
    run(capsys, "compress", str(run_dir), "--recursive", "--delta", "previous")
    last, before = run_dir / NAMES[3], run_dir / NAMES[2]
    for a in last.glob(f"*{SUFFIX}"):
        assert refs(a) == [(a.name, crc(before / a.name))]
    assert all(ln.startswith("ok ") for ln in run(capsys, "verify", str(run_dir), "--recursive"))


def test_a_broken_link_fails_every_archive_after_it_and_names_the_missing_one(chain: Path, capsys: Capture) -> None:
    (chain / NAMES[1] / SHARD).unlink()
    before = snapshot(chain)
    out, err = fails(capsys, "verify", str(chain), "--recursive")
    failed = [ln for ln in out if ln.startswith("FAILED ")]
    named = r"base model-00001-of-00004\.safetensors\.jbr \(index crc \d+\) is missing or changed"
    assert len(failed) == 2  # checkpoint-10 is written against the lost archive, checkpoint-30 against that one
    assert re.fullmatch(rf"FAILED {re.escape(str(chain / NAMES[2] / SHARD))}: {named}", failed[0])
    assert re.fullmatch(
        rf"FAILED {re.escape(str(chain / NAMES[3] / SHARD))}: {re.escape(str(chain / NAMES[2] / SHARD))}: {named}",
        failed[1],
    )
    assert err == "jabara: 2 of 19 archives failed\n"
    _, err = fails(capsys, "decompress", str(chain), "--recursive")
    assert "is missing or changed" in err
    assert len(err.splitlines()) == 1
    assert snapshot(chain) == before


def test_python_names_the_missing_archive_of_a_broken_chain(chain: Path) -> None:
    (chain / NAMES[1] / SHARD).unlink()
    with pytest.raises(BaseMismatchError, match=r"checkpoint-10.*model-00001-of-00004.*index crc"):
        decompress_file(chain / NAMES[3] / SHARD, keep=True, base=chain / NAMES[2])


def test_decompressing_an_archive_that_a_later_one_needs_is_refused(chain: Path, capsys: Capture) -> None:
    before = snapshot(chain)
    for n in NAMES[:3]:
        _, err = fails(capsys, "decompress", str(chain / n))
        assert "decompress those first, or pass --keep" in err
    _, err = fails(capsys, "decompress", str(chain / NAMES[1] / SHARD))
    assert "decompress those first, or pass --keep" in err
    assert snapshot(chain) == before


def test_the_last_checkpoint_decompresses_by_itself_with_its_previous_as_base(tmp_path: Path, capsys: Capture) -> None:
    dirs = make(tmp_path / "run", NAMES)
    before = digests(dirs[3])
    run(capsys, "compress", str(tmp_path / "run"), "--recursive", "--delta", "previous")
    run(capsys, "decompress", str(dirs[3]), "--base", str(dirs[2]))  # the rest of the chain is found beside it
    assert digests(dirs[3]) == before
    assert len(list(tmp_path.glob(f"run/*/*{SUFFIX}"))) == 15
    assert all(ln.startswith("ok ") for ln in run(capsys, "verify", str(tmp_path / "run"), "--recursive"))


def test_nothing_is_deleted_when_a_link_in_the_middle_is_damaged(chain: Path, capsys: Capture) -> None:
    damaged = chain / NAMES[1] / SHARD
    raw = bytearray(damaged.read_bytes())
    raw[len(raw) // 3] ^= 0xFF
    damaged.write_bytes(bytes(raw))
    before = snapshot(chain)
    _, err = fails(capsys, "decompress", str(chain), "--recursive")
    assert err.startswith("jabara: ")
    assert snapshot(chain) == before
    assert not any(p for p in chain.glob("*/*.safetensors"))


def test_restore_order_is_the_reverse_of_the_chain(chain: Path) -> None:
    scan = ParentScan(checkpoint_dirs(chain))
    assert scan.restore_order() == [chain / n for n in reversed(NAMES)]


def test_the_chain_of_an_archive_is_listed_oldest_last(chain: Path) -> None:
    scan = ParentScan(checkpoint_dirs(chain))
    found, missing = scan.chain(chain / NAMES[3] / SHARD)
    assert missing is None
    assert found == [chain / n / SHARD for n in (NAMES[2], NAMES[1], NAMES[0])]


def test_compress_dir_codes_against_a_directory_whose_archives_are_deltas(tmp_path: Path) -> None:
    dirs = make(tmp_path / "run", NAMES[:3])
    compress_dir(dirs[0])
    compress_dir(dirs[1], base=dirs[0])
    compress_dir(dirs[2], base=dirs[1])  # dirs[1] holds delta archives; their base is found beside it
    a = dirs[2] / SHARD
    assert refs(a) == [(a.name, crc(dirs[1] / a.name))]


def test_a_missing_link_is_named_when_compressing_against_a_delta_directory(tmp_path: Path) -> None:
    dirs = make(tmp_path / "run", NAMES[:3])
    compress_dir(dirs[0])
    compress_dir(dirs[1], base=dirs[0])
    (dirs[0] / SHARD).unlink()
    before = snapshot(tmp_path)
    with pytest.raises(JabaraError, match=r"checkpoint-2.*base model-00001-of-00004\S* \(index crc \d+\) is missing"):
        compress_dir(dirs[2], base=dirs[1])
    assert snapshot(tmp_path) == before


def test_decompress_dir_follows_a_chain_through_the_base_it_is_given(tmp_path: Path) -> None:
    dirs = make(tmp_path / "run", NAMES[:3])
    before = digests(dirs[2])
    compress_dir(dirs[0])
    compress_dir(dirs[1], base=dirs[0])
    compress_dir(dirs[2], base=dirs[1])
    decompress_dir(dirs[2], base=dirs[1])
    assert digests(dirs[2]) == before


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["compress", "x", "--delta", "previous"], "--delta needs --recursive"),
        (["compress", "x", "--recursive", "--delta", "previous", "--base", "y"], "do not combine it with --base"),
        (["compress", "x", "--recursive", "--delta", "chain"], "must be one of"),
    ],
)
def test_misused_flags_are_usage_errors(argv: list[str], message: str, capsys: Capture) -> None:
    _, err = fails(capsys, *argv, code=2)
    assert message in err


def test_a_first_checkpoint_that_holds_a_delta_archive_is_refused_for_previous_too(
    tmp_path: Path, capsys: Capture
) -> None:
    a, b = tmp_path / "run" / "checkpoint-1", tmp_path / "run" / "checkpoint-2"
    make(tmp_path / "run", ["checkpoint-1", "checkpoint-2"])
    compress_dir(b)
    compress_dir(a, base=b)
    before = snapshot(tmp_path)
    _, err = fails(capsys, "compress", str(tmp_path / "run"), "--recursive", "--delta", "previous")
    assert "is a delta archive" in err
    assert snapshot(tmp_path) == before


def test_a_chain_longer_than_the_limit_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Capture
) -> None:
    monkeypatch.setattr("jabara.container.MAX_CHAIN", 2)
    make(tmp_path / "run", NAMES)
    _, err = fails(capsys, "compress", str(tmp_path / "run"), "--recursive", "--delta", "previous")
    assert "chain of bases" in err
    assert not any(p.suffix == ".jbr" for p in (tmp_path / "run" / NAMES[3]).iterdir())


def link(path: Path, rec: TensorRecord, base: Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    """Write `rec` at `path` as a delta of `base`, past `MAX_CHAIN` as an earlier version could, on a thread of its
    own: its stack is shallower than the test's, so writing a link never runs out of stack before reading it does."""
    with monkeypatch.context() as m, ThreadPoolExecutor(1) as writer:
        m.setattr("jabara.container.MAX_CHAIN", sys.maxsize)
        writer.submit(write_archive, path, [rec], assign=delta("xor-delta/1"), base=base, threads=1).result()


def test_a_chain_longer_than_the_limit_that_was_written_before_still_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = make_record("w", "float32", (64,), seed=1)
    write_archive(tmp_path / "0.jbr", [rec])
    with ExitStack() as stack:
        chain = [stack.enter_context(Archive.open(tmp_path / "0.jbr"))]
        for i in range(1, MAX_CHAIN + 2):
            rec = perturbed(rec, i)
            link(tmp_path / f"{i}.jbr", rec, chain[-1], monkeypatch)
            chain.append(stack.enter_context(Archive.open(tmp_path / f"{i}.jbr", base=chain[-1])))
        for threads in (1, 2):
            assert chain[-1].read("w", threads=threads) == rec.data
            chain[-1].verify(threads=threads)
        for base in chain[-2:]:  # MAX_CHAIN archives behind it, and one more
            with pytest.raises(
                BaseMismatchError, match=f"archives behind it in its chain of bases, more than the {MAX_CHAIN} "
            ):
                write_archive(tmp_path / "next.jbr", [rec], assign=delta("xor-delta/1"), base=base)
        assert not (tmp_path / "next.jbr").exists()
        write_archive(tmp_path / "next.jbr", [rec], assign=delta("xor-delta/1"), base=chain[-3])


def test_a_chain_too_long_for_the_stack_is_named_on_read_and_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # How deep the stack goes depends on the Python build, so the length that exhausts it is found by growing a chain.
    rec = make_record("w", "float32", (64,), seed=1)
    path = tmp_path / "0.jbr"
    write_archive(path, [rec])
    with ExitStack() as stack:
        archive = stack.enter_context(Archive.open(path))
        for behind in range(sys.getrecursionlimit()):
            try:
                archive.read("w", threads=1)
            except BaseMismatchError:
                break
            rec = perturbed(rec, behind + 1)
            path = tmp_path / f"{behind + 1}.jbr"
            link(path, rec, archive, monkeypatch)
            archive = stack.enter_context(Archive.open(path, base=archive))
        else:
            pytest.fail("no chain was too long for the stack")
        message = (
            f"^{re.escape(str(path))}: the chain of {behind} archives behind it is too long to read at this depth of "
            f"the Python stack; Jabara writes chains of at most {MAX_CHAIN} archives behind one$"
        )
        for threads in (1, 2):
            for use in (partial(archive.read, "w", threads=threads), partial(archive.verify, threads=threads)):
                with pytest.raises(BaseMismatchError, match=message) as raised:
                    use()
                assert raised.value.__cause__ is None
                assert raised.value.__suppress_context__


def nested(depth: int, fn: Callable[[], object]) -> object:
    return fn() if depth == 0 else nested(depth - 1, fn)


@pytest.mark.parametrize("over_the_limit", [False, True])
def test_no_depth_of_the_callers_stack_makes_a_sound_chain_read_as_damaged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, over_the_limit: bool
) -> None:
    # Wherever the stack runs out, a decode must not report damage. Every depth the interpreter allows is tried, on a
    # short chain so that the sweep takes a few seconds; patching the limit below it stands for a long chain that an
    # earlier version wrote.
    rec = make_record("w", "float32", (64,), seed=1)
    write_archive(tmp_path / "0.jbr", [rec])
    with ExitStack() as stack:
        archive = stack.enter_context(Archive.open(tmp_path / "0.jbr"))
        for i in range(1, 9):
            rec = perturbed(rec, i)
            write_archive(tmp_path / f"{i}.jbr", [rec], assign=delta("xor-delta/1"), base=archive)
            archive = stack.enter_context(Archive.open(tmp_path / f"{i}.jbr", base=archive))
        if over_the_limit:
            monkeypatch.setattr("jabara.container.MAX_CHAIN", 4)
        outcomes = set()
        for threads in (1, 2):
            for use in (partial(archive.read, "w", threads=threads), partial(archive.verify, threads=threads)):
                for depth in range(sys.getrecursionlimit()):
                    try:
                        result = nested(depth, use)
                    except RecursionError:
                        outcomes.add("RecursionError")
                    except BaseMismatchError as e:
                        outcomes.add(str(e))
                    else:
                        outcomes.add("read" if result in (None, rec.data) else "wrong data")
    chain = (
        f"{tmp_path / '8.jbr'}: the chain of 8 archives behind it is too long to read at this depth of the Python "
        "stack; Jabara writes chains of at most 4 archives behind one"
    )
    assert outcomes == ({"read", "RecursionError", chain} if over_the_limit else {"read", "RecursionError"})


def test_a_recursion_error_of_the_callers_own_is_not_reported_as_a_chain(tmp_path: Path) -> None:
    rec = make_record("w", "float32", (64,), seed=1)
    write_archive(tmp_path / "0.jbr", [rec])

    def records() -> Iterator[TensorRecord]:
        raise RecursionError("the caller's own")
        yield rec

    with Archive.open(tmp_path / "0.jbr") as base, pytest.raises(RecursionError, match="the caller's own"):
        write_archive(tmp_path / "1.jbr", records(), assign=delta("xor-delta/1"), base=base)
