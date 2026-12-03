"""`write_archive`, `compress_file` and `compress_dir` never replace an archive that their base archives need: a base,
any archive behind it, or any part of one that is split."""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from jabara.container import Archive, write_archive
from jabara.errors import ArchiveFormatError, BaseMismatchError
from jabara.files import compress_dir, compress_file, join_archive, open_bases, split_archive
from jabara.types import TensorMeta, TensorRecord
from tests.jabara.conftest import make_record
from tests.jabara.test_delta_archive import delta, perturbed

RECORDS = [make_record("a", "float32", (500,), seed=1), make_record("b", "bfloat16", (333,), seed=2)]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_rotating_two_files_refuses_to_write_over_the_base_of_the_base(tmp_path: Path) -> None:
    a, b = tmp_path / "a.jbr", tmp_path / "b.jbr"
    step1 = RECORDS
    step2 = [perturbed(r, 2) for r in step1]
    step3 = [perturbed(r, 3) for r in step2]
    write_archive(a, step1)
    with Archive.open(a) as base:
        write_archive(b, step2, assign=delta("xor-delta/1"), base=base)
    before = {p: digest(p) for p in (a, b)}
    with (
        Archive.open(a) as base_a,
        Archive.open(b, base=base_a) as base_b,
        pytest.raises(ValueError, match="would replace the base it needs"),
    ):
        write_archive(a, step3, assign=delta("xor-delta/1"), base=base_b)
    assert {p: digest(p) for p in (a, b)} == before
    with Archive.open(a) as base_a, Archive.open(b, base=base_a) as base_b:
        assert [base_b.read(r.meta.name) for r in step2] == [bytes(r.data) for r in step2]


def test_every_archive_of_a_longer_chain_is_refused(tmp_path: Path) -> None:
    paths = [tmp_path / f"{i}.jbr" for i in range(3)]
    steps = [RECORDS]
    for i in range(1, 3):
        steps.append([perturbed(r, i) for r in steps[-1]])
    write_archive(paths[0], steps[0])
    with Archive.open(paths[0]) as a0:
        write_archive(paths[1], steps[1], assign=delta("xor-delta/1"), base=a0)
        with Archive.open(paths[1], base=a0) as a1:
            write_archive(paths[2], steps[2], assign=delta("xor-delta/1"), base=a1)
            with Archive.open(paths[2], base=a1) as a2:
                before = [digest(p) for p in paths]
                for target in paths:
                    with pytest.raises(ValueError, match="would replace the base it needs"):
                        write_archive(target, RECORDS, base=a2)
                assert [digest(p) for p in paths] == before
                a2.verify()
                write_archive(tmp_path / "3.jbr", RECORDS, assign=delta("xor-delta/1"), base=a2)


def test_save_state_refuses_to_write_over_the_base_of_the_base(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from jabara.torch import load_state, save_state

    a, b = tmp_path / "a.jbr", tmp_path / "b.jbr"
    state = {"w": torch.arange(64, dtype=torch.float32)}
    save_state(state, a)
    with Archive.open(a) as base:
        save_state({"w": state["w"] + 1}, b, assign=delta("xor-delta/1"), base=base)
    with (
        Archive.open(a) as base_a,
        Archive.open(b, base=base_a) as base_b,
        pytest.raises(ValueError, match="would replace the base it needs"),
    ):
        save_state({"w": state["w"] + 2}, a, assign=delta("xor-delta/1"), base=base_b)
    with Archive.open(a) as base_a:
        restored = load_state(b, base=base_a)
    assert isinstance(restored, dict)
    assert torch.equal(restored["w"], state["w"] + 1)


def test_a_link_opened_without_its_own_base_is_refused_anywhere_in_the_chain(tmp_path: Path) -> None:
    paths = [tmp_path / f"{i}.jbr" for i in range(3)]
    steps = [RECORDS, [perturbed(r, 1) for r in RECORDS], [perturbed(r, 2) for r in RECORDS]]
    write_archive(paths[0], steps[0])
    with Archive.open(paths[0]) as a0:
        write_archive(paths[1], steps[1], assign=delta("xor-delta/1"), base=a0)
        with Archive.open(paths[1], base=a0) as a1:
            write_archive(paths[2], steps[2], assign=delta("xor-delta/1"), base=a1)
    before = [digest(p) for p in paths]
    # The default assigner decodes nothing through the base, so only the walk can stop this write.
    with (
        Archive.open(paths[1]) as a1_alone,
        Archive.open(paths[2], base=a1_alone) as a2,
        pytest.raises(BaseMismatchError, match=r"1\.jbr"),
    ):
        write_archive(paths[0], RECORDS, base=a2)
    assert [digest(p) for p in paths] == before


def shared_base_records(n: int) -> list[TensorRecord]:
    # "a" keeps its shape, so archive n refers to n - 1 for it; "b" changes shape every step, so only n - 2 matches.
    a = np.full(4, n, dtype="<f4")
    b = np.full(4 if n % 2 else 2, n, dtype="<f4")
    return [
        TensorRecord(TensorMeta(name="a", dtype="float32", shape=a.shape), a.tobytes()),
        TensorRecord(TensorMeta(name="b", dtype="float32", shape=b.shape), b.tobytes()),
    ]


def test_bases_that_share_a_base_are_walked_once(tmp_path: Path) -> None:
    # Archive n is a format 2 delta of n - 1 and n - 2. Walking every path through this graph takes about 1.6 ** 60
    # steps, so without remembering what it visited the check below would not finish.
    depth = 60
    paths = [tmp_path / f"{i}.jbr" for i in range(depth)]
    with contextlib.ExitStack() as stack:
        opened: list[Archive] = []
        for i, path in enumerate(paths):
            bases = opened[-2:][::-1] or None
            write_archive(path, shared_base_records(i), assign=delta("xor-delta/1"), base=bases, threads=1)
            opened.append(stack.enter_context(Archive.open(path, base=bases)))
        assert len(opened[-1].index.base_refs()) == 2
        with pytest.raises(ValueError, match="would replace the base it needs"):
            write_archive(paths[0], RECORDS, base=opened[-1])
        other = tmp_path / "other.jbr"
        write_archive(other, RECORDS)
        write_archive(other, shared_base_records(depth), base=opened[-1])
    with Archive.open(other) as archive:
        assert archive.read("b") == shared_base_records(depth)[1].data


def test_every_part_of_a_split_base_is_refused(tmp_path: Path) -> None:
    a0, a1 = tmp_path / "0.jbr", tmp_path / "1.jbr"
    write_archive(a0, RECORDS, chunk_size=100)
    parts = split_archive(a0, parts=3)
    with Archive.open(a0) as base:
        write_archive(a1, [perturbed(r, 1) for r in RECORDS], assign=delta("xor-delta/1"), base=base)
    before = {p: digest(p) for p in [*parts, a1]}
    with Archive.open(a0) as base, Archive.open(a1, base=base) as link:
        for target in parts:
            for bases in (base, link):
                with pytest.raises(ValueError, match="would replace the base it needs"):
                    write_archive(target, RECORDS, base=bases)
    assert {p: digest(p) for p in [*parts, a1]} == before
    with Archive.open(a0) as base, Archive.open(a1, base=base) as link:
        link.verify()


def test_every_part_of_a_split_base_opened_by_a_relative_path_is_refused_after_the_directory_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "run").mkdir()
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path)
    a0, a1 = Path("run", "0.jbr"), Path("run", "1.jbr")
    write_archive(a0, RECORDS, chunk_size=100)
    parts = [tmp_path / p for p in split_archive(a0, parts=3)]
    with Archive.open(a0) as base:
        write_archive(a1, [perturbed(r, 1) for r in RECORDS], assign=delta("xor-delta/1"), base=base)
    before = {p: digest(p) for p in [*parts, tmp_path / a1]}
    with Archive.open(a0) as base, Archive.open(a1, base=base) as link:
        monkeypatch.chdir("elsewhere")
        for target in parts:
            for bases in (base, link):
                with pytest.raises(ValueError, match="would replace the base it needs"):
                    write_archive(target, RECORDS, base=bases)
    assert {p: digest(p) for p in [*parts, tmp_path / a1]} == before


@pytest.mark.skipif(sys.platform == "win32", reason="Windows removes `..` from a path before it follows a link")
def test_a_split_base_opened_through_a_link_followed_by_dotdot_reads_and_its_parts_are_refused(tmp_path: Path) -> None:
    (tmp_path / "real" / "sub").mkdir(parents=True)
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "link").symlink_to(tmp_path / "real" / "sub", target_is_directory=True)
    a0 = tmp_path / "real" / "0.jbr"
    write_archive(a0, RECORDS, chunk_size=100)
    parts = split_archive(a0, parts=3)
    before = {p: digest(p) for p in parts}
    with Archive.open(tmp_path / "x" / "link" / ".." / "0.jbr") as base:  # the system resolves it to `real/0.jbr`
        base.verify()
        for target in parts:
            with pytest.raises(ValueError, match="would replace the base it needs"):
                write_archive(target, RECORDS, base=base)
    assert {p: digest(p) for p in parts} == before


def rename_open(directory: Path, to: Path) -> None:
    try:
        directory.rename(to)
    except PermissionError:
        if sys.platform != "win32":
            raise
        pytest.skip("Windows refuses to rename a directory while a file in it is open")


@pytest.mark.parametrize("cwd", ["inside", "outside"])
def test_every_part_of_a_split_base_is_refused_after_its_directory_is_renamed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cwd: str
) -> None:
    (tmp_path / "run").mkdir()
    monkeypatch.chdir(tmp_path / "run" if cwd == "inside" else tmp_path)
    given = Path("0.jbr") if cwd == "inside" else Path("run", "0.jbr")
    a1 = tmp_path / "1.jbr"
    write_archive(given, RECORDS, chunk_size=100)
    names = [p.name for p in split_archive(given, parts=3)]
    with Archive.open(given) as base:
        write_archive(a1, [perturbed(r, 1) for r in RECORDS], assign=delta("xor-delta/1"), base=base)
    parts = [tmp_path / "moved" / name for name in names]
    with Archive.open(given) as base, Archive.open(a1, base=base) as link:
        rename_open(tmp_path / "run", tmp_path / "moved")
        before = {p: digest(p) for p in [*parts, a1]}
        for target in parts:
            for bases in (base, link):
                with pytest.raises(ValueError, match="would replace the base it needs"):
                    write_archive(target, RECORDS, base=bases)
        # A read needs the parts where they were when the archive was opened.
        with pytest.raises(ArchiveFormatError, match=f"^{re.escape(os.fspath(given))}\\.002: "):
            link.verify()
    assert {p: digest(p) for p in [*parts, a1]} == before


def restore_from_a_copy(parts: list[Path]) -> None:
    copy = parts[1].with_name("copy")
    shutil.copy(parts[1], copy)
    copy.replace(parts[1])


def join_and_split_again(parts: list[Path]) -> None:
    try:
        join_archive(parts[0])
    except PermissionError:
        if sys.platform != "win32":
            raise
        pytest.skip("Windows refuses to replace a file that is open")
    split_archive(parts[0], parts=len(parts))


def replace_open(copy: Path, target: Path) -> None:
    try:
        copy.replace(target)
    except PermissionError:
        if sys.platform != "win32":
            raise
        pytest.skip("Windows refuses to replace a file that is open")


def test_a_base_replaced_under_its_name_while_it_is_open_is_refused(tmp_path: Path) -> None:
    # A copy restored over the base leaves the open base reading the old file; the copy is the base on disk.
    a0, a1, copy = tmp_path / "0.jbr", tmp_path / "1.jbr", tmp_path / "copy"
    write_archive(a0, RECORDS)
    with Archive.open(a0) as base:
        write_archive(a1, [perturbed(r, 1) for r in RECORDS], assign=delta("xor-delta/1"), base=base)
    with Archive.open(a0) as base, Archive.open(a1, base=base) as link:
        shutil.copy(a0, copy)
        replace_open(copy, a0)
        before = {p: digest(p) for p in (a0, a1)}
        for bases in (base, link):
            with pytest.raises(ValueError, match="would replace the base it needs"):
                write_archive(a0, RECORDS, base=bases)
    assert {p: digest(p) for p in (a0, a1)} == before
    with Archive.open(a0) as base, Archive.open(a1, base=base) as link:
        link.verify()


def test_a_base_opened_by_a_relative_path_and_replaced_after_a_change_of_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "run").mkdir()
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "run")
    a0, copy = tmp_path / "run" / "0.jbr", tmp_path / "run" / "copy"
    write_archive(a0, RECORDS)
    with Archive.open("0.jbr") as base:
        monkeypatch.chdir(tmp_path / "elsewhere")
        shutil.copy(a0, copy)
        replace_open(copy, a0)
        before = digest(a0)
        with pytest.raises(ValueError, match="would replace the base it needs"):
            write_archive(a0, RECORDS, base=base)
    assert digest(a0) == before


def restore_the_first_part_from_a_copy(parts: list[Path]) -> None:
    copy = parts[0].with_name("copy")
    shutil.copy(parts[0], copy)
    replace_open(copy, parts[0])


@pytest.mark.parametrize("replace", [restore_from_a_copy, restore_the_first_part_from_a_copy, join_and_split_again])
def test_a_part_replaced_under_its_name_while_the_base_is_open_is_refused(
    tmp_path: Path, replace: Callable[[list[Path]], None]
) -> None:
    a0, a1 = tmp_path / "0.jbr", tmp_path / "1.jbr"
    write_archive(a0, RECORDS, chunk_size=100)
    parts = split_archive(a0, parts=3)
    with Archive.open(a0) as base:
        write_archive(a1, [perturbed(r, 1) for r in RECORDS], assign=delta("xor-delta/1"), base=base)
    with Archive.open(a0) as base, Archive.open(a1, base=base) as link:
        replace(parts)
        before = {p: digest(p) for p in [*parts, a1]}
        for target in parts:
            for bases in (base, link):
                with pytest.raises(ValueError, match="would replace the base it needs"):
                    write_archive(target, RECORDS, base=bases)
    assert {p: digest(p) for p in [*parts, a1]} == before
    with Archive.open(a0) as base, Archive.open(a1, base=base) as link:
        link.verify()


def safetensors_step(path: Path, step: int) -> None:
    rng = np.random.default_rng(0)
    w, b = rng.standard_normal((64, 32), dtype=np.float32), rng.standard_normal(64, dtype=np.float32)
    save_file({"w": w + np.float32(step * 1e-3), "b": b}, str(path))


def run_with_a_delta_below(tmp_path: Path, names: Sequence[str]) -> tuple[Path, Path]:
    """`run` holds full archives of the files `names`, each beside its original, and `run/sub` holds a delta of the
    last of them, so `run`'s archive of that file is behind `run/sub` in the chain."""
    run = tmp_path / "run"
    (run / "sub").mkdir(parents=True)
    for name in names:
        safetensors_step(run / name, 0)
        compress_file(run / name, keep=True)
    safetensors_step(run / "sub" / names[-1], 1)
    compress_file(run / "sub" / names[-1], base=run)
    return run, run / "sub"


def tree(directory: Path) -> dict[str, str]:
    return {str(p.relative_to(directory)): digest(p) for p in sorted(directory.rglob("*")) if p.is_file()}


def test_compress_file_refuses_to_write_over_an_archive_behind_its_base(tmp_path: Path) -> None:
    run, sub = run_with_a_delta_below(tmp_path, ["model.safetensors"])
    before = tree(run)
    with pytest.raises(ValueError, match="would replace the base it needs"):
        compress_file(run / "model.safetensors", base=sub)
    assert tree(run) == before
    with open_bases(sub) as (archive,):
        archive.verify()


def test_compress_dir_refuses_before_it_replaces_any_archive(tmp_path: Path) -> None:
    # The first file in name order is no base, so only the check before the first file keeps its archive.
    run, sub = run_with_a_delta_below(tmp_path, ["a.safetensors", "model.safetensors"])
    before = tree(run)
    with pytest.raises(ValueError, match="would replace the base it needs"):
        compress_dir(run, base=sub)
    assert tree(run) == before
