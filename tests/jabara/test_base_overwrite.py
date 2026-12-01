"""`write_archive` never replaces an archive that its base archives need: a base, or any archive behind it."""

from __future__ import annotations

import contextlib
import hashlib
from pathlib import Path

import numpy as np
import pytest

from jabara.container import Archive, write_archive
from jabara.errors import BaseMismatchError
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
