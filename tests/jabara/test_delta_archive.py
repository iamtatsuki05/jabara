from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jabara.assign import Assigner, CodecChoice
from jabara.container import Archive, write_archive
from jabara.errors import BaseMismatchError, MissingBaseError
from jabara.types import TensorMeta, TensorRecord
from tests.jabara.conftest import make_record


class Fixed(Assigner):
    def __init__(self, choice: CodecChoice) -> None:
        self.choice = choice

    def choose(self, meta: TensorMeta) -> CodecChoice:
        return self.choice


def delta(codec_id: str) -> Fixed:
    return Fixed(CodecChoice(codec_id=codec_id, fallback=CodecChoice(codec_id="zstd/1")))


def perturbed(rec: TensorRecord, seed: int) -> TensorRecord:
    """A training step later: same tensor with a few items changed."""
    arr = np.frombuffer(bytes(rec.data), dtype=np.uint8).copy()
    idx = np.random.default_rng(seed).integers(0, len(arr), max(1, len(arr) // 50))
    arr[idx] ^= 0x5A
    return TensorRecord(rec.meta, arr.tobytes())


@pytest.mark.parametrize("codec_id", ["xor-delta/1", "sub-delta/1"])
def test_restore_equals_original(tmp_path: Path, codec_id: str) -> None:
    old = [make_record("a", "float32", (500,), seed=1), make_record("b", "bfloat16", (333,), seed=2)]
    new = [perturbed(r, 9) for r in old]
    write_archive(tmp_path / "base.jbr", old, chunk_size=300)
    with Archive.open(tmp_path / "base.jbr") as base:
        info = write_archive(tmp_path / "d.jbr", new, assign=delta(codec_id), base=base)
        with Archive.open(tmp_path / "d.jbr", base=base) as d:
            assert {t.codec for t in d.index.tensors} == {codec_id}
            assert d.index.base is not None
            for r in new:
                assert d.read(r.meta.name, threads=2) == bytes(r.data)
            d.verify()
        full = write_archive(tmp_path / "f.jbr", new)
    assert info.stored_bytes < full.stored_bytes


def test_wrong_base_is_rejected(tmp_path: Path) -> None:
    a = make_record("a", "float32", (64,), seed=1)
    write_archive(tmp_path / "base.jbr", [a])
    write_archive(tmp_path / "other.jbr", [make_record("a", "float32", (64,), seed=5)])
    with Archive.open(tmp_path / "base.jbr") as base:
        write_archive(tmp_path / "d.jbr", [perturbed(a, 2)], assign=delta("xor-delta/1"), base=base)
    with Archive.open(tmp_path / "other.jbr") as other, pytest.raises(BaseMismatchError):
        Archive.open(tmp_path / "d.jbr", base=other)


def test_tensor_absent_from_base_uses_fallback(tmp_path: Path) -> None:
    a = make_record("a", "float32", (64,), seed=1)
    z = make_record("z", "float32", (64,), seed=2)
    write_archive(tmp_path / "base.jbr", [a])
    with Archive.open(tmp_path / "base.jbr") as base:
        write_archive(tmp_path / "d.jbr", [perturbed(a, 3), z], assign=delta("sub-delta/1"), base=base)
        with Archive.open(tmp_path / "d.jbr", base=base) as d:
            assert [t.codec for t in d.index.tensors] == ["sub-delta/1", "zstd/1"]
            assert d.read("z") == bytes(z.data)


def test_base_tensor_with_another_role_is_the_reference(tmp_path: Path) -> None:
    # Role is a label for assigners and analysis, not part of the bytes, so it must not decide the match.
    old = make_record("a", "float32", (64,), seed=1, role="weight")
    new = TensorRecord(TensorMeta(name="a", dtype="float32", shape=(64,), role="other"), perturbed(old, 3).data)
    write_archive(tmp_path / "base.jbr", [old])
    with Archive.open(tmp_path / "base.jbr") as base:
        write_archive(tmp_path / "d.jbr", [new], assign=delta("xor-delta/1"), base=base)
        with Archive.open(tmp_path / "d.jbr", base=base) as d:
            assert d.index.tensors[0].codec == "xor-delta/1"
            assert d.read("a") == bytes(new.data)
            d.verify()


def test_opening_delta_archive_without_base_raises(tmp_path: Path) -> None:
    a = make_record("a", "float32", (64,), seed=1)
    write_archive(tmp_path / "base.jbr", [a])
    with Archive.open(tmp_path / "base.jbr") as base:
        write_archive(tmp_path / "d.jbr", [perturbed(a, 3)], assign=delta("xor-delta/1"), base=base)
    with Archive.open(tmp_path / "d.jbr") as d, pytest.raises(MissingBaseError):
        d.read("a")
    with Archive.open(tmp_path / "d.jbr") as d, pytest.raises(MissingBaseError):
        d.verify()
