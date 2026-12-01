"""The container refuses a tensor whose dtype is not in the `dtypes` of the codec that would code it."""

from __future__ import annotations

from pathlib import Path

import pytest

from jabara.assign import CodecChoice
from jabara.codecs import Codec, registry
from jabara.container import Archive, write_archive
from jabara.errors import UnsupportedDtypeError
from jabara.types import TensorMeta, TensorRecord
from tests.jabara.conftest import Fixed
from tests.jabara.test_delta_archive import delta


class Float32Only(Codec):
    """Declares float32 only and, unlike the built-in codecs, never checks the dtype itself."""

    id = "test-float32-only/1"
    lossless = True
    dtypes = frozenset({"float32"})

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        return bytes(payload)


@pytest.fixture(autouse=True)
def float32_only(monkeypatch: pytest.MonkeyPatch) -> None:
    # Registered for these tests only: a registered codec is a default bench candidate in every later test, and
    # this one does not take the bfloat16 tensors there.
    monkeypatch.setitem(registry._CODECS, Float32Only.id, Float32Only)


def record(dtype: str, items: int) -> TensorRecord:
    meta = TensorMeta(name="t", dtype=dtype, shape=(items,))
    return TensorRecord(meta, bytes(meta.nbytes))


def test_a_codec_that_does_not_check_its_dtypes_is_never_handed_another(tmp_path: Path) -> None:
    assign = Fixed(CodecChoice(codec_id=Float32Only.id))
    with pytest.raises(UnsupportedDtypeError, match="'t'"):
        write_archive(tmp_path / "a.jbr", [record("int8", 4)], assign=assign)
    assert list(tmp_path.iterdir()) == []
    write_archive(tmp_path / "a.jbr", [record("float32", 4)], assign=assign)
    with Archive.open(tmp_path / "a.jbr") as archive:
        assert archive.read("t") == bytes(16)


@pytest.mark.parametrize("items", [0, 2])
@pytest.mark.parametrize("codec_id", ["quant8-linear/1", "zipnn/1", Float32Only.id])
def test_an_empty_tensor_is_refused_like_any_other(tmp_path: Path, codec_id: str, items: int) -> None:
    assign = Fixed(CodecChoice(codec_id=codec_id))
    with pytest.raises(UnsupportedDtypeError):
        write_archive(tmp_path / "a.jbr", [record("int8", items)], assign=assign, allow_lossy=True)
    assert list(tmp_path.iterdir()) == []


def test_only_the_codec_that_codes_the_tensor_must_take_its_dtype(tmp_path: Path) -> None:
    # sub-delta/1 has no unsigned integer for complex128. Without a base the fallback codes the tensor, and it does.
    write_archive(tmp_path / "a.jbr", [record("complex128", 2)], assign=delta("sub-delta/1"))
    with Archive.open(tmp_path / "a.jbr") as base:
        assert [s.codec for s in base.stats()] == ["zstd/1"]
        with pytest.raises(UnsupportedDtypeError):
            write_archive(tmp_path / "b.jbr", [record("complex128", 2)], assign=delta("sub-delta/1"), base=base)
    assert not (tmp_path / "b.jbr").exists()
