from pathlib import Path

import numpy as np
import pytest

from jabara.container import Archive, write_archive
from jabara.types import TensorMeta, TensorRecord, as_memoryview


@pytest.mark.parametrize(
    "data",
    [b"\x01\x02\x03\x04", bytearray(b"\x01\x02\x03\x04"), memoryview(b"\x01\x02\x03\x04")],
)
def test_as_memoryview_bytes_like(data: bytes | bytearray | memoryview) -> None:
    view = as_memoryview(data)
    assert view.format == "B"
    assert bytes(view) == b"\x01\x02\x03\x04"


def test_as_memoryview_multidimensional_memoryview_is_flat() -> None:
    view = as_memoryview(np.arange(6, dtype="<u2").reshape(2, 3).data)
    assert view.format == "B"
    assert view.ndim == 1
    assert bytes(view) == np.arange(6, dtype="<u2").tobytes()


def test_as_memoryview_ndarray_shares_memory() -> None:
    arr = np.arange(6, dtype="<f4").reshape(2, 3)
    view = as_memoryview(arr)
    assert view.format == "B"
    assert bytes(view) == arr.tobytes()
    arr[0, 0] = 7.0
    assert bytes(view) == arr.tobytes()


def test_as_memoryview_empty_inputs() -> None:
    assert bytes(as_memoryview(np.zeros((0, 3), dtype="<f4"))) == b""
    assert bytes(as_memoryview(b"")) == b""


def test_as_memoryview_rejects_non_contiguous_ndarray() -> None:
    with pytest.raises(ValueError, match="C-contiguous"):
        as_memoryview(np.arange(6, dtype="<f4").reshape(2, 3).T)


@pytest.mark.parametrize("dtype", [">f4", ">i8", ">u2"])
def test_a_big_endian_ndarray_is_refused_not_read_as_little_endian(tmp_path: Path, dtype: str) -> None:
    data = np.array([1, 2, 3], dtype=dtype)
    meta = TensorMeta(name="x", dtype=np.dtype(dtype).newbyteorder("<").name, shape=(3,))
    with pytest.raises(ValueError, match="little-endian"):
        write_archive(tmp_path / "x.jbr", [TensorRecord(meta, data)])
    assert not (tmp_path / "x.jbr").exists()


def test_a_big_endian_memoryview_is_refused_not_read_as_little_endian(tmp_path: Path) -> None:
    meta = TensorMeta(name="x", dtype="float32", shape=(3,))
    view = np.array([1, 2, 3], dtype=">f4").data
    assert view.format == ">f"  # a big-endian view, not plain bytes
    with pytest.raises(ValueError, match="little-endian"):
        write_archive(tmp_path / "x.jbr", [TensorRecord(meta, view)])
    assert not (tmp_path / "x.jbr").exists()


def test_the_refusal_of_a_mixed_byte_order_names_the_big_endian_field() -> None:
    data = np.zeros(2, dtype=[("a", "<f4"), ("b", ">f4")])
    with pytest.raises(ValueError, match="'>f4'"):
        as_memoryview(data)


def test_a_little_endian_and_a_byte_ndarray_are_taken(tmp_path: Path) -> None:
    records = [
        TensorRecord(TensorMeta(name="f", dtype="float32", shape=(3,)), np.array([1, 2, 3], dtype="<f4")),
        TensorRecord(TensorMeta(name="b", dtype="uint8", shape=(3,)), np.array([1, 2, 3], dtype="|u1")),
        TensorRecord(TensorMeta(name="n", dtype="int64", shape=(3,)), np.array([1, 2, 3], dtype="=i8")),
    ]
    write_archive(tmp_path / "x.jbr", records)
    with Archive.open(tmp_path / "x.jbr") as archive:
        assert np.frombuffer(archive.read("f"), "<f4").tolist() == [1.0, 2.0, 3.0]
        assert np.frombuffer(archive.read("n"), "<i8").tolist() == [1, 2, 3]
