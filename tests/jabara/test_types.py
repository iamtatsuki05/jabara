import numpy as np
import pytest

from jabara.types import as_memoryview


@pytest.mark.parametrize(
    "data",
    [b"\x01\x02\x03\x04", bytearray(b"\x01\x02\x03\x04"), memoryview(b"\x01\x02\x03\x04")],
)
def test_as_memoryview_bytes_like(data: object) -> None:
    view = as_memoryview(data)  # type: ignore[arg-type]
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
