from __future__ import annotations

import numpy as np
import pytest

from jabara.codecs import get_codec
from jabara.types import DTYPE_ITEMSIZE, TensorMeta
from tests.jabara.conftest import special_floats

PLAIN = ["raw/1", "zstd/1", "bytegroup-zstd/1"]


def payloads(dtype: str) -> dict[str, bytes]:
    size = DTYPE_ITEMSIZE[dtype]
    rng = np.random.default_rng(1)
    out = {
        "random": rng.integers(0, 256, 37 * size, dtype=np.uint8).tobytes(),
        "zeros": bytes(64 * size),
        "single": rng.integers(0, 256, size, dtype=np.uint8).tobytes(),
        "empty": b"",
        "ones": b"\xff" * (5 * size),
    }
    if dtype in ("float16", "bfloat16", "float32", "float64"):
        out["specials"] = special_floats(dtype)
    return out


def round_trip(codec_id: str, dtype: str, data: bytes) -> None:
    meta = TensorMeta(name="t", dtype=dtype, shape=(len(data) // DTYPE_ITEMSIZE[dtype],))
    codec = get_codec(codec_id)
    payload = codec.encode(memoryview(data), meta)
    assert codec.decode(memoryview(payload), meta, len(data)) == data


@pytest.mark.parametrize(
    ("codec_id", "dtype", "kind"),
    [(c, d, k) for c in PLAIN for d in DTYPE_ITEMSIZE for k in payloads(d)],
)
def test_plain_codecs_round_trip(codec_id: str, dtype: str, kind: str) -> None:
    round_trip(codec_id, dtype, payloads(dtype)[kind])


@pytest.mark.parametrize("codec_id", PLAIN)
@pytest.mark.parametrize("items", [1, 3, 7, 1001])
def test_odd_lengths(codec_id: str, items: int) -> None:
    data = np.random.default_rng(items).integers(0, 256, items * 4, dtype=np.uint8).tobytes()
    round_trip(codec_id, "float32", data)
