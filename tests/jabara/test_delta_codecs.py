from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

import tests.jabara.test_container  # noqa: F401  registers toy-nibble/1, a lossy codec
from jabara.codecs import get_codec
from jabara.errors import MissingBaseError, UnknownCodecError, UnsupportedDtypeError
from jabara.types import DTYPE_ITEMSIZE, TensorMeta
from tests.jabara.test_lossless_codecs import SLACK, payloads, traced_peak

DELTA = ["xor-delta/1", "sub-delta/1"]


def accepts(codec_id: str, dtype: str) -> bool:
    return not (codec_id == "sub-delta/1" and DTYPE_ITEMSIZE[dtype] > 8)


def round_trip(codec_id: str, dtype: str, data: bytes, ref: bytes) -> None:
    meta = TensorMeta(name="t", dtype=dtype, shape=(len(data) // DTYPE_ITEMSIZE[dtype],))
    codec = get_codec(codec_id)
    payload = codec.encode(memoryview(data), meta, memoryview(ref))
    assert codec.decode(memoryview(payload), meta, len(data), memoryview(ref)) == data


@pytest.mark.parametrize(
    ("codec_id", "dtype", "kind"),
    [(c, d, k) for c in DELTA for d in DTYPE_ITEMSIZE if accepts(c, d) for k in payloads(d)],
)
@pytest.mark.parametrize("ref_kind", ["same", "unrelated", "zeros"])
def test_delta_codecs_round_trip(codec_id: str, dtype: str, kind: str, ref_kind: str) -> None:
    data = payloads(dtype)[kind]
    ref = {
        "same": data,
        "unrelated": np.random.default_rng(7).integers(0, 256, len(data), dtype=np.uint8).tobytes(),
        "zeros": bytes(len(data)),
    }[ref_kind]
    round_trip(codec_id, dtype, data, ref)


@pytest.mark.parametrize("codec_id", DELTA)
@pytest.mark.parametrize("items", [1, 7, 1000, 4097])
def test_delta_odd_lengths(codec_id: str, items: int) -> None:
    rng = np.random.default_rng(items)
    data = rng.integers(0, 256, items * 4, dtype=np.uint8).tobytes()
    ref = rng.integers(0, 256, items * 4, dtype=np.uint8).tobytes()
    round_trip(codec_id, "float32", data, ref)


def test_delta_with_identical_ref_compresses_to_almost_nothing() -> None:
    data = np.random.default_rng(0).standard_normal(4096).astype("<f4").tobytes()
    meta = TensorMeta(name="t", dtype="float32", shape=(4096,))
    for codec_id in DELTA:
        payload = get_codec(codec_id).encode(memoryview(data), meta, memoryview(data))
        assert len(payload) < len(data) // 50


def test_sub_delta_wraps_around() -> None:
    meta = TensorMeta(name="t", dtype="uint8", shape=(2,))
    codec = get_codec("sub-delta/1", {"inner": "raw/1"})
    assert codec.encode(memoryview(b"\x01\xff"), meta, memoryview(b"\x02\x00")) == b"\xff\xff"


def test_sub_delta_rejects_16_byte_items() -> None:
    meta = TensorMeta(name="t", dtype="complex128", shape=(1,))
    with pytest.raises(UnsupportedDtypeError):
        get_codec("sub-delta/1").encode(memoryview(bytes(16)), meta, memoryview(bytes(16)))


@pytest.mark.parametrize("codec_id", DELTA)
def test_delta_needs_a_ref(codec_id: str) -> None:
    meta = TensorMeta(name="t", dtype="float32", shape=(1,))
    codec = get_codec(codec_id)
    assert codec.needs_ref
    assert codec.lossless
    with pytest.raises(MissingBaseError):
        codec.encode(memoryview(bytes(4)), meta)
    with pytest.raises(MissingBaseError):
        codec.decode(memoryview(b""), meta, 4)


@pytest.mark.parametrize("inner", ["xor-delta/1", "toy-nibble/1", "nope/1"])
def test_inner_must_be_lossless_and_ref_free(inner: str) -> None:
    with pytest.raises((ValueError, UnknownCodecError)):
        get_codec("xor-delta/1", {"inner": inner})


def test_bad_delta_params() -> None:
    with pytest.raises(ValidationError):
        get_codec("xor-delta/1", {"inner": 3})
    with pytest.raises(ValidationError):
        get_codec("sub-delta/1", {"unknown": 1})


def test_inner_params_reach_the_inner_codec() -> None:
    meta = TensorMeta(name="t", dtype="uint8", shape=(4096,))
    data = bytes(range(256)) * 16
    ref = bytes(4096)
    low = get_codec("xor-delta/1", {"inner": "zstd/1", "inner_params": {"level": 1}}).encode(
        memoryview(data), meta, memoryview(ref)
    )
    assert get_codec("zstd/1").decode(memoryview(low), meta, len(data)) == data


@pytest.mark.parametrize("codec_id", DELTA)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_delta_codecs_hold_one_difference_at_a_time(codec_id: str, dtype: str) -> None:
    # Encode: the difference and what the inner codec holds, no copy of the difference. Decode: the inner codec's
    # output and the restored chunk, no copy of the restored chunk. Bounds as in test_lossless_codecs.
    size = DTYPE_ITEMSIZE[dtype]
    rng = np.random.default_rng(9)
    data = rng.integers(0, 256, (1 << 20) * size, dtype=np.uint8).tobytes()
    ref = rng.integers(0, 256, len(data), dtype=np.uint8).tobytes()
    meta = TensorMeta(name="t", dtype=dtype, shape=(1 << 20,))
    codec = get_codec(codec_id)
    n, plane = len(data), len(data) // size
    payload, peak = traced_peak(lambda: codec.encode(memoryview(data), meta, memoryview(ref)))
    assert peak <= n + 2 * plane + 2 * len(payload) + SLACK
    out, peak = traced_peak(lambda: codec.decode(memoryview(payload), meta, n, memoryview(ref)))
    assert out == data
    assert peak <= 2 * n + 2 * plane + SLACK
