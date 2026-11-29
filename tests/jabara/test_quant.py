from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from jabara.assign import CodecChoice
from jabara.codecs import get_codec
from jabara.container import Archive, write_archive
from jabara.errors import LossyNotAllowedError, NonFiniteError, UnsupportedDtypeError
from jabara.types import TensorMeta, TensorRecord
from tests.jabara.conftest import Fixed, float_bytes

DTYPES = ["float16", "bfloat16", "float32", "float64"]
CODECS = ["quant8-linear/1", "quant8-log/1"]
# Smallest positive subnormal and largest finite value of each dtype.
TINY = {"float16": 2.0**-24, "bfloat16": 2.0**-133, "float32": 2.0**-149, "float64": 2.0**-1074}
HUGE = {
    "float16": 65504.0,
    "bfloat16": 3.3895313892515355e38,
    "float32": 3.4028234663852886e38,
    "float64": 1.7976931348623157e308,
}


def widen(raw: bytes, dtype: str) -> npt.NDArray[Any]:
    """Independent of the library: float64 values of little-endian float bytes."""
    if dtype == "bfloat16":
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").astype(np.float64)
    return np.frombuffer(raw, {"float16": "<f2", "float32": "<f4", "float64": "<f8"}[dtype]).astype(np.float64)


def sample(kind: str, dtype: str) -> bytes:
    rng = np.random.default_rng(3)
    tiny, huge = TINY[dtype], HUGE[dtype]
    if kind == "random":
        values = rng.standard_normal(1000) * 0.02
    elif kind == "constant":
        values = np.full(50, 0.3141)
    elif kind == "negative-zeros":
        values = np.full(50, -0.0)
    elif kind == "wide":  # wide range, both signs, with exact zeros
        values = rng.choice([-1.0, 1.0], 1000) * 10.0 ** rng.uniform(-4, 4, 1000)
        values[::50] = 0.0
    elif kind == "subnormal":  # 301 values of the subnormal grid need more than 256 codes
        values = np.array([k * tiny for k in range(0, 301, 3)] + [300 * tiny])
    elif kind == "few-subnormals":  # a range of 100 subnormal steps, less than one step per code
        values = np.array([0.0, 37 * tiny, 100 * tiny])
    elif kind == "near-max":
        values = np.array([0.0, huge / 7, huge / 3, huge / 2, huge * 0.9, huge])
    elif kind == "top":  # the largest values, closer together than the codes
        values = np.array([huge, huge * (1 - 2.0**-30), huge * (1 - 2.0**-12), -huge])
    elif kind == "tiny-to-huge":
        values = np.array([tiny, -tiny, 2 * tiny, 1.0, huge / 2, huge])
    else:  # "single"
        values = np.array([huge * 0.7])
    return float_bytes(dtype, values.tolist())  # narrower dtypes round the values to representable ones


def roundtrip(tmp_path: Path, codec_id: str, dtype: str, raw: bytes) -> tuple[bytes, float | None]:
    meta = TensorMeta(
        name="t", dtype=dtype, shape=(len(raw) // TensorMeta(name="x", dtype=dtype, shape=(1,)).itemsize,)
    )
    path = tmp_path / "q.jbr"
    # 256-byte chunks split the larger samples, so `recorded == err.max()` checks how chunk errors combine.
    write_archive(
        path, [TensorRecord(meta, raw)], assign=Fixed(CodecChoice(codec_id=codec_id)), allow_lossy=True, chunk_size=256
    )
    with Archive.open(path) as ar:
        return ar.read("t"), ar.index.tensors[0].max_abs_err


def bound(codec_id: str, dtype: str, x: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """What DESIGN.md guarantees: the code's own error, doubled for a dtype narrower than float64 (rounding back
    to the nearest value of a dtype that holds x), plus float64 evaluation error and one smallest subnormal."""
    narrow = 1.0 if dtype == "float64" else 2.0
    if codec_id == "quant8-linear/1":
        scale = x.max() / 255 - x.min() / 255  # (max - min) / 255 without overflowing at the largest values
        return np.full(x.shape, narrow * scale / 2 + 2.0**-48 * np.abs(x).max() + TINY[dtype])
    mags = np.abs(x[x != 0])
    step = (np.log(mags.max()) - np.log(mags.min())) / 254 if mags.size else 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        own = np.where(x == 0, 0.0, np.abs(x) * math.expm1(step / 2))
    total: npt.NDArray[Any] = narrow * own + 2.0**-40 * np.abs(x) + TINY[dtype]
    return total


def overflows_float64(codec_id: str, dtype: str, kind: str) -> bool:
    return codec_id == "quant8-linear/1" and dtype == "float64" and kind == "top"


KINDS = [
    "random",
    "constant",
    "negative-zeros",
    "wide",
    "subnormal",
    "few-subnormals",
    "near-max",
    "top",
    "tiny-to-huge",
    "single",
]


@pytest.mark.parametrize("codec_id", CODECS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("kind", KINDS)
def test_error_is_recorded_and_within_bound(tmp_path: Path, codec_id: str, dtype: str, kind: str) -> None:
    raw = sample(kind, dtype)
    if overflows_float64(codec_id, dtype, kind):  # max - min is past the largest float64: documented refusal
        with pytest.raises(NonFiniteError):
            roundtrip(tmp_path, codec_id, dtype, raw)
        return
    out, recorded = roundtrip(tmp_path, codec_id, dtype, raw)
    x, x_hat = widen(raw, dtype), widen(out, dtype)
    assert len(out) == len(raw)
    err = np.abs(x - x_hat)
    assert recorded == err.max()
    per = 256 // TensorMeta(name="x", dtype=dtype, shape=(1,)).itemsize  # the chunk size `roundtrip` writes
    for start in range(0, len(x), per):
        assert (err[start : start + per] <= bound(codec_id, dtype, x[start : start + per])).all()
    # No code wraps around and no reconstruction leaves the chunk's range (linear) or magnitude range (log).
    if codec_id == "quant8-linear/1":
        assert x_hat.min() >= x.min()
        assert x_hat.max() <= x.max()
    else:
        assert np.abs(x_hat).max() <= np.abs(x).max()
        assert (np.signbit(x_hat) == np.signbit(x)).all()
    if kind in ("constant", "negative-zeros", "single") or codec_id == "quant8-log/1":
        assert (x_hat[x == 0] == 0).all()
    if kind in ("constant", "negative-zeros", "single"):
        assert out == raw


@pytest.mark.parametrize("codec_id", CODECS)
def test_constant_chunk_decodes_closely(tmp_path: Path, codec_id: str) -> None:
    raw = float_bytes("float32", [0.5] * 20)
    out, recorded = roundtrip(tmp_path, codec_id, "float32", raw)
    assert recorded is not None
    assert recorded <= 1e-7
    if codec_id == "quant8-linear/1":
        assert out == raw


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    ("values", "zero_bits"),
    [
        ([0.0, -0.0, 0.0, -0.0], "-"),  # the minimum is zero and the chunk holds -0.0: every zero is -0.0
        ([-0.0, 0.0, 3.0, 0.0], "-"),
        ([0.0, 0.0, 3.0], "+"),  # no -0.0 in the chunk
        ([-1.0, -0.0, 0.0], "not -"),  # a negative minimum: a zero decodes to +0.0 or a nonzero value
        ([-1.0, -0.0, -0.0], "not -"),
        ([-3.0, -0.0, 0.0, 5.0], "not -"),
    ],
    ids=["zeros", "zero-min", "plus-zeros", "zero-max", "neg-zero-max", "both-signs"],
)
def test_linear_sign_of_zeros(tmp_path: Path, dtype: str, values: list[float], zero_bits: str) -> None:
    raw = float_bytes(dtype, values)
    x, x_hat = widen(raw, dtype), widen(roundtrip(tmp_path, "quant8-linear/1", dtype, raw)[0], dtype)
    negative_zero = (x_hat == 0) & np.signbit(x_hat)
    if zero_bits == "-":
        assert negative_zero[x == 0].all()
    elif zero_bits == "+":
        assert (x_hat[x == 0] == 0).all()
        assert not negative_zero.any()
    else:
        assert not negative_zero.any()


@pytest.mark.parametrize("codec_id", CODECS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_max_abs_err_is_the_largest_over_chunks(tmp_path: Path, codec_id: str, dtype: str) -> None:
    # Four chunks of different ranges: the largest error is in the second one, so keeping the first or the last
    # chunk's error, the smallest, or the sum gives a different number.
    per = 256 // TensorMeta(name="x", dtype=dtype, shape=(1,)).itemsize
    rng = np.random.default_rng(5)
    raw = float_bytes(dtype, np.concatenate([rng.standard_normal(per) * s for s in (1e-3, 10, 1, 1e-2)]).tolist())
    meta = TensorMeta(name="t", dtype=dtype, shape=(4 * per,))
    path = tmp_path / "q.jbr"
    write_archive(
        path, [TensorRecord(meta, raw)], assign=Fixed(CodecChoice(codec_id=codec_id)), allow_lossy=True, chunk_size=256
    )
    with Archive.open(path) as ar:
        out, entry = ar.read("t"), ar.index.tensors[0]
    assert len(entry.chunks) == 4
    per_chunk = np.abs(widen(raw, dtype) - widen(out, dtype)).reshape(4, per).max(axis=1)
    assert per_chunk.argmax() == 1
    assert (per_chunk[[0, 2, 3]] > 0).all()
    assert entry.max_abs_err == per_chunk.max()


@pytest.mark.parametrize(
    ("dtype", "values"),
    [(d, [-TINY[d], 0.0, 200 * TINY[d]]) for d in DTYPES] + [("float32", [-1.573017764168677e-30, 0.0])],
)
def test_linear_entry_rounded_to_zero_is_plus_zero(tmp_path: Path, dtype: str, values: list[float]) -> None:
    # The entry a zero picks lies just below zero; rounded to the dtype it is a zero, which must not be -0.0.
    raw = float_bytes(dtype, values)
    x_hat = widen(roundtrip(tmp_path, "quant8-linear/1", dtype, raw)[0], dtype)
    assert not ((x_hat == 0) & np.signbit(x_hat)).any()


def test_bfloat16_entries_are_rounded_once(tmp_path: Path) -> None:
    # lo = 0x3e5a, hi = 0x40b2: entry 85 is exactly the midpoint 1.99609375 between 0x3fff and 0x4000, and float64
    # evaluates lo + 85 * scale to 0x1.fefffffffffffp+0, one float64 step below it. Rounded once, the entry is 0x3fff,
    # the input itself. Rounded to float32 first, it lands on the midpoint and ties to even, 0x4000.
    raw = np.array([0x3E5A, 0x3FFF, 0x40B2], dtype="<u2").tobytes()
    assert roundtrip(tmp_path, "quant8-linear/1", "bfloat16", raw)[0] == raw


def test_log_keeps_signs_and_signed_zeros(tmp_path: Path) -> None:
    raw = float_bytes("float32", [-0.0, 0.0, -2.0, 2.0, -1e-3, 1e-3, 7.0])
    out, _ = roundtrip(tmp_path, "quant8-log/1", "float32", raw)
    assert (np.signbit(np.frombuffer(out, "<f4")) == np.signbit(np.frombuffer(raw, "<f4"))).all()


@pytest.mark.parametrize("codec_id", CODECS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_decoding_twice_is_identical(codec_id: str, dtype: str) -> None:
    raw = sample("wide", dtype)
    meta = TensorMeta(
        name="t", dtype=dtype, shape=(len(raw) // TensorMeta(name="x", dtype=dtype, shape=(1,)).itemsize,)
    )
    codec = get_codec(codec_id)
    payload = codec.encode(memoryview(raw), meta)
    assert codec.encode(memoryview(raw), meta) == payload
    first = codec.decode(memoryview(payload), meta, len(raw))
    assert get_codec(codec_id).decode(memoryview(payload), meta, len(raw)) == first


@pytest.mark.parametrize("codec_id", CODECS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_decoding_needs_no_libm_function(monkeypatch: pytest.MonkeyPatch, codec_id: str, dtype: str) -> None:
    # The stored CRC is of the decoded bytes, so decoding must give the same bytes on every CPU: no exp or log,
    # whose last bit differs between libm implementations.
    raw = sample("wide", dtype)
    meta = TensorMeta(
        name="t", dtype=dtype, shape=(len(raw) // TensorMeta(name="x", dtype=dtype, shape=(1,)).itemsize,)
    )
    codec = get_codec(codec_id)
    payload = codec.encode(memoryview(raw), meta)
    expected = codec.decode(memoryview(payload), meta, len(raw))

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("decode called a libm function")

    for name in ("exp", "exp2", "expm1", "log", "log2", "log1p", "power"):
        monkeypatch.setattr(np, name, forbidden)
    assert codec.decode(memoryview(payload), meta, len(raw)) == expected


@pytest.mark.parametrize("codec_id", CODECS)
def test_lossy_needs_opt_in(tmp_path: Path, codec_id: str) -> None:
    meta = TensorMeta(name="t", dtype="float32", shape=(4,))
    with pytest.raises(LossyNotAllowedError):
        write_archive(
            tmp_path / "q.jbr",
            [TensorRecord(meta, float_bytes("float32", [1, 2, 3, 4]))],
            assign=Fixed(CodecChoice(codec_id=codec_id)),
        )
    assert not get_codec(codec_id).lossless


@pytest.mark.parametrize("codec_id", CODECS)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("dtype", DTYPES)
def test_non_finite_input_raises(tmp_path: Path, codec_id: str, bad: float, dtype: str) -> None:
    meta = TensorMeta(name="t", dtype=dtype, shape=(3,))
    with pytest.raises(NonFiniteError):
        get_codec(codec_id).encode(memoryview(float_bytes(dtype, [1.0, bad, 2.0])), meta)


@pytest.mark.parametrize("codec_id", CODECS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mirror", [1.0, -1.0])
def test_error_is_finite_at_the_extremes(tmp_path: Path, codec_id: str, dtype: str, mirror: float) -> None:
    # The writer refuses a tensor whose max_abs_err is not finite, so finite input must give a finite error. Both
    # signs at the largest magnitude, except for float64 linear, where the far end is 2**969: max - 2**969 still
    # rounds to the largest float64, and 2**970 would overflow (see test_linear_range_overflow_raises).
    huge, tiny = HUGE[dtype], TINY[dtype]
    far = 2.0**969 if (codec_id, dtype) == ("quant8-linear/1", "float64") else huge
    values = [-far, -far / 3, -tiny, -0.0, 0.0, tiny, 1.0, huge / 3, huge]
    raw = float_bytes(dtype, [mirror * v for v in values])
    out, recorded = roundtrip(tmp_path, codec_id, dtype, raw)
    x, x_hat = widen(raw, dtype), widen(out, dtype)
    err = np.abs(x - x_hat)
    assert recorded is not None
    assert math.isfinite(recorded)
    assert recorded == err.max()
    assert (err <= bound(codec_id, dtype, x)).all()


def test_linear_range_overflow_raises() -> None:
    meta = TensorMeta(name="t", dtype="float64", shape=(2,))
    with pytest.raises(NonFiniteError):
        get_codec("quant8-linear/1").encode(memoryview(float_bytes("float64", [-1.7e308, 1.7e308])), meta)
    with pytest.raises(NonFiniteError):  # the largest float64 plus 2**970 rounds up past it
        get_codec("quant8-linear/1").encode(memoryview(float_bytes("float64", [-(2.0**970), HUGE["float64"]])), meta)


@pytest.mark.parametrize("codec_id", CODECS)
def test_non_float_dtype_is_rejected(codec_id: str) -> None:
    meta = TensorMeta(name="t", dtype="int32", shape=(2,))
    with pytest.raises(UnsupportedDtypeError):
        get_codec(codec_id).encode(memoryview(bytes(8)), meta)


@pytest.mark.parametrize("codec_id", CODECS)
def test_empty_and_single_item(tmp_path: Path, codec_id: str) -> None:
    assert roundtrip(tmp_path, codec_id, "float32", b"")[0] == b""
    for value in (3.5, -0.0):
        raw = float_bytes("float32", [value])
        assert roundtrip(tmp_path, codec_id, "float32", raw)[0] == raw


@pytest.mark.parametrize("codec_id", CODECS)
def test_quantized_is_smaller_than_raw(tmp_path: Path, codec_id: str) -> None:
    # 100k items: the table (at most 256 entries per chunk) is a fixed cost that a real chunk amortises.
    raw = float_bytes("float32", (np.random.default_rng(3).standard_normal(100_000) * 0.02).tolist())
    meta = TensorMeta(name="t", dtype="float32", shape=(100_000,))
    assert len(get_codec(codec_id).encode(memoryview(raw), meta)) < len(raw) // 3
