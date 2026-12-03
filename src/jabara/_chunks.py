"""Coding one tensor chunk by chunk: the pool tasks that encode, seal, decode and check its chunks."""

from __future__ import annotations

import zlib
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Protocol, TypeAlias

import numpy as np

from jabara._pool import K, _Alone, _Chunk, _map, _Task, _Workers
from jabara.codecs import Codec
from jabara.codecs.quant import to_float64
from jabara.errors import ChecksumError, MissingBaseError, MissingDependencyError
from jabara.types import TensorMeta

_DecodeItem = tuple[int, tuple[int, int], tuple[bytes, int, int]]  # chunk number, span, (payload, length, crc32)
_Decoded = bytes | bytearray | memoryview
_Seal = tuple[int, float]  # the CRC-32 a reader must produce, the largest absolute error


class _SpanReader(Protocol):
    """A base tensor decoded span by span, as the chunk functions read a reference."""

    def span(self, lo: int, n: int) -> memoryview: ...


# The reference of a delta tensor: the whole base tensor, or the base tensor decoded span by span; None without one.
_RefAll: TypeAlias = "memoryview | _SpanReader | None"


# A chunk of fewer bytes is coded on the calling thread while no chunk of the call is on the pool: below these sizes,
# the hand-off to a pool thread, and pool threads contending with the calling thread for the GIL, cost more than the
# work. Measured at 8 threads with the cheapest and the most expensive built-in codec per byte, inline stopped paying
# near 1 KiB for an encode (bytegroup-zstd/1 at level 22) and near 63 KiB for a decode (sub-delta/1).
_INLINE_ENCODE_BELOW = 512
_INLINE_DECODE_BELOW = 16 << 10


def _chunk_lengths(nbytes: int, chunk_size: int, itemsize: int) -> list[int]:
    step = max(itemsize, chunk_size // itemsize * itemsize)
    return [min(step, nbytes - start) for start in range(0, nbytes, step)]


def _checked_result(codec: Codec, out: object, where: str) -> bytes | bytearray | memoryview:
    """`out` if it is a decode result the container can take: `bytes`, a `bytearray`, or a memoryview that is
    one-dimensional, of format `B`, and contiguous. Anything else raises `TypeError` naming the codec: `len` of another
    view counts items, not bytes, and a strided view cannot be checksummed, so the length and CRC-32 checks would
    blame the archive for the codec's mistake. Nothing is copied.
    """
    if isinstance(out, (bytes, bytearray)):
        return out
    if isinstance(out, memoryview):
        if out.format == "B" and out.ndim == 1 and out.c_contiguous:
            return out
        shape = "contiguous" if out.c_contiguous else "not contiguous"
        problem = f"a memoryview of format {out.format!r} with {out.ndim} dimension(s), {shape}"
    else:
        problem = f"a {type(out).__qualname__}"
    raise TypeError(
        f"{where}: codec {codec.id} decode returned {problem}; it must return bytes, a bytearray, or a one-dimensional "
        "contiguous memoryview of format 'B'"
    )


def _max_abs_diff(a: memoryview, b: bytes | bytearray | memoryview, dtype: str) -> float:
    """The largest absolute difference. Equal items, and NaN against NaN, count 0; NaN against a number counts inf."""
    x, y = to_float64(a, dtype), to_float64(b, dtype)
    with np.errstate(invalid="ignore"):
        diff = np.abs(x - y)
    diff = np.where((x == y) | (np.isnan(x) & np.isnan(y)), 0.0, np.where(np.isnan(diff), np.inf, diff))
    return float(diff.max()) if diff.size else 0.0


def _spans(lengths: Sequence[int]) -> list[tuple[int, int]]:
    spans, pos = [], 0
    for n in lengths:
        spans.append((pos, n))
        pos += n
    return spans


def _ref(ref_all: _RefAll, lo: int, n: int) -> memoryview | None:
    """The reference of the bytes `lo` to `lo + n` of a tensor: a slice of the whole base tensor, or the base chunks
    that hold those bytes, decoded now on the calling thread."""
    if ref_all is None or isinstance(ref_all, memoryview):
        return ref_all[lo : lo + n] if ref_all is not None else None
    return ref_all.span(lo, n)


def _encode_one(codec: Codec, meta: TensorMeta, data: memoryview, ref_all: _RefAll, span: tuple[int, int]) -> bytes:
    lo, n = span
    return codec.encode(data[lo : lo + n], meta, _ref(ref_all, lo, n))


def _seal_one(
    codec: Codec,
    meta: TensorMeta,
    data: memoryview,
    ref_all: _RefAll,
    item: tuple[int, tuple[int, int], bytes],
) -> _Seal:
    i, (lo, n), payload = item
    chunk = data[lo : lo + n]
    if codec.lossless:
        return zlib.crc32(chunk), 0.0
    decoded = _checked_result(
        codec, codec.decode(memoryview(payload), meta, n, _ref(ref_all, lo, n)), f"tensor {meta.name!r} chunk {i}"
    )
    if len(decoded) != n:
        raise ValueError(
            f"tensor {meta.name!r} chunk {i}: codec {codec.id} decoded {len(decoded)} bytes, expected {n}"
        )
    return zlib.crc32(decoded), _max_abs_diff(chunk, decoded, meta.dtype)


def _decode_one(codec: Codec, meta: TensorMeta, ref_all: _RefAll, where: str, item: _DecodeItem) -> _Decoded:
    i, (lo, n), (payload, _, _) = item
    ref = _ref(ref_all, lo, n)  # outside the try: an error in the base chunk names the base
    try:
        out = codec.decode(memoryview(payload), meta, n, ref)
    except (MissingBaseError, RecursionError):  # running out of stack is not a damaged chunk (see _within_stack)
        raise
    except MissingDependencyError as e:  # the caller's setup, not a damaged archive
        raise MissingDependencyError(f"{where} chunk {i}: {e}") from e
    except Exception as e:
        raise ChecksumError(f"{where} chunk {i}: decode failed ({e})") from e
    return _checked_result(codec, out, f"{where} chunk {i}")  # outside the try: a codec bug is not corruption


def _check_one(where: str, item: _DecodeItem, out: _Decoded) -> _Decoded:
    i, (_, n), (_, _, crc) = item
    if len(out) != n or zlib.crc32(out) != crc:
        raise ChecksumError(f"{where} chunk {i}: checksum mismatch")
    return out


def seal_chunks(
    codec: Codec,
    meta: TensorMeta,
    data: memoryview,
    lengths: Sequence[int],
    payloads: Sequence[bytes],
    ref_all: _RefAll,
    pool: ThreadPoolExecutor | None,
) -> list[_Seal]:
    """Per chunk, the CRC-32 of the bytes a reader must produce and the largest absolute error (0.0 if lossless)."""
    items = list(zip(range(len(lengths)), _spans(lengths), payloads, strict=True))
    return _map(partial(_seal_one, codec, meta, data, ref_all), items, pool)


def _decode_items(chunks: Sequence[tuple[bytes, int, int]]) -> list[_DecodeItem]:
    return list(zip(range(len(chunks)), _spans([n for _, n, _ in chunks]), chunks, strict=True))


def _decode_threaded(
    threaded: Codec,
    meta: TensorMeta,
    chunks: Sequence[tuple[bytes, int, int]],
    ref_all: _RefAll,
    pool: ThreadPoolExecutor | None,
    where: str,
) -> list[_Decoded]:
    """Decode every chunk with the copy that has threads of its own, then check them all on the pool."""
    items = _decode_items(chunks)
    decoded = [_decode_one(threaded, meta, ref_all, where, item) for item in items]
    return _map(lambda pair: _check_one(where, *pair), list(zip(items, decoded, strict=True)), pool)


def _decode_and_check(codec: Codec, meta: TensorMeta, ref_all: _RefAll, where: str, item: _DecodeItem) -> _Decoded:
    return _check_one(where, item, _decode_one(codec, meta, ref_all, where, item))


def _encode_and_seal(
    codec: Codec, meta: TensorMeta, data: memoryview, ref_all: _RefAll, i: int, span: tuple[int, int]
) -> list[tuple[bytes, _Seal | Exception]]:
    lo, n = span
    chunk, ref = data[lo : lo + n], _ref(ref_all, lo, n)  # a base chunk is decoded once, for the encode and the check
    payload = codec.encode(chunk, meta, ref)
    try:
        return [(payload, _seal_one(codec, meta, chunk, ref, (i, (0, n), payload)))]
    except Exception as e:  # noqa: BLE001 - raised once every chunk of the tensor is encoded, as by seal_chunks
        return [(payload, e)]


def _encode_tasks(
    key: K,
    codec: Codec,
    meta: TensorMeta,
    data: memoryview,
    lengths: Sequence[int],
    ref_all: _RefAll,
    workers: _Workers,
) -> Iterator[_Task[K, bytes]]:
    """The tasks that encode the chunks of one tensor, one per chunk (`small` under `_INLINE_ENCODE_BELOW`), or one
    `_Alone` task for a codec with threads of its own (`_encode_threaded`). Each yields `bytes` per chunk.
    """
    threaded = workers.threaded(codec)
    if threaded is not None:
        if lengths:
            yield _Alone(key, partial(_encode_threaded, threaded, meta, data, lengths, ref_all))
        return
    for span in _spans(lengths):
        yield _Chunk(key, partial(_encode_chunk, codec, meta, data, ref_all, span), span[1] < _INLINE_ENCODE_BELOW)


def _encode_and_seal_tasks(
    key: K,
    codec: Codec,
    meta: TensorMeta,
    data: memoryview,
    lengths: Sequence[int],
    ref_all: _RefAll,
    workers: _Workers,
) -> Iterator[_Task[K, tuple[bytes, _Seal | Exception]]]:
    """The tasks of `_encode_tasks`, each yielding per chunk a `(payload, seal)` pair whose seal is the chunk's CRC-32
    and error from `seal_chunks`, or the exception that check raised.
    """
    threaded = workers.threaded(codec)
    if threaded is not None:
        if lengths:
            yield _Alone(
                key, partial(_encode_and_seal_threaded, codec, threaded, meta, data, lengths, ref_all, workers.pool)
            )
        return
    for i, span in enumerate(_spans(lengths)):
        run = partial(_encode_and_seal, codec, meta, data, ref_all, i, span)
        yield _Chunk(key, run, span[1] < _INLINE_ENCODE_BELOW)


def _encode_chunk(
    codec: Codec, meta: TensorMeta, data: memoryview, ref_all: _RefAll, span: tuple[int, int]
) -> list[bytes]:
    return [_encode_one(codec, meta, data, ref_all, span)]


def _encode_threaded(
    threaded: Codec, meta: TensorMeta, data: memoryview, lengths: Sequence[int], ref_all: _RefAll
) -> list[bytes]:
    """Encode the chunks of one tensor one after another with `threaded`, a copy of the codec with threads inside."""
    return [_encode_one(threaded, meta, data, ref_all, span) for span in _spans(lengths)]


def _encode_and_seal_threaded(
    codec: Codec,
    threaded: Codec,
    meta: TensorMeta,
    data: memoryview,
    lengths: Sequence[int],
    ref_all: _RefAll,
    pool: ThreadPoolExecutor | None,
) -> list[tuple[bytes, _Seal | Exception]]:
    """`_encode_threaded`, then `seal_chunks` on the payloads with the original `codec`."""
    payloads = _encode_threaded(threaded, meta, data, lengths, ref_all)
    return list(zip(payloads, seal_chunks(codec, meta, data, lengths, payloads, ref_all, pool), strict=True))


def _decode_tasks(
    key: K,
    codec: Codec,
    meta: TensorMeta,
    chunks: Iterable[tuple[bytes, int, int]],
    ref_all: _RefAll,
    workers: _Workers,
    where: str,
    *,
    alone: bool = False,
) -> Iterator[_Task[K, _Decoded]]:
    """The tasks that decode and check the `(payload, raw_length, crc32)` chunks of one tensor: one per chunk
    (`small` under `_INLINE_DECODE_BELOW`), taking each chunk from `chunks` only when its task is made, or one `_Alone`
    task for a codec with threads of its own (`_decode_threaded`). With `alone`, every task is `_Alone`: the chunks are
    decoded on the calling thread.
    """
    threaded = workers.threaded(codec)
    if threaded is not None:
        jobs = list(chunks)
        if jobs:
            yield _Alone(key, partial(_decode_threaded, threaded, meta, jobs, ref_all, workers.pool, where))
        return
    lo = 0
    for i, chunk in enumerate(chunks):
        n = chunk[1]
        task = partial(_decode_chunk, codec, meta, ref_all, where, (i, (lo, n), chunk))
        yield _Alone(key, task) if alone else _Chunk(key, task, n < _INLINE_DECODE_BELOW)
        lo += n


def _decode_chunk(codec: Codec, meta: TensorMeta, ref_all: _RefAll, where: str, item: _DecodeItem) -> list[_Decoded]:
    return [_decode_and_check(codec, meta, ref_all, where, item)]
