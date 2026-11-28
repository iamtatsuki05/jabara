"""The .jbr archive: writer and reader. See DESIGN.md, "Archive format, version 1"."""

from __future__ import annotations

import math
import os
import struct
import threading
import time
import zlib
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from types import TracebackType
from typing import Annotated, BinaryIO, Literal, TypeVar

import numpy as np
from pydantic import BaseModel, Field, JsonValue, NonNegativeInt, ValidationError, model_validator

from jabara import __version__, _durable
from jabara.assign import Assigner, CodecChoice, DefaultAssigner
from jabara.codecs import Codec, get_codec
from jabara.codecs.quant import to_float64
from jabara.errors import (
    ArchiveFormatError,
    BaseMismatchError,
    ChecksumError,
    LossyNotAllowedError,
    MissingBaseError,
)
from jabara.types import TensorMeta, TensorRecord, as_memoryview

#: The first 8 bytes of every archive.
MAGIC = b"JABARA\x00\x01"
#: The last 8 bytes of every archive.
MAGIC_END = b"\x01\x00ARABAJ"
FORMAT: Literal[1] = 1
_TRAILER = 8 + 4 + len(MAGIC_END)  # index length, index crc, end magic
#: The default `chunk_size` of `write_archive`, in bytes (16 MiB).
CHUNK_SIZE = 16 << 20
#: The largest raw chunk the format allows, in bytes (256 MiB).
MAX_CHUNK_SIZE = 256 << 20

T = TypeVar("T")
R = TypeVar("R")
_DecodeItem = tuple[int, tuple[int, int], tuple[bytes, int, int]]  # chunk number, span, (payload, length, crc32)


class ArchiveInfo(BaseModel, frozen=True, extra="forbid"):
    """What `write_archive` returns: the path, the raw and stored byte totals, and the elapsed seconds."""

    #: The path of the archive.
    path: str
    #: The tensor bytes before coding.
    raw_bytes: int
    #: The bytes of the encoded chunks, without the index.
    stored_bytes: int
    #: The wall-clock seconds the write took.
    elapsed_seconds: float


class TensorStats(BaseModel, frozen=True, extra="forbid"):
    """The codec and sizes of one tensor, read from the index. `max_abs_err` is None for a lossless tensor."""

    #: The tensor's name, dtype, shape, and role.
    meta: TensorMeta
    #: The id of the codec that coded the tensor.
    codec: str
    #: Whether the codec restores the tensor bit for bit.
    lossless: bool
    #: The largest absolute error a lossy codec recorded; `None` for a lossless tensor.
    max_abs_err: float | None
    #: The tensor bytes before coding.
    raw_bytes: int
    #: The bytes of the tensor's encoded chunks.
    stored_bytes: int


class ChunkEntry(BaseModel, frozen=True, extra="forbid"):
    """The index entry of one chunk: its offset, its stored length, its raw length (1 to `MAX_CHUNK_SIZE` bytes),
    and the CRC-32 of the bytes a reader must produce.
    """

    #: Where the chunk's stored bytes start in the file.
    offset: NonNegativeInt
    #: The number of stored bytes.
    length: NonNegativeInt
    #: The number of bytes the chunk restores to.
    raw_length: Annotated[int, Field(ge=1, le=MAX_CHUNK_SIZE)]
    #: The CRC-32 of the bytes a reader must produce.
    crc32: Annotated[int, Field(ge=0, le=0xFFFFFFFF)]


class TensorEntry(TensorMeta, frozen=True, extra="forbid"):
    """The index entry of one tensor: its metadata, the codec id and parameters, `lossless`, `max_abs_err`, and its
    chunks. Each chunk's raw length is a multiple of the item size, and together they are `nbytes`.
    """

    #: The id of the codec that coded the tensor.
    codec: str
    #: The codec's full parameters, defaults filled in.
    params: dict[str, JsonValue]
    #: Whether the codec restores the tensor bit for bit.
    lossless: bool
    #: The largest absolute error a lossy codec recorded; `None` for a lossless tensor.
    max_abs_err: float | None
    #: The tensor's chunks, in order.
    chunks: list[ChunkEntry]

    @model_validator(mode="after")
    def _chunks_cover_the_tensor(self) -> TensorEntry:
        if any(c.raw_length % self.itemsize for c in self.chunks):
            raise ValueError(f"tensor {self.name!r}: a chunk is not a whole number of {self.dtype} items")
        total = sum(c.raw_length for c in self.chunks)
        if total != self.nbytes:
            raise ValueError(f"tensor {self.name!r}: chunks hold {total} bytes, dtype and shape need {self.nbytes}")
        return self


class BaseRef(BaseModel, frozen=True, extra="forbid"):
    """Names the base archive of a delta archive by file name and index CRC-32."""

    #: The file name of the base archive.
    name: str
    #: The CRC-32 of the base archive's index.
    index_crc: int


class ArchiveIndex(BaseModel, frozen=True, extra="forbid", ser_json_inf_nan="constants"):
    """The JSON index at the end of an archive. `model_json_schema()` is the schema of the format."""

    #: The format version, always 1.
    format: Literal[1]
    #: The name and version of the library that wrote the archive.
    writer: str
    #: One entry per tensor.
    tensors: list[TensorEntry]
    #: The nested structure that `save_state` saved; JSON the container does not read.
    skeleton: JsonValue
    #: Where the tensors came from, as an object with a `kind`; JSON the container does not read.
    source: JsonValue
    #: The base archive that delta-coded tensors refer to; `None` when no tensor is delta-coded.
    base: BaseRef | None

    @model_validator(mode="after")
    def _names_are_unique(self) -> ArchiveIndex:
        seen: set[str] = set()
        for t in self.tensors:
            if t.name in seen:
                raise ValueError(f"duplicate tensor name {t.name!r}")
            seen.add(t.name)
        return self


def _thread_count(threads: int | None) -> int:
    if threads is None:
        return min(8, os.cpu_count() or 1)
    if threads < 1:
        raise ValueError(f"threads must be at least 1, got {threads}")
    return threads


def _map(fn: Callable[[T], R], items: Sequence[T], pool: ThreadPoolExecutor | None) -> list[R]:
    if pool is None or len(items) < 2:
        return [fn(item) for item in items]
    return list(pool.map(fn, items))


def _threads_inside(codec: Codec, pool: ThreadPoolExecutor | None) -> tuple[Codec, ThreadPoolExecutor | None]:
    """A codec with threads of its own gets the pool's thread budget and codes the chunks one after another."""
    threaded = codec.with_threads(pool._max_workers) if pool is not None else None
    if threaded is None:
        return codec, pool
    # The index records the original's id and params, and a reader at threads=1 decodes with the original.
    if type(threaded) is not type(codec) or threaded.id != codec.id or threaded.params != codec.params:
        raise TypeError(
            f"codec {codec.id}: with_threads must return a copy of the same class with the same id and params, "
            f"got {type(threaded).__qualname__} {threaded.id} with params {threaded.params!r}"
        )
    return threaded, None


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


def encode_chunks(
    codec: Codec,
    meta: TensorMeta,
    data: memoryview,
    lengths: Sequence[int],
    ref_all: memoryview | None,
    pool: ThreadPoolExecutor | None,
) -> list[bytes]:
    """Encode each chunk of one tensor with `codec`; `ref_all` is the whole base tensor, if the codec needs one."""
    codec, pool = _threads_inside(codec, pool)

    def encode(span: tuple[int, int]) -> bytes:
        lo, n = span
        return codec.encode(data[lo : lo + n], meta, ref_all[lo : lo + n] if ref_all is not None else None)

    return _map(encode, _spans(lengths), pool)


def seal_chunks(
    codec: Codec,
    meta: TensorMeta,
    data: memoryview,
    lengths: Sequence[int],
    payloads: Sequence[bytes],
    ref_all: memoryview | None,
    pool: ThreadPoolExecutor | None,
) -> list[tuple[int, float]]:
    """Per chunk, the CRC-32 of the bytes a reader must produce and the largest absolute error (0.0 if lossless)."""

    def seal(item: tuple[int, tuple[int, int], bytes]) -> tuple[int, float]:
        i, (lo, n), payload = item
        chunk = data[lo : lo + n]
        if codec.lossless:
            return zlib.crc32(chunk), 0.0
        decoded = _checked_result(
            codec,
            codec.decode(memoryview(payload), meta, n, ref_all[lo : lo + n] if ref_all is not None else None),
            f"tensor {meta.name!r} chunk {i}",
        )
        if len(decoded) != n:
            raise ValueError(
                f"tensor {meta.name!r} chunk {i}: codec {codec.id} decoded {len(decoded)} bytes, expected {n}"
            )
        return zlib.crc32(decoded), _max_abs_diff(chunk, decoded, meta.dtype)

    return _map(seal, list(zip(range(len(lengths)), _spans(lengths), payloads)), pool)


def decode_chunks(
    codec: Codec,
    meta: TensorMeta,
    chunks: Sequence[tuple[bytes, int, int]],
    ref_all: memoryview | None,
    pool: ThreadPoolExecutor | None,
    where: str,
) -> list[bytes | bytearray | memoryview]:
    """Decode `(payload, raw_length, crc32)` chunks and check each length and checksum. A codec with threads of its
    own decodes every chunk before the checks run on the pool, so the two never hold threads at the same time.
    """
    threaded, decode_pool = _threads_inside(codec, pool)

    def decode(item: _DecodeItem) -> bytes | bytearray | memoryview:
        i, (lo, n), (payload, _, _) = item
        try:
            out = threaded.decode(memoryview(payload), meta, n, ref_all[lo : lo + n] if ref_all is not None else None)
        except MissingBaseError:
            raise
        except Exception as e:
            raise ChecksumError(f"{where} chunk {i}: decode failed ({e})") from e
        return _checked_result(threaded, out, f"{where} chunk {i}")  # outside the try: a codec bug is not corruption

    def check(item: _DecodeItem, out: bytes | bytearray | memoryview) -> bytes | bytearray | memoryview:
        i, (_, n), (_, _, crc) = item
        if len(out) != n or zlib.crc32(out) != crc:
            raise ChecksumError(f"{where} chunk {i}: checksum mismatch")
        return out

    items: list[_DecodeItem] = list(zip(range(len(chunks)), _spans([n for _, n, _ in chunks]), chunks))
    if decode_pool is pool:  # no copy: each pool thread decodes and checks its own chunks
        return _map(lambda item: check(item, decode(item)), items, pool)
    decoded = [decode(item) for item in items]
    return _map(lambda pair: check(*pair), list(zip(items, decoded)), pool)


def is_reference(base: TensorMeta, meta: TensorMeta) -> bool:
    """Whether the base tensor `base` is the delta reference of `meta`: same name, dtype, and shape. The role is a
    label for assigners and analysis, not part of the bytes, so it takes no part. The writer, the reader, and
    `jabara.bench` all match with this rule.
    """
    return base.name == meta.name and base.dtype == meta.dtype and base.shape == meta.shape


def _has_reference(base: Archive | None, meta: TensorMeta) -> bool:
    return base is not None and meta.name in base.index_by_name and is_reference(base.meta(meta.name), meta)


def _resolve(meta: TensorMeta, choice: CodecChoice, has_base: bool) -> tuple[CodecChoice, Codec]:
    """The codec for `meta`; `has_base` says whether the base holds a tensor with the same name, dtype, and shape."""
    codec = get_codec(choice.codec_id, choice.params)
    if codec.needs_ref and not has_base:
        if choice.fallback is None:
            raise MissingBaseError(f"tensor {meta.name!r}: codec {choice.codec_id} needs a matching base tensor")
        choice = choice.fallback
        codec = get_codec(choice.codec_id, choice.params)
        if codec.needs_ref:
            raise ValueError(f"tensor {meta.name!r}: fallback codec {choice.codec_id} must not need a ref")
    return choice, codec


def _check_reads_back(skeleton: JsonValue, source: JsonValue) -> None:
    """Raise `ValueError` unless an index holding `skeleton` and `source` serializes and parses back. The reader's
    JSON parser limits nesting depth, so JSON nested deeper than that would make an archive no reader can open.
    """
    try:
        probe = ArchiveIndex(format=FORMAT, writer="", tensors=[], skeleton=skeleton, source=source, base=None)
        ArchiveIndex.model_validate_json(probe.model_dump_json())
    except ValueError as e:
        reason = e.errors()[0]["msg"] if isinstance(e, ValidationError) else str(e)
        raise ValueError(f"skeleton or source cannot be stored in an archive that reads back: {reason}") from e


def write_archive(
    path: str | os.PathLike[str],
    tensors: Iterable[TensorRecord],
    *,
    skeleton: JsonValue = None,
    source: JsonValue = None,
    assign: Assigner | None = None,
    threads: int | None = None,
    chunk_size: int = CHUNK_SIZE,
    base: Archive | None = None,
    allow_lossy: bool = False,
) -> ArchiveInfo:
    """Write `tensors` to an archive at `path` and return its sizes. Each tensor is coded chunk by chunk with the
    codec that `assign` picks, `DefaultAssigner` if None. The file is written to a new temporary file next to
    `path`, synced to stable storage, and renamed at the end. Raises `LossyNotAllowedError` for a lossy codec
    unless `allow_lossy`, `MissingBaseError` for a delta tensor with no base match and no fallback,
    `BaseMismatchError` if `base` is a delta archive, and `ValueError` for a `path` that is the base archive itself,
    a duplicate tensor name, a wrong data length, a lossy decode of the wrong length, a `max_abs_err` that is not
    finite, a `skeleton` or `source` that would not read back, `threads` below 1, or `chunk_size` above
    `MAX_CHUNK_SIZE`.
    """
    start = time.perf_counter()
    if chunk_size > MAX_CHUNK_SIZE:
        raise ValueError(f"chunk_size {chunk_size} exceeds the format limit MAX_CHUNK_SIZE ({MAX_CHUNK_SIZE})")
    _check_reads_back(skeleton, source)
    assign = assign or DefaultAssigner()
    final = os.fspath(path)
    n_threads = _thread_count(threads)
    if base is not None and base.index.base is not None:
        raise BaseMismatchError(f"{base.path}: a delta archive cannot be used as a base")
    # Compared by inode, not by name, so neither a symlink nor another spelling of the path gets past it.
    if base is not None and os.path.exists(final) and os.path.samestat(os.stat(final), os.fstat(base._f.fileno())):
        raise ValueError(f"{final}: is the base archive {base.path}; the new archive would replace the base it needs")
    pool = ThreadPoolExecutor(n_threads) if n_threads > 1 else None
    entries: list[TensorEntry] = []
    seen: set[str] = set()
    raw_total = stored_total = 0
    uses_delta = False
    tmp = _durable.new_tmp(final)
    try:
        with open(tmp, "wb") as f:
            f.write(MAGIC)
            for record in tensors:
                meta = record.meta
                if meta.name in seen:
                    raise ValueError(f"duplicate tensor name {meta.name!r}")
                seen.add(meta.name)
                data = as_memoryview(record.data)
                if len(data) != meta.nbytes:
                    raise ValueError(f"tensor {meta.name!r}: got {len(data)} bytes, expected {meta.nbytes}")
                choice, codec = _resolve(meta, assign.choose(meta), _has_reference(base, meta))
                if not codec.lossless and not allow_lossy:
                    raise LossyNotAllowedError(f"tensor {meta.name!r}: codec {choice.codec_id} is lossy")
                uses_delta |= codec.needs_ref
                entry, stored = _write_tensor(f, meta, data, choice, codec, base, chunk_size, pool, n_threads)
                entries.append(entry)
                raw_total += len(data)
                stored_total += stored
            index = ArchiveIndex(
                format=FORMAT,
                writer=f"jabara {__version__}",
                tensors=entries,
                skeleton=skeleton,
                source=source if source is not None else {"kind": "tensors"},
                base=BaseRef(name=os.path.basename(base.path), index_crc=base.index_crc)
                if uses_delta and base is not None
                else None,
            )
            blob = index.model_dump_json().encode("utf-8")
            f.write(blob + struct.pack("<QI", len(blob), zlib.crc32(blob)) + MAGIC_END)
        _durable.replace(tmp, final)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    finally:
        if pool is not None:
            pool.shutdown()
    return ArchiveInfo(
        path=final, raw_bytes=raw_total, stored_bytes=stored_total, elapsed_seconds=time.perf_counter() - start
    )


def _write_tensor(
    f: BinaryIO,
    meta: TensorMeta,
    data: memoryview,
    choice: CodecChoice,
    codec: Codec,
    base: Archive | None,
    chunk_size: int,
    pool: ThreadPoolExecutor | None,
    n_threads: int,
) -> tuple[TensorEntry, int]:
    ref_all: memoryview | None = None
    if codec.needs_ref:
        assert base is not None
        lengths = base.chunk_lengths(meta.name)  # same boundaries as the base
        ref_all = memoryview(base.read(meta.name, threads=n_threads))
    else:
        lengths = _chunk_lengths(len(data), chunk_size, meta.itemsize)
    payloads = encode_chunks(codec, meta, data, lengths, ref_all, pool)
    seals = seal_chunks(codec, meta, data, lengths, payloads, ref_all, pool)
    chunks = []
    stored = 0
    max_err = 0.0
    for n, payload, (crc, err) in zip(lengths, payloads, seals):
        chunks.append(ChunkEntry(offset=f.tell(), length=len(payload), raw_length=n, crc32=crc))
        f.write(payload)
        stored += len(payload)
        max_err = max(max_err, err)
    if not math.isfinite(max_err):
        raise ValueError(
            f"tensor {meta.name!r}: codec {choice.codec_id} gives max_abs_err {max_err}, not a finite number"
        )
    entry = TensorEntry(
        **meta.model_dump(),
        codec=choice.codec_id,
        params=codec.params.model_dump(mode="json"),
        lossless=codec.lossless,
        max_abs_err=None if codec.lossless else max_err,
        chunks=chunks,
    )
    return entry, stored


class Archive:
    """A reader for one archive, usable as a context manager. Build it with `Archive.open`. `base` is the open full
    archive that a delta archive was written against.

    `path` is the path it was opened with, `index` the validated `ArchiveIndex`, `index_crc` the CRC-32 of the index
    bytes (what a delta archive records of its base), and `index_by_name` maps each tensor name to its
    `TensorEntry`.
    """

    def __init__(
        self, path: str, f: BinaryIO, index: ArchiveIndex, index_crc: int, index_start: int, base: Archive | None
    ) -> None:
        self.path = path
        self.index = index
        self.index_crc = index_crc
        self._index_start = index_start
        self._f = f
        self._lock = threading.Lock()
        self._base = base
        self.index_by_name: dict[str, TensorEntry] = {t.name: t for t in index.tensors}
        self._codecs: dict[str, Codec] = {}

    @classmethod
    def open(cls, path: str | os.PathLike[str], *, base: Archive | None = None) -> Archive:
        """Open the archive at `path`. Raises `ArchiveFormatError` for a file that is not a readable archive,
        including an index that contradicts itself or the file (see `ChunkEntry`, `TensorEntry`, and the unique
        names of `ArchiveIndex`) or a chunk
        outside the data area or overlapping another, and `BaseMismatchError` if `base` is not the archive that this one was written
        against. All of this is checked before any chunk is read.
        """
        p = os.fspath(path)
        f = open(p, "rb")  # noqa: SIM115 - the handle lives as long as the Archive
        try:
            index, crc, index_start = cls._parse(p, f)
            wanted = index.base
            if wanted is not None and base is not None and base.index_crc != wanted.index_crc:
                raise BaseMismatchError(
                    f"{p}: written against base {wanted.name!r} (index crc {wanted.index_crc}), "
                    f"got {base.path!r} (index crc {base.index_crc})"
                )
            return cls(p, f, index, crc, index_start, base)
        except BaseException:
            f.close()
            raise

    @staticmethod
    def _parse(p: str, f: BinaryIO) -> tuple[ArchiveIndex, int, int]:
        size = os.fstat(f.fileno()).st_size
        if size < len(MAGIC) + _TRAILER:
            raise ArchiveFormatError(f"{p}: file too short to be a Jabara archive")
        if f.read(len(MAGIC)) != MAGIC:
            raise ArchiveFormatError(f"{p}: bad magic, not a Jabara archive")
        f.seek(size - _TRAILER)
        tail = f.read(_TRAILER)
        if tail[12:] != MAGIC_END:
            raise ArchiveFormatError(f"{p}: bad end magic, file is truncated or not a Jabara archive")
        n, crc = struct.unpack("<QI", tail[:12])
        index_start = size - _TRAILER - n
        if index_start < len(MAGIC):
            raise ArchiveFormatError(f"{p}: index length {n} does not fit in the file")
        f.seek(index_start)
        blob = f.read(n)
        if zlib.crc32(blob) != crc:
            raise ArchiveFormatError(f"{p}: index checksum mismatch")
        try:
            index = ArchiveIndex.model_validate_json(blob)
        except ValidationError as e:
            raise ArchiveFormatError(f"{p}: malformed index ({e})") from e
        # The writer puts chunks back to back, so each byte of the data area belongs to at most one chunk. Without
        # this, chunks pointing at one payload would let a small file decode to any size.
        end = len(MAGIC)
        for offset, length, name in sorted((c.offset, c.length, t.name) for t in index.tensors for c in t.chunks):
            if offset < end or offset + length > index_start:
                raise ArchiveFormatError(
                    f"{p}: tensor {name!r} has a chunk outside the data area or overlapping another"
                )
            end = offset + length
        return index, crc, index_start

    def __enter__(self) -> Archive:  # noqa: PYI034
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the file."""
        self._f.close()

    def names(self) -> list[str]:
        """Return the tensor names in archive order."""
        return [t.name for t in self.index.tensors]

    def meta(self, name: str) -> TensorMeta:
        """Return the `TensorMeta` of `name`. Raises `KeyError` if there is no such tensor."""
        t = self._entry(name)
        return TensorMeta(name=t.name, dtype=t.dtype, shape=t.shape, role=t.role)

    def chunk_lengths(self, name: str) -> list[int]:
        """Return the raw length of each chunk of `name`. Raises `KeyError` if there is no such tensor."""
        return [c.raw_length for c in self._entry(name).chunks]

    def _entry(self, name: str) -> TensorEntry:
        try:
            return self.index_by_name[name]
        except KeyError:
            raise KeyError(f"{self.path}: no tensor named {name!r}") from None

    def _codec(self, entry: TensorEntry) -> Codec:
        if entry.name not in self._codecs:
            self._codecs[entry.name] = get_codec(entry.codec, entry.params)
        return self._codecs[entry.name]

    def _read_at(self, offset: int, length: int) -> bytes:
        with self._lock:
            self._f.seek(offset)
            return self._f.read(length)

    def read(self, name: str, *, threads: int | None = None) -> bytes:
        """Return the raw little-endian bytes of `name`, checked against the chunk checksums. Raises `ChecksumError`
        on a mismatch, `MissingBaseError` for a delta tensor when no base was given, `BaseMismatchError` when the
        base lacks a tensor of the same name, dtype, and shape, and `KeyError` for an unknown name.
        """
        entry = self._entry(name)
        meta = self.meta(name)
        codec = self._codec(entry)
        n_threads = _thread_count(threads)
        ref_all: memoryview | None = None
        if codec.needs_ref:
            if self._base is None:
                raise MissingBaseError(f"{self.path}: tensor {name!r} is a delta and needs its base archive")
            if not _has_reference(self._base, meta):
                raise BaseMismatchError(f"{self.path}: base has no tensor {name!r} with the same dtype and shape")
            ref_all = memoryview(self._base.read(name, threads=threads))
        jobs = [(self._read_at(c.offset, c.length), c.raw_length, c.crc32) for c in entry.chunks]
        where = f"{self.path}: tensor {name!r}"
        if n_threads > 1:
            with ThreadPoolExecutor(n_threads) as pool:
                return b"".join(decode_chunks(codec, meta, jobs, ref_all, pool, where))
        return b"".join(decode_chunks(codec, meta, jobs, ref_all, None, where))

    def verify(self, *, threads: int | None = None) -> None:
        """Decode every tensor and check every checksum. Raises the first error that `read` would raise."""
        for name in self.names():
            self.read(name, threads=threads)

    def stats(self) -> list[TensorStats]:
        """Return the codec and sizes of every tensor."""
        return [
            TensorStats(
                meta=self.meta(t.name),
                codec=t.codec,
                lossless=t.lossless,
                max_abs_err=t.max_abs_err,
                raw_bytes=sum(c.raw_length for c in t.chunks),
                stored_bytes=sum(c.length for c in t.chunks),
            )
            for t in self.index.tensors
        ]
