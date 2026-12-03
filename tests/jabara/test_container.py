from __future__ import annotations

import io
import json
import re
import struct
import sys
import threading
import tracemalloc
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zstandard
from pydantic import BaseModel, JsonValue

from jabara.assign import CodecChoice, DefaultAssigner, UniformAssigner
from jabara.bench import compare
from jabara.codecs import Codec, get_codec, register_codec, registry
from jabara.container import MAGIC_END, MAX_CHUNK_SIZE, Archive, BaseRef, write_archive
from jabara.errors import (
    ArchiveFormatError,
    BaseMismatchError,
    ChecksumError,
    LossyNotAllowedError,
    MissingBaseError,
    UnknownCodecError,
)
from jabara.files import split_archive
from jabara.types import TensorMeta, TensorRecord
from tests.jabara.conftest import Fixed, make_record
from tests.jabara.threadcodecs import NoThreadsInside, ThreadsInside, in_flight


@register_codec
class ToyXorDelta(Codec):
    id = "toy-xor/1"
    lossless = True
    needs_ref = True

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        if ref is None:
            raise MissingBaseError("ref required")
        return bytes(a ^ b for a, b in zip(data, ref, strict=False))

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        if ref is None:
            raise MissingBaseError("ref required")
        return bytes(a ^ b for a, b in zip(payload, ref, strict=False))


@register_codec
class ToyLossy(Codec):
    """Keeps the high nibble of every byte."""

    id = "toy-nibble/1"
    lossless = False
    needs_ref = False

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return bytes(b & 0xF0 for b in data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        return bytes(payload)


@register_codec
class ToyShort(Codec):
    """A broken lossy codec: decoding returns only the first item of the chunk."""

    id = "toy-short/1"
    lossless = False

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        return bytes(payload[: meta.itemsize])


@register_codec
class ToyZero(Codec):
    """A lossy float32 codec that decodes every item to 0.0."""

    id = "toy-zero/1"
    lossless = False

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return b""

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        return bytes(raw_length)


@register_codec
class ToyNan(Codec):
    """A lossy float32 codec that decodes every item to NaN."""

    id = "toy-nan/1"
    lossless = False

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return b""

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        return np.full(raw_length // 4, np.nan, "<f4").tobytes()


TENSORS = [
    ("float32", (257, 31)),
    ("bfloat16", (1001,)),
    ("int64", (13,)),
    ("float32", (0,)),
    ("bfloat16", (3,)),
]


def records() -> list[TensorRecord]:
    return [make_record(f"t{i}", d, s, seed=i, role="weight") for i, (d, s) in enumerate(TENSORS)]


def test_round_trip_multi_chunk(tmp_path: Path) -> None:
    recs = records()
    path = tmp_path / "a.jbr"
    info = write_archive(path, recs, chunk_size=1000)
    with Archive.open(path) as ar:
        assert ar.names() == [r.meta.name for r in recs]
        for r in recs:
            assert ar.meta(r.meta.name) == r.meta
            assert ar.read(r.meta.name) == bytes(r.data)
        assert len(ar.index.tensors[0].chunks) > 1
        assert ar.index.tensors[3].chunks == []
        assert all(c.raw_length % 4 == 0 for c in ar.index.tensors[0].chunks)
        ar.verify()
    assert info.raw_bytes == sum(len(r.data) for r in recs)


def test_ndarray_input(tmp_path: Path) -> None:
    arr = np.arange(100, dtype="<f4")
    rec = TensorRecord(TensorMeta(name="a", dtype="float32", shape=(100,)), arr)
    write_archive(
        tmp_path / "a.jbr", [rec, TensorRecord(TensorMeta(name="e", dtype="float32", shape=(0,)), np.empty(0, "<f4"))]
    )
    with Archive.open(tmp_path / "a.jbr") as ar:
        assert ar.read("a") == arr.tobytes()
        assert ar.read("e") == b""


def test_threads_give_identical_content(tmp_path: Path) -> None:
    recs = records()
    write_archive(tmp_path / "one.jbr", recs, threads=1, chunk_size=1000)
    write_archive(tmp_path / "four.jbr", recs, threads=4, chunk_size=1000)
    with Archive.open(tmp_path / "one.jbr") as a, Archive.open(tmp_path / "four.jbr") as b:
        for r in recs:
            n = r.meta.name
            assert a.read(n, threads=1) == b.read(n, threads=4) == bytes(r.data)
    assert (tmp_path / "one.jbr").read_bytes() == (tmp_path / "four.jbr").read_bytes()


@pytest.mark.parametrize("threads", [1, 4])
def test_a_codec_with_threads_inside_gets_the_whole_budget_one_chunk_at_a_time(tmp_path: Path, threads: int) -> None:
    # "b" is one chunk: a read of it gets the budget too, though there is nothing to spread over a pool.
    recs = [make_record("a", "float32", (3001,), seed=1), make_record("b", "float32", (10,), seed=2)]
    ThreadsInside.calls.clear()
    path = tmp_path / "a.jbr"
    write_archive(
        path, recs, assign=UniformAssigner(CodecChoice(codec_id=ThreadsInside.id)), chunk_size=1000, threads=threads
    )
    with Archive.open(path) as ar:
        assert [ar.read(r.meta.name, threads=threads) for r in recs] == [bytes(r.data) for r in recs]
        ar.verify(threads=threads)
    assert len(ThreadsInside.calls) == 3 * (13 + 1)  # encode, read, verify; 13 chunks of "a", 1 of "b"
    assert set(ThreadsInside.calls) == {(threads, threading.get_ident())}


def test_a_delta_write_decodes_its_base_within_the_budget(tmp_path: Path) -> None:
    # Two budgets, because the default budget depends on the CPU count and can equal either one, but not both.
    recs = [make_record("a", "float32", (3001,), seed=1)]
    write_archive(tmp_path / "base.jbr", recs, assign=UniformAssigner(CodecChoice(codec_id=ThreadsInside.id)))
    delta = UniformAssigner(CodecChoice(codec_id="xor-delta/1"))
    with Archive.open(tmp_path / "base.jbr") as base:
        for threads in (2, 3):
            ThreadsInside.calls.clear()
            write_archive(tmp_path / "delta.jbr", recs, assign=delta, base=base, threads=threads)
            assert ThreadsInside.calls
            assert {budget for budget, _ in ThreadsInside.calls} == {threads}


class CopyWithOtherParams(Codec):
    """Its copy writes at another level than the one the index records."""

    id = "test-copy-other-params/1"
    lossless = True

    class Params(BaseModel, frozen=True, extra="forbid"):
        level: int = 3

    params: Params

    def with_threads(self, threads: int) -> Codec:
        return CopyWithOtherParams(self.Params(level=19))

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return bytes([self.params.level]) + bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        return bytes(payload[1:])


class CopyIsAnotherCodec(Codec):
    id = "test-copy-another-codec/1"
    lossless = True

    def with_threads(self, threads: int) -> Codec:
        return get_codec("raw/1")

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return b"x" + bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        return bytes(payload[1:])


class LossyCopyDecodesOtherBytes(Codec):
    """A lossy codec whose copy encodes the same payloads but decodes them one bit differently."""

    id = "test-lossy-copy-decodes-other/1"
    lossless = False

    def with_threads(self, threads: int) -> Codec:
        return FlipLastBit()

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        return bytes(payload)


class FlipLastBit(LossyCopyDecodesOtherBytes):
    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        return bytes(payload[:-1]) + bytes([payload[-1] ^ 1])


@pytest.mark.parametrize("cls", [CopyWithOtherParams, CopyIsAnotherCodec, LossyCopyDecodesOtherBytes])
def test_a_with_threads_copy_of_another_class_or_params_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[Codec]
) -> None:
    # Registered for this test only, so that the default bench candidates elsewhere never include them.
    monkeypatch.setitem(registry._CODECS, cls.id, cls)
    codec_id = cls.id
    recs = [make_record("a", "float32", (3001,))]
    assign = UniformAssigner(CodecChoice(codec_id=codec_id))
    write_archive(tmp_path / "one.jbr", recs, assign=assign, chunk_size=1000, threads=1, allow_lossy=True)
    with Archive.open(tmp_path / "one.jbr") as ar:
        assert ar.read("a", threads=1) == bytes(recs[0].data)
        with pytest.raises(TypeError, match=re.escape(codec_id)):
            ar.read("a", threads=4)
    with pytest.raises(TypeError, match=re.escape(codec_id)):
        write_archive(tmp_path / "four.jbr", recs, assign=assign, chunk_size=1000, threads=4, allow_lossy=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["one.jbr"]
    with pytest.raises(TypeError, match=re.escape(codec_id)):
        compare(recs, {"c": assign}, threads=4)


def test_a_codec_without_threads_inside_still_runs_on_the_pool(tmp_path: Path) -> None:
    NoThreadsInside.calls.clear()
    path = tmp_path / "a.jbr"
    assign = UniformAssigner(CodecChoice(codec_id=NoThreadsInside.id))
    # 13 chunks of 64 KiB, which go to the pool
    write_archive(path, [make_record("a", "float32", (13 << 14,))], assign=assign, chunk_size=64 << 10, threads=4)
    with Archive.open(path) as ar:
        ar.verify(threads=4)
    assert len(NoThreadsInside.calls) == 2 * 13
    assert threading.get_ident() not in NoThreadsInside.calls


@pytest.mark.parametrize("codec_id", [ThreadsInside.id, NoThreadsInside.id])
@pytest.mark.parametrize("threads", [2, 4])
def test_checksums_run_on_the_pool_and_never_add_to_the_codec_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codec_id: str, threads: int
) -> None:
    recs = [make_record("a", "float32", (13 << 14,), seed=1)]
    assign = UniformAssigner(CodecChoice(codec_id=codec_id))
    crc_threads: list[int] = []
    crc32 = zlib.crc32

    def counted_crc32(data: bytes | bytearray | memoryview, value: int = 0) -> int:
        with in_flight.hold(1):
            crc_threads.append(threading.get_ident())
            return crc32(data, value)

    monkeypatch.setattr(zlib, "crc32", counted_crc32)
    in_flight.reset()
    write_archive(tmp_path / "a.jbr", recs, assign=assign, chunk_size=64 << 10, threads=threads)
    with Archive.open(tmp_path / "a.jbr") as ar:
        crc_threads.clear()
        assert ar.read("a", threads=threads) == bytes(recs[0].data)
        assert crc_threads  # 13 chunks of 64 KiB, so every check is on the pool
        assert threading.get_ident() not in crc_threads
    compare(recs, {"c": assign}, threads=threads)
    assert in_flight.peak == threads


def test_skeleton_and_source_are_kept(tmp_path: Path) -> None:
    write_archive(tmp_path / "a.jbr", records()[:1], skeleton={"x": 1}, source={"kind": "safetensors", "h": "ab"})
    with Archive.open(tmp_path / "a.jbr") as ar:
        assert ar.index.skeleton == {"x": 1}
        assert ar.index.source == {"kind": "safetensors", "h": "ab"}
        assert ar.index.base is None


def nested(depth: int) -> JsonValue:
    value: JsonValue = 0
    for _ in range(depth):
        value = [value]
    return value


def test_the_deepest_skeleton_that_write_archive_accepts_reads_back(tmp_path: Path) -> None:
    # The parser's depth limit depends on the platform (pydantic-core stops sooner on Windows), so the depth is found.
    def accepted(depth: int) -> bool:
        try:
            write_archive(tmp_path / f"{depth}.jbr", records()[:1], skeleton=nested(depth))
        except ValueError:
            return False
        return True

    low, high = 1, 300  # 300 is refused (below)
    while low < high:
        mid = (low + high + 1) // 2
        low, high = (mid, high) if accepted(mid) else (low, mid - 1)
    assert low >= (97 if sys.platform == "win32" else 100)  # pydantic-core allows 99 levels on Windows, 255 elsewhere
    with Archive.open(tmp_path / f"{low}.jbr") as ar:
        assert ar.index.skeleton == nested(low)


@pytest.mark.parametrize("field", ["skeleton", "source"])
@pytest.mark.parametrize("depth", [200, 300])
def test_skeleton_or_source_too_deep_to_read_back_is_refused_at_write(tmp_path: Path, field: str, depth: int) -> None:
    seen: list[str] = []

    def tensors() -> Iterator[TensorRecord]:
        for r in records():
            seen.append(r.meta.name)
            yield r

    options: dict[str, Any] = {field: nested(depth)}
    with pytest.raises(ValueError, match="skeleton or source cannot be stored in an archive"):
        write_archive(tmp_path / "a.jbr", tensors(), **options)
    assert seen == []  # refused before any tensor is coded
    assert list(tmp_path.iterdir()) == []


def test_stats_add_up_to_file_size(tmp_path: Path) -> None:
    recs = records()
    path = tmp_path / "a.jbr"
    info = write_archive(path, recs, chunk_size=1000)
    with Archive.open(path) as ar:
        stats = ar.stats()
        index_len = path.stat().st_size - 8 - sum(s.stored_bytes for s in stats) - 8 - 4 - len(MAGIC_END)
        assert index_len > 0
        assert sum(s.stored_bytes for s in stats) == info.stored_bytes
        assert sum(s.raw_bytes for s in stats) == info.raw_bytes
        assert stats[0].codec == "bytegroup-zstd/1"
        assert stats[2].codec == "zstd/1"
        assert stats[0].stored_bytes < stats[0].raw_bytes
        # Chunks are contiguous after the magic, so the index starts right after the last one.
        last = max(c.offset + c.length for t in ar.index.tensors for c in t.chunks)
        assert last == 8 + info.stored_bytes


def test_corrupted_chunk_raises_checksum_error(tmp_path: Path) -> None:
    path = tmp_path / "a.jbr"
    write_archive(path, records(), assign=Fixed(CodecChoice(codec_id="raw/1")))
    with Archive.open(path) as ar:
        offset = ar.index.tensors[0].chunks[0].offset
    raw = bytearray(path.read_bytes())
    raw[offset + 5] ^= 0xFF
    path.write_bytes(raw)
    with Archive.open(path) as ar, pytest.raises(ChecksumError, match="t0"):
        ar.read("t0")
    with Archive.open(path) as ar:
        assert ar.read("t1")  # other tensors are unaffected
        with pytest.raises(ChecksumError):
            ar.verify()


def test_corrupted_compressed_chunk_raises_checksum_error(tmp_path: Path) -> None:
    path = tmp_path / "a.jbr"
    write_archive(path, records())
    with Archive.open(path) as ar:
        c = ar.index.tensors[0].chunks[0]
    raw = bytearray(path.read_bytes())
    for i in range(c.offset, c.offset + c.length):
        raw[i] ^= 0xA5
    path.write_bytes(raw)
    with Archive.open(path) as ar, pytest.raises(ChecksumError):
        ar.read("t0")


def test_bad_magic(tmp_path: Path) -> None:
    path = tmp_path / "a.jbr"
    write_archive(path, records())
    raw = bytearray(path.read_bytes())
    raw[0] ^= 1
    path.write_bytes(raw)
    with pytest.raises(ArchiveFormatError, match="magic"):
        Archive.open(path)


def test_bad_index_crc(tmp_path: Path) -> None:
    path = tmp_path / "a.jbr"
    write_archive(path, records())
    raw = bytearray(path.read_bytes())
    raw[-len(MAGIC_END) - 4] ^= 1  # a CRC byte
    path.write_bytes(raw)
    with pytest.raises(ArchiveFormatError, match="checksum"):
        Archive.open(path)


def test_corrupted_index_body(tmp_path: Path) -> None:
    path = tmp_path / "a.jbr"
    write_archive(path, records())
    raw = bytearray(path.read_bytes())
    raw[-len(MAGIC_END) - 12 - 3] ^= 1
    path.write_bytes(raw)
    with pytest.raises(ArchiveFormatError):
        Archive.open(path)


def test_truncated_and_tiny_files(tmp_path: Path) -> None:
    path = tmp_path / "a.jbr"
    write_archive(path, records())
    raw = path.read_bytes()
    (tmp_path / "cut.jbr").write_bytes(raw[:-5])
    (tmp_path / "tiny.jbr").write_bytes(b"JABARA")
    for name in ("cut.jbr", "tiny.jbr"):
        with pytest.raises(ArchiveFormatError):
            Archive.open(tmp_path / name)


def rewrite_index(path: Path, edit: Callable[[dict[str, Any]], object]) -> None:
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[-len(MAGIC_END) - 12 : -len(MAGIC_END) - 4])[0]
    start = len(raw) - len(MAGIC_END) - 12 - n
    index = json.loads(raw[start : start + n])
    edit(index)
    blob = json.dumps(index).encode()
    path.write_bytes(raw[:start] + blob + struct.pack("<QI", len(blob), zlib.crc32(blob)) + MAGIC_END)


def replace_only_chunk(path: Path, payload: bytes) -> None:
    """Swap the payload of an archive's only chunk and point the index at it; the chunk CRC is kept."""
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[-len(MAGIC_END) - 12 : -len(MAGIC_END) - 4])[0]
    start = len(raw) - len(MAGIC_END) - 12 - n
    index = json.loads(raw[start : start + n])
    index["tensors"][0]["chunks"][0].update(offset=8, length=len(payload))
    blob = json.dumps(index).encode()
    path.write_bytes(raw[:8] + payload + blob + struct.pack("<QI", len(blob), zlib.crc32(blob)) + MAGIC_END)


def zstd_frame_of_zeros(n: int, *, declare_size: bool) -> bytes:
    if declare_size:
        return zstandard.ZstdCompressor().compress(bytes(n))
    out = io.BytesIO()
    with zstandard.ZstdCompressor(write_content_size=False).stream_writer(out, closefd=False) as w:
        w.write(bytes(n))
    return out.getvalue()


@pytest.mark.parametrize("declare_size", [True, False], ids=["size-in-header", "no-size-in-header"])
@pytest.mark.parametrize("codec_id", ["zstd/1", "bytegroup-zstd/1"])
def test_zstd_frame_larger_than_its_chunk_is_refused_without_allocating_it(
    tmp_path: Path, codec_id: str, declare_size: bool
) -> None:
    path = tmp_path / "a.jbr"
    write_archive(path, [make_record("t", "float32", (16,))], assign=Fixed(CodecChoice(codec_id=codec_id)))
    bomb = zstd_frame_of_zeros(64 << 20, declare_size=declare_size)
    if codec_id == "bytegroup-zstd/1":  # the bomb is plane 0 of 4; the other planes are honest
        planes = [bomb] + [zstandard.ZstdCompressor().compress(bytes(16))] * 3
        bomb = struct.pack("<4Q", *(len(p) for p in planes)) + b"".join(planes)
    replace_only_chunk(path, bomb)
    with Archive.open(path) as ar:
        tracemalloc.start()
        try:
            with pytest.raises(ChecksumError, match="'t' chunk 0"):
                ar.read("t")
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peak < len(bomb) + (1 << 20), f"peak traced {peak} bytes for a 64-byte chunk"


def test_unknown_format_version(tmp_path: Path) -> None:
    path = tmp_path / "a.jbr"
    write_archive(path, records()[:1])
    rewrite_index(path, lambda index: index.update(format=2))
    with pytest.raises(ArchiveFormatError, match="format"):
        Archive.open(path)


@pytest.mark.parametrize(
    "edit",
    [
        lambda index: index.update(format=3),
        lambda index: index.update(format=999_999),
        lambda index: index.update(format=1_000_000),
        # What a newer format changed elsewhere in the index is not reported: only the number is read.
        lambda index: index.update(format=3, surprise=1, tensors=[{"name": 1}]),
    ],
    ids=["3", "largest-shown", "first-not-shown", "3-and-other-changes"],
)
def test_an_index_of_a_newer_format_is_refused_as_newer_not_as_malformed(
    tmp_path: Path, edit: Callable[[dict[str, Any]], object]
) -> None:
    path = tmp_path / "a.jbr"
    write_archive(path, records()[:1])
    rewrite_index(path, edit)
    number = json.loads(index_bytes(path))["format"]
    shown = number if number < 10**6 else "above 2"
    message = (
        f"^{re.escape(str(path))}: index format {shown} is newer than this version of Jabara reads "
        r"\(formats 1 and 2\); a newer version of Jabara may have written it$"
    )
    with pytest.raises(ArchiveFormatError, match=message), Archive.open(path):
        pytest.fail("opened an archive of a newer format")


@pytest.mark.parametrize("number", [0, -1, 2.5, 3.0, "3", None, "missing"])
def test_a_format_that_is_not_a_positive_integer_is_malformed(tmp_path: Path, number: object) -> None:
    path = tmp_path / "a.jbr"
    write_archive(path, records()[:1])
    rewrite_index(path, lambda index: index.pop("format") if number == "missing" else index.update(format=number))
    with pytest.raises(ArchiveFormatError, match="malformed index"), Archive.open(path):
        pytest.fail(f"format {number!r}: opened a malformed archive")


@pytest.mark.parametrize(
    ("digits", "int_limit"), [(700, 640), (4300, None)], ids=["700-lowered-limit", "4300-default"]
)
def test_a_huge_newer_format_is_refused_as_newer_without_printing_it(
    tmp_path: Path, digits: int, int_limit: int | None
) -> None:
    path = tmp_path / "a.jbr"
    write_archive(path, records()[:1])
    raw, blob = path.read_bytes(), index_bytes(path)
    index = json.loads(blob)
    index["format"] = "@format@"
    huge = json.dumps(index).encode().replace(b'"@format@"', b"9" * digits)
    trailer = struct.pack("<QI", len(huge), zlib.crc32(huge)) + MAGIC_END
    path.write_bytes(raw[: len(raw) - len(blob) - len(trailer)] + huge + trailer)
    default = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(int_limit or default)
    try:
        with pytest.raises(ArchiveFormatError) as caught, Archive.open(path):
            pytest.fail("opened an archive of a newer format")
    finally:
        sys.set_int_max_str_digits(default)
    assert str(caught.value) == (
        f"{path}: index format above 2 is newer than this version of Jabara reads (formats 1 and 2); "
        "a newer version of Jabara may have written it"
    )


@pytest.mark.parametrize("version", [2, 255])
@pytest.mark.parametrize("split", [False, True], ids=["one-file", "split"])
def test_a_newer_layout_version_in_the_magic_is_refused_as_newer(tmp_path: Path, version: int, split: bool) -> None:
    path = tmp_path / "a.jbr"
    write_archive(path, records(), chunk_size=1000)
    if split:
        split_archive(path, parts=2)
    head = bytearray(path.read_bytes())
    head[7] = version
    path.write_bytes(head)
    what = "split archive part" if split else "archive"
    message = (
        f"^{re.escape(str(path))}: {what} layout version {version} is newer than this version of Jabara reads "
        r"\(version 1\); a newer version of Jabara may have written it$"
    )
    with pytest.raises(ArchiveFormatError, match=message), Archive.open(path):
        pytest.fail("opened an archive of a newer layout")


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda raw: b"JABARA\x00\x00" + raw[8:], "bad magic, not a Jabara archive"),
        (lambda raw: b"JABARB\x00\x02" + raw[8:], "bad magic, not a Jabara archive"),
        (lambda raw: raw[:-8] + b"\x02" + raw[-7:], "bad end magic, file is truncated or not a Jabara archive"),
        (lambda raw: raw[:20], "file too short to be a Jabara archive"),
    ],
    ids=["version-0", "other-magic", "end-magic-only", "truncated"],
)
def test_other_magic_damage_keeps_its_message(tmp_path: Path, edit: Callable[[bytes], bytes], message: str) -> None:
    path = tmp_path / "a.jbr"
    write_archive(path, records()[:1])
    path.write_bytes(edit(path.read_bytes()))
    with pytest.raises(ArchiveFormatError, match=f"^{re.escape(str(path))}: {message}$"), Archive.open(path):
        pytest.fail("opened a damaged archive")


def index_bytes(path: Path) -> bytes:
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[-len(MAGIC_END) - 12 : -len(MAGIC_END) - 4])[0]
    start = len(raw) - len(MAGIC_END) - 12 - n
    return raw[start : start + n]


def test_malformed_index_is_an_archive_format_error(tmp_path: Path) -> None:
    path = tmp_path / "a.jbr"
    for name, edit in {
        "missing": lambda index: index["tensors"][0].pop("codec"),
        "extra": lambda index: index.update(surprise=1),
        "dtype": lambda index: index["tensors"][0].update(dtype="float7"),
        "shape": lambda index: index["tensors"][0].update(shape=[-1]),
    }.items():
        write_archive(path, records()[:1])
        rewrite_index(path, edit)
        with pytest.raises(ArchiveFormatError, match="malformed index"), Archive.open(path):
            pytest.fail(f"{name}: opened a malformed archive")


def shift_first_byte(index: dict[str, Any]) -> None:
    # Keeps the total and moves one byte between two chunks, so only the itemsize rule is broken.
    first, second = index["tensors"][0]["chunks"][:2]
    first["raw_length"] -= 1
    second["raw_length"] += 1


@pytest.mark.parametrize(
    "edit",
    [
        lambda index: index["tensors"][0].update(chunks=[]),
        lambda index: index["tensors"][0]["chunks"].pop(),
        lambda index: index["tensors"][0]["chunks"][0].update(raw_length=1 << 36),
        lambda index: index["tensors"][0].update(shape=[1 << 34])
        or index["tensors"][0].update(chunks=[{**index["tensors"][0]["chunks"][0], "raw_length": 1 << 36}]),
        shift_first_byte,
        lambda index: index["tensors"][0]["chunks"][0].update(raw_length=0),
        lambda index: index["tensors"][0]["chunks"][0].update(offset=-1),
        lambda index: index["tensors"][0]["chunks"][0].update(length=-1),
        lambda index: index["tensors"][0]["chunks"][0].update(length=1 << 40),
        lambda index: index["tensors"][0]["chunks"][0].update(crc32=1 << 32),
        lambda index: index["tensors"][0]["chunks"][1].update(offset=index["tensors"][0]["chunks"][0]["offset"]),
        lambda index: index["tensors"][1].update(name=index["tensors"][0]["name"]),
    ],
    ids=[
        "no-chunks", "chunk-removed", "raw-length-64GiB", "shape-and-raw-length-64GiB", "not-a-multiple-of-itemsize",
        "empty-chunk", "negative-offset", "negative-length", "past-the-index", "crc-out-of-range",
        "chunks-overlap", "duplicate-name",
    ],
)  # fmt: skip
def test_index_that_contradicts_itself_or_the_file_is_refused_at_open(
    tmp_path: Path, edit: Callable[[dict[str, Any]], object]
) -> None:
    path = tmp_path / "a.jbr"
    write_archive(path, records()[:2], chunk_size=1000)
    rewrite_index(path, edit)
    with pytest.raises(ArchiveFormatError), Archive.open(path):
        pytest.fail("opened an archive whose index does not describe its tensors")


@pytest.mark.parametrize("threads", [0, -1])
def test_threads_below_one_are_refused(tmp_path: Path, threads: int) -> None:
    with pytest.raises(ValueError, match="threads"):
        write_archive(tmp_path / "a.jbr", records()[:1], threads=threads)
    assert list(tmp_path.iterdir()) == []
    write_archive(tmp_path / "a.jbr", records()[:1])
    with Archive.open(tmp_path / "a.jbr") as ar:
        with pytest.raises(ValueError, match="threads"):
            ar.read("t0", threads=threads)
        with pytest.raises(ValueError, match="threads"):
            ar.verify(threads=threads)


def test_decoded_chunk_of_the_wrong_length_fails_even_when_its_crc_matches(tmp_path: Path) -> None:
    # The codec returns its payload unchanged, so a 5-byte payload decodes to 5 bytes for a 4-byte chunk, and the
    # index records the CRC-32 of those 5 bytes.
    path, long = tmp_path / "a.jbr", b"\x01\x02\x03\x04\x05"
    rec = TensorRecord(TensorMeta(name="q", dtype="uint8", shape=(4,)), bytes(4))
    write_archive(path, [rec], assign=Fixed(CodecChoice(codec_id="toy-nibble/1")), allow_lossy=True)
    replace_only_chunk(path, long)
    rewrite_index(path, lambda index: index["tensors"][0]["chunks"][0].update(crc32=zlib.crc32(long)))
    with Archive.open(path) as ar:
        with pytest.raises(ChecksumError, match="'q' chunk 0"):
            ar.read("q")
        with pytest.raises(ChecksumError, match="'q' chunk 0"):
            ar.verify()


def test_chunk_size_above_the_format_limit_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        write_archive(tmp_path / "a.jbr", records()[:1], chunk_size=MAX_CHUNK_SIZE + 1)
    assert not list(tmp_path.iterdir())


def test_index_json_field_names_follow_design(tmp_path: Path) -> None:
    path = tmp_path / "a.jbr"
    write_archive(path, records()[:1])
    with Archive.open(path) as ar:
        dumped = json.loads(ar.index.model_dump_json())
    assert list(dumped) == ["format", "writer", "tensors", "skeleton", "source", "base"]
    assert list(dumped["tensors"][0]) == [
        "name", "dtype", "shape", "role", "codec", "params", "lossless", "max_abs_err", "chunks",
    ]  # fmt: skip
    assert list(dumped["tensors"][0]["chunks"][0]) == ["offset", "length", "raw_length", "crc32"]
    assert dumped["tensors"][0]["params"] == {"level": 3}


def test_custom_codec_end_to_end(tmp_path: Path) -> None:
    rec = TensorRecord(TensorMeta(name="q", dtype="uint8", shape=(4,)), bytes([1, 2, 3, 4]))
    write_archive(tmp_path / "a.jbr", [rec], assign=Fixed(CodecChoice(codec_id="toy-nibble/1")), allow_lossy=True)
    with Archive.open(tmp_path / "a.jbr") as ar:
        assert ar.index.tensors[0].codec == "toy-nibble/1"
        assert ar.read("q") == bytes(4)


def test_failed_write_leaves_no_file(tmp_path: Path) -> None:
    path = tmp_path / "a.jbr"

    def tensors() -> Iterator[TensorRecord]:
        yield records()[0]
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        write_archive(path, tensors())
    assert list(tmp_path.iterdir()) == []


def test_tensors_are_consumed_lazily(tmp_path: Path) -> None:
    seen: list[str] = []

    def tensors() -> Iterator[TensorRecord]:
        for r in records():
            seen.append(r.meta.name)
            yield r

    write_archive(tmp_path / "a.jbr", tensors())
    assert seen == [r.meta.name for r in records()]


def test_duplicate_names_and_bad_length_fail_cleanly(tmp_path: Path) -> None:
    r = records()[0]
    with pytest.raises(ValueError, match="duplicate"):
        write_archive(tmp_path / "a.jbr", [r, r])
    with pytest.raises(ValueError, match="expected"):
        write_archive(tmp_path / "b.jbr", [TensorRecord(r.meta, b"xx")])
    assert list(tmp_path.iterdir()) == []


def test_unknown_codec_in_assigner_and_in_archive(tmp_path: Path) -> None:
    with pytest.raises(UnknownCodecError, match="ghost/1"):
        write_archive(tmp_path / "a.jbr", records(), assign=Fixed(CodecChoice(codec_id="ghost/1")))
    assert list(tmp_path.iterdir()) == []


def test_lossy_needs_opt_in(tmp_path: Path) -> None:
    rec = TensorRecord(TensorMeta(name="q", dtype="uint8", shape=(4,)), bytes([0x0F, 0x1F, 0xFF, 0x00]))
    assign = Fixed(CodecChoice(codec_id="toy-nibble/1"))
    with pytest.raises(LossyNotAllowedError, match="q"):
        write_archive(tmp_path / "a.jbr", [rec], assign=assign)
    assert list(tmp_path.iterdir()) == []
    write_archive(tmp_path / "a.jbr", [rec], assign=assign, allow_lossy=True)
    with Archive.open(tmp_path / "a.jbr") as ar:
        entry = ar.index.tensors[0]
        assert entry.lossless is False
        assert entry.max_abs_err == 15.0
        # crc covers the decoded bytes, so a lossy read verifies cleanly
        assert ar.read("q") == bytes([0x00, 0x10, 0xF0, 0x00])
        assert ar.stats()[0].max_abs_err == 15.0


def test_lossy_decode_of_the_wrong_length_is_refused_at_write(tmp_path: Path) -> None:
    rec = TensorRecord(TensorMeta(name="s", dtype="float32", shape=(4,)), np.ones(4, "<f4"))
    with pytest.raises(ValueError, match="'s' chunk 0"):
        write_archive(tmp_path / "a.jbr", [rec], assign=Fixed(CodecChoice(codec_id="toy-short/1")), allow_lossy=True)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("codec_id", "values"),
    [("toy-nan/1", [1.0, 2.0]), ("toy-zero/1", [np.inf, 1.0]), ("toy-zero/1", [np.nan, 1.0])],
    ids=["finite-decoded-to-nan", "inf-decoded-to-zero", "nan-decoded-to-zero"],
)
def test_lossy_error_that_is_not_finite_is_refused_at_write(
    tmp_path: Path, codec_id: str, values: list[float]
) -> None:
    rec = TensorRecord(TensorMeta(name="e", dtype="float32", shape=(2,)), np.array(values, "<f4"))
    with pytest.raises(ValueError, match=r"'e'.*max_abs_err"):
        write_archive(tmp_path / "a.jbr", [rec], assign=Fixed(CodecChoice(codec_id=codec_id)), allow_lossy=True)
    assert list(tmp_path.iterdir()) == []


def test_nan_decoded_to_nan_is_an_exact_item(tmp_path: Path) -> None:
    rec = TensorRecord(TensorMeta(name="e", dtype="float32", shape=(2,)), np.full(2, np.nan, "<f4"))
    write_archive(tmp_path / "a.jbr", [rec], assign=Fixed(CodecChoice(codec_id="toy-nan/1")), allow_lossy=True)
    with Archive.open(tmp_path / "a.jbr") as ar:
        assert ar.index.tensors[0].max_abs_err == 0.0


delta_assign = Fixed(CodecChoice(codec_id="toy-xor/1", fallback=CodecChoice(codec_id="zstd/1")))


def test_delta_round_trip(tmp_path: Path) -> None:
    full = [make_record("a", "float32", (500,), seed=1), make_record("b", "int64", (10,), seed=2)]
    new = [make_record("a", "float32", (500,), seed=3), make_record("b", "int64", (10,), seed=4)]
    write_archive(tmp_path / "full.jbr", full, chunk_size=700)
    with Archive.open(tmp_path / "full.jbr") as base:
        write_archive(tmp_path / "delta.jbr", new, assign=delta_assign, base=base, chunk_size=64)
        # a delta tensor keeps the base's chunk boundaries, not the writer's chunk_size
        with Archive.open(tmp_path / "delta.jbr", base=base) as d:
            assert isinstance(d.index.base, BaseRef)  # one base: format 1, as 0.1.0 writes it
            assert (d.index.base.name, d.index.base.index_crc) == ("full.jbr", base.index_crc)
            assert d.chunk_lengths("a") == base.chunk_lengths("a")
            for r in new:
                assert d.read(r.meta.name, threads=3) == bytes(r.data)
            d.verify()


def test_delta_falls_back_when_base_lacks_the_tensor(tmp_path: Path) -> None:
    write_archive(tmp_path / "full.jbr", [make_record("a", "float32", (8,))])
    new = [make_record("a", "float32", (9,)), make_record("z", "float32", (8,)), make_record("a2", "int64", (2,))]
    with Archive.open(tmp_path / "full.jbr") as base:
        write_archive(tmp_path / "d.jbr", new, assign=delta_assign, base=base)
    with Archive.open(tmp_path / "d.jbr") as d:
        assert [t.codec for t in d.index.tensors] == ["zstd/1"] * 3
        assert d.index.base is None
        assert d.read("a") == bytes(new[0].data)


def test_delta_without_base_or_fallback_raises(tmp_path: Path) -> None:
    rec = make_record("a", "float32", (8,))
    with pytest.raises(MissingBaseError, match="a"):
        write_archive(tmp_path / "a.jbr", [rec], assign=Fixed(CodecChoice(codec_id="toy-xor/1")))
    # With a fallback, no base at all is fine.
    write_archive(tmp_path / "b.jbr", [rec], assign=delta_assign)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["b.jbr"]


def test_fallback_must_not_need_ref(tmp_path: Path) -> None:
    rec = make_record("a", "float32", (8,))
    bad = Fixed(CodecChoice(codec_id="toy-xor/1", fallback=CodecChoice(codec_id="toy-xor/1")))
    with pytest.raises(ValueError, match="fallback"):
        write_archive(tmp_path / "a.jbr", [rec], assign=bad)


def test_reading_delta_without_base_or_with_wrong_base(tmp_path: Path) -> None:
    a = make_record("a", "float32", (64,), seed=1)
    write_archive(tmp_path / "full.jbr", [a])
    write_archive(tmp_path / "other.jbr", [make_record("a", "float32", (64,), seed=9)])
    with Archive.open(tmp_path / "full.jbr") as base:
        write_archive(tmp_path / "d.jbr", [make_record("a", "float32", (64,), seed=2)], assign=delta_assign, base=base)
    with Archive.open(tmp_path / "d.jbr") as d, pytest.raises(MissingBaseError, match="'a'"):
        d.read("a")
    with Archive.open(tmp_path / "other.jbr") as other, pytest.raises(BaseMismatchError):
        Archive.open(tmp_path / "d.jbr", base=other)


def test_delta_archive_opened_without_its_base_cannot_be_a_base(tmp_path: Path) -> None:
    a = make_record("a", "float32", (8,))
    write_archive(tmp_path / "full.jbr", [a])
    with Archive.open(tmp_path / "full.jbr") as base:
        write_archive(tmp_path / "d.jbr", [a], assign=delta_assign, base=base)
    with Archive.open(tmp_path / "d.jbr") as d, pytest.raises(BaseMismatchError):
        write_archive(tmp_path / "e.jbr", [a], assign=delta_assign, base=d)
    assert not (tmp_path / "e.jbr").exists()


def test_default_assigner_is_default(tmp_path: Path) -> None:
    write_archive(tmp_path / "none.jbr", records(), assign=None)
    write_archive(tmp_path / "default.jbr", records(), assign=DefaultAssigner())
    assert (tmp_path / "none.jbr").read_bytes() == (tmp_path / "default.jbr").read_bytes()
