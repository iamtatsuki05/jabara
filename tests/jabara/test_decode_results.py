from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from jabara.assign import Assigner, CodecChoice
from jabara.bench import compare
from jabara.codecs import Codec, get_codec, register_codec
from jabara.container import Archive, write_archive
from jabara.types import DTYPE_ITEMSIZE, FLOAT_DTYPES, TensorMeta, TensorRecord
from tests.jabara.conftest import FLOAT_NP, make_record
from tests.jabara.test_lossless_codecs import traced_peak


class Fixed(Assigner):
    def __init__(self, choice: CodecChoice) -> None:
        self.choice = choice

    def choose(self, meta: TensorMeta) -> CodecChoice:
        return self.choice


class _Identity(Codec):
    """Stores the chunk as it is and decodes to the kind of buffer named by `kind`."""

    lossless = True
    kind: Literal["bytes", "bytearray", "memoryview"]

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return bytes(data)

    def decode(
        self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None
    ) -> bytes | bytearray | memoryview:
        if self.kind == "bytes":
            return bytes(payload)
        if self.kind == "bytearray":
            return bytearray(payload)
        out = np.frombuffer(bytes(payload), dtype=np.uint8).copy()
        return out.data


@register_codec
class ReturnsBytes(_Identity):
    id = "toy-returns-bytes/1"
    kind = "bytes"


@register_codec
class ReturnsBytearray(_Identity):
    id = "toy-returns-bytearray/1"
    kind = "bytearray"


@register_codec
class ReturnsMemoryview(_Identity):
    id = "toy-returns-memoryview/1"
    kind = "memoryview"


@pytest.mark.parametrize("codec_id", [ReturnsBytes.id, ReturnsBytearray.id, ReturnsMemoryview.id])
@pytest.mark.parametrize("threads", [1, 4])
def test_a_codec_may_decode_to_bytes_bytearray_or_memoryview(tmp_path: Path, codec_id: str, threads: int) -> None:
    recs = [make_record("a", "float32", (3001,), seed=1), make_record("b", "bfloat16", (2002,), seed=2)]
    assign = Fixed(CodecChoice(codec_id=codec_id))
    write_archive(tmp_path / "a.jbr", recs, assign=assign, chunk_size=1000, threads=threads)
    with Archive.open(tmp_path / "a.jbr") as ar:
        assert [ar.read(r.meta.name, threads=threads) for r in recs] == [bytes(r.data) for r in recs]
        ar.verify(threads=threads)
    report = compare(recs, {"c": assign}, threads=threads, repeats=2)
    assert all(row.bit_exact for row in report.rows)


# The chunk size is 1000 bytes, so these counts put the end of a tensor before, on, and after a chunk boundary of a
# 4-byte item.
COUNTS = [1, 249, 250, 251, 500, 1001]
LOSSY = ["quant8-linear/1", "quant8-log/1"]
CODECS = ["raw/1", "zstd/1", "bytegroup-zstd/1", "xor-delta/1", "sub-delta/1", *LOSSY]


def accepts(codec_id: str, dtype: str) -> bool:
    if codec_id in LOSSY:
        return dtype in FLOAT_DTYPES
    return not (codec_id == "sub-delta/1" and DTYPE_ITEMSIZE[dtype] > 8)


@pytest.mark.parametrize("codec_id", CODECS)
def test_archives_are_the_same_bytes_for_every_thread_count(tmp_path: Path, codec_id: str) -> None:
    # Every pool codec writes the same archive, and reads the same bytes, at 1, 2, 4, and 8 threads, whichever kind
    # of buffer its decode returns.
    dtypes = [d for d in DTYPE_ITEMSIZE if accepts(codec_id, d)]
    recs = [_record(f"{d}-{n}", d, n, seed=i + n) for i, d in enumerate(dtypes) for n in COUNTS]
    base = [TensorRecord(r.meta, _perturb(r)) for r in recs]
    write_archive(tmp_path / "base.jbr", base, chunk_size=1000)
    choice = CodecChoice(codec_id=codec_id, fallback=CodecChoice(codec_id="zstd/1"))
    files, reads = {}, {}
    with Archive.open(tmp_path / "base.jbr") as base_ar:
        for threads in (1, 2, 4, 8):
            path = tmp_path / f"{threads}.jbr"
            write_archive(
                path, recs, assign=Fixed(choice), chunk_size=1000, threads=threads, base=base_ar, allow_lossy=True
            )
            files[threads] = path.read_bytes()
            with Archive.open(path, base=base_ar) as ar:
                reads[threads] = [ar.read(r.meta.name, threads=threads) for r in recs]
                ar.verify(threads=threads)
    assert len(set(files.values())) == 1
    assert all(r == reads[1] for r in reads.values())
    if codec_id not in LOSSY:
        assert reads[1] == [bytes(r.data) for r in recs]


def _perturb(rec: TensorRecord) -> bytes:
    arr = np.frombuffer(bytes(rec.data), dtype=np.uint8).copy()
    arr[::7] ^= 0x35
    return arr.tobytes()


def _record(name: str, dtype: str, count: int, seed: int) -> TensorRecord:
    # Finite floats for the quantizers; make_record fills the other dtypes with random bytes.
    if dtype in FLOAT_NP:
        values = np.random.default_rng(seed).standard_normal(count) * 0.02
        return TensorRecord(
            TensorMeta(name=name, dtype=dtype, shape=(count,)), values.astype(FLOAT_NP[dtype]).tobytes()
        )
    return make_record(name, dtype, (count,), seed=seed)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_linear_quantizer_decode_writes_the_chunk_once(dtype: str) -> None:
    # The output (n bytes) and the codes that feed the table lookup (n / itemsize bytes). A `tobytes` copy of the
    # output would add another n, which is more than the slack; the bound is on bytes allocated, not on time.
    rec = _record("t", dtype, 1 << 20, seed=4)
    codec = get_codec("quant8-linear/1")
    payload = codec.encode(memoryview(bytes(rec.data)), rec.meta)
    n = len(rec.data)
    out, peak = traced_peak(lambda: codec.decode(memoryview(payload), rec.meta, n))
    assert isinstance(out, memoryview) and len(out) == n
    assert peak <= n + n // rec.meta.itemsize + (128 << 10), (peak, n)


PAYLOAD_DIGESTS = {
    "raw/1": "6af17140e5cf16b8f37a6646ad41e77a6940c5550a08073f617f6d0eb5dce039",
    "zstd/1": "6af17140e5cf16b8f37a6646ad41e77a6940c5550a08073f617f6d0eb5dce039",
    "bytegroup-zstd/1": "4ae89118a4757017d3ba288b2f3b6670549eb76a67e25d681ec78e7ca57007cb",
    "xor-delta/1": "2c3cc91a0a8595099ce30979748697d697b85fe984e91aabc2a88ce26ea26bdf",
    "sub-delta/1": "59831bf4ce2d3e5ebe415428e9f15fd72603229529d92afe5ee01555c2860627",
    "quant8-linear/1": "a182502bb17c960ef23471538ebb797f2ecb03c9d7e811e4a16ac45a003b8a51",
}


def payload_digest(codec_id: str) -> str:
    codec = get_codec(codec_id)
    digest = hashlib.sha256()
    for dtype in [d for d in DTYPE_ITEMSIZE if accepts(codec_id, d)]:
        for count in COUNTS:
            rec = _record(f"{dtype}-{count}", dtype, count, seed=count)
            data = bytes(rec.data)
            ref = memoryview(_perturb(rec)) if codec.needs_ref else None
            digest.update(codec.encode(memoryview(data), rec.meta, ref))
    return digest.hexdigest()


@pytest.mark.parametrize("codec_id", list(PAYLOAD_DIGESTS))
def test_payload_bytes_are_pinned(monkeypatch: pytest.MonkeyPatch, codec_id: str) -> None:
    # The digest covers the payloads of one codec over every supported dtype and chunk length, with Zstandard replaced
    # by the identity so that it depends on Jabara's layout and arithmetic only, not on the zstandard version. A change
    # of a payload's bytes makes the archives of earlier versions differ from the new ones: change the codec id (the
    # version) with it, then update the digest. `quant8-log/1` is left out: its grid comes from `log` and `exp`, which
    # differ in the last bit between platforms (the decoder uses neither, so archives still read everywhere).
    monkeypatch.setattr("jabara.codecs.builtin._zstd_compress", lambda data, level: bytes(data))
    monkeypatch.setattr("jabara.codecs.quant._zstd_compress", lambda data, level: bytes(data))
    assert payload_digest(codec_id) == PAYLOAD_DIGESTS[codec_id]


SHAPES = ["float32", "two-dimensional", "strided", "ndarray", "list"]


def _shaped(shape: str, payload: memoryview) -> object:
    raw = bytearray(payload)
    if shape == "float32":
        return np.frombuffer(raw, dtype=np.float32).data
    if shape == "two-dimensional":
        return np.frombuffer(raw, dtype=np.uint8).reshape(2, -1).data
    if shape == "strided":
        return np.frombuffer(raw + raw, dtype=np.uint8)[::2].data
    if shape == "ndarray":
        return np.frombuffer(raw, dtype=np.uint8)
    return list(raw)


class _Shaped(Codec):
    """Decodes to the kind of result named by the class attribute `shape`; `"good"` decodes to `bytes`."""

    shape = "good"

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return bytes(data)

    def decode(
        self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None
    ) -> bytes | bytearray | memoryview:
        if self.shape == "good":
            return bytes(payload)
        return _shaped(self.shape, payload)  # type: ignore[return-value]


@register_codec
class ShapedLossless(_Shaped):
    id = "toy-shaped-lossless/1"
    lossless = True


@register_codec
class ShapedLossy(_Shaped):
    id = "toy-shaped-lossy/1"
    lossless = False


PROBLEMS = {
    "float32": "format 'f'",
    "two-dimensional": "2 dimension",
    "strided": "not contiguous",
    "ndarray": "ndarray",
    "list": "list",
}


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_decode_result_of_the_wrong_shape_raises_type_error_on_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str, threads: int
) -> None:
    monkeypatch.setattr(ShapedLossy, "shape", shape)
    recs = [make_record("a", "float32", (3001,), seed=1)]
    assign = Fixed(CodecChoice(codec_id=ShapedLossy.id))
    with pytest.raises(TypeError, match=rf"{ShapedLossy.id}.*{PROBLEMS[shape]}"):
        write_archive(tmp_path / "a.jbr", recs, assign=assign, chunk_size=1000, threads=threads, allow_lossy=True)


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_decode_result_of_the_wrong_shape_raises_type_error_on_read_not_checksum_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str, threads: int
) -> None:
    recs = [make_record("a", "float32", (3001,), seed=1)]
    assign = Fixed(CodecChoice(codec_id=ShapedLossless.id))
    write_archive(tmp_path / "a.jbr", recs, assign=assign, chunk_size=1000, threads=threads)
    monkeypatch.setattr(ShapedLossless, "shape", shape)
    with Archive.open(tmp_path / "a.jbr") as ar:
        with pytest.raises(TypeError, match=rf"{ShapedLossless.id}.*{PROBLEMS[shape]}"):
            ar.read("a", threads=threads)
        with pytest.raises(TypeError, match=ShapedLossless.id):
            ar.verify(threads=threads)


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_decode_result_of_the_wrong_shape_raises_type_error_in_compare(
    monkeypatch: pytest.MonkeyPatch, shape: str, threads: int
) -> None:
    monkeypatch.setattr(ShapedLossless, "shape", shape)
    recs = [make_record("a", "float32", (3001,), seed=1)]
    assign = Fixed(CodecChoice(codec_id=ShapedLossless.id))
    with pytest.raises(TypeError, match=rf"{ShapedLossless.id}.*{PROBLEMS[shape]}"):
        compare(recs, {"c": assign}, threads=threads)


@register_codec
class ShapedWithThreads(_Shaped):
    id = "toy-shaped-with-threads/1"
    lossless = True

    def with_threads(self, threads: int) -> Codec | None:
        return type(self)(self.params)


@pytest.mark.parametrize("shape", SHAPES)
def test_a_codec_with_threads_of_its_own_gets_the_same_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    recs = [make_record("a", "float32", (3001,), seed=1)]
    write_archive(
        tmp_path / "a.jbr", recs, assign=Fixed(CodecChoice(codec_id=ShapedWithThreads.id)), chunk_size=1000, threads=4
    )
    monkeypatch.setattr(ShapedWithThreads, "shape", shape)
    with (
        Archive.open(tmp_path / "a.jbr") as ar,
        pytest.raises(TypeError, match=rf"{ShapedWithThreads.id}.*{PROBLEMS[shape]}"),
    ):
        ar.read("a", threads=4)


def test_the_result_check_copies_nothing() -> None:
    from jabara.container import _checked_result

    codec = get_codec("zstd/1")
    n = 8 << 20
    for out in (bytes(n), bytearray(n), np.empty(n, dtype=np.uint8).data):
        checked, peak = traced_peak(lambda out=out: _checked_result(codec, out, "t"))  # type: ignore[misc]
        assert checked is out
        assert peak < n // 64, peak
