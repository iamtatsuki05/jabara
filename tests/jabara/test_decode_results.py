from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from jabara.assign import Assigner, CodecChoice
from jabara.bench import compare
from jabara.codecs import Codec, register_codec
from jabara.container import Archive, write_archive
from jabara.types import DTYPE_ITEMSIZE, FLOAT_DTYPES, TensorMeta, TensorRecord
from tests.jabara.conftest import FLOAT_NP, make_record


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
