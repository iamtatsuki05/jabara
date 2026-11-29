"""A codec: split each tensor into byte planes and compress every plane with lzma from the standard library."""

import lzma
import struct
import tempfile
from pathlib import Path

import numpy as np

from jabara.assign import CodecChoice, UniformAssigner
from jabara.codecs import Codec, register_codec
from jabara.container import Archive, write_archive
from jabara.types import TensorMeta, TensorRecord


@register_codec
class ByteGroupLzma(Codec):
    id = "bytegroup-lzma/1"
    lossless = True

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        planes = np.frombuffer(data, dtype=np.uint8).reshape(-1, meta.itemsize).T
        packed = [lzma.compress(plane.tobytes()) for plane in planes]
        return struct.pack(f"<{len(packed)}Q", *map(len, packed)) + b"".join(packed)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        size = meta.itemsize
        lengths = struct.unpack(f"<{size}Q", payload[: 8 * size])
        out, pos = np.empty((size, raw_length // size), dtype=np.uint8), 8 * size
        for i, n in enumerate(lengths):
            out[i] = np.frombuffer(lzma.decompress(payload[pos : pos + n]), dtype=np.uint8)
            pos += n
        return np.transpose(out).tobytes()


weights = np.random.default_rng(0).standard_normal((64, 64)).astype("<f4")
record = TensorRecord(TensorMeta(name="w", dtype="float32", shape=weights.shape), weights)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "checkpoint.jbr"
    write_archive(path, [record], assign=UniformAssigner(CodecChoice(codec_id=ByteGroupLzma.id)))
    with Archive.open(path) as archive:
        assert archive.read("w") == weights.tobytes()
