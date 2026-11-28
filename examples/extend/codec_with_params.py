"""A codec with a validated parameter: zlib from the standard library, with its compression level as a `Params`."""

import tempfile
import zlib
from pathlib import Path

import numpy as np
from pydantic import BaseModel, JsonValue, ValidationError

from jabara.assign import CodecChoice, UniformAssigner
from jabara.codecs import Codec, register_codec
from jabara.container import Archive, write_archive
from jabara.types import TensorMeta, TensorRecord


@register_codec
class ZlibCodec(Codec):
    id = "zlib/1"
    lossless = True

    class Params(BaseModel, frozen=True, extra="forbid"):
        level: int = 6

    params: Params

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return zlib.compress(data, self.params.level)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        return zlib.decompress(payload)


weights = np.random.default_rng(0).standard_normal((64, 64)).astype("<f4")
record = TensorRecord(TensorMeta(name="w", dtype="float32", shape=weights.shape), weights)
assign = UniformAssigner(CodecChoice(codec_id="zlib/1", params={"level": 9}))
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "checkpoint.jbr"
    write_archive(path, [record], assign=assign)
    with Archive.open(path) as archive:
        assert archive.read("w") == weights.tobytes()
        # The index records the parameters, so a reader decodes without being told them.
        assert archive.index_by_name["w"].params == {"level": 9}
    # `Params` refuses an unknown or ill-typed parameter, when write_archive builds the codec for the tensor.
    bad_params: list[dict[str, JsonValue]] = [{"lvl": 9}, {"level": "high"}]
    for bad in bad_params:
        try:
            write_archive(
                Path(tmp) / "bad.jbr", [record], assign=UniformAssigner(CodecChoice(codec_id="zlib/1", params=bad))
            )
        except ValidationError:
            pass
        else:
            raise AssertionError(f"{bad} was accepted")
