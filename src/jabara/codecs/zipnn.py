"""zipnn/1: the `zipnn` package behind the codec interface."""

from __future__ import annotations

from typing import Any

from jabara.codecs.base import Codec
from jabara.codecs.registry import register_codec
from jabara.errors import MissingDependencyError, UnsupportedDtypeError
from jabara.types import TensorMeta

ZIPNN_DTYPES = frozenset({"float16", "bfloat16", "float32"})


def _zipnn(dtype: str) -> Any:
    try:
        from zipnn import ZipNN
    except ImportError as e:
        raise MissingDependencyError("codec zipnn/1 needs the zipnn package: pip install 'jabara[zipnn]'") from e
    # One instance per call and one thread: the container already runs chunks in parallel.
    return ZipNN(method="zstd", input_format="byte", bytearray_dtype=dtype, threads=1)


@register_codec
class ZipNNCodec(Codec):
    """Lossless. Handles float16, bfloat16 and float32; any other dtype raises `UnsupportedDtypeError`.

    The third-party `zipnn` package is imported on first use. It imports torch, so the first call loads torch into
    the process, and torch's `torch.jit.script` `FutureWarning` comes from that import.
    """

    id = "zipnn/1"
    lossless = True

    def _check(self, meta: TensorMeta) -> None:
        if meta.dtype not in ZIPNN_DTYPES:
            raise UnsupportedDtypeError(f"{self.id} handles {sorted(ZIPNN_DTYPES)}, got {meta.dtype}")

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        """Return the chunk compressed with `zipnn`. Raises `UnsupportedDtypeError` for a dtype other than float16,
        bfloat16, and float32, and `MissingDependencyError` if the `zipnn` package is not installed.
        """
        self._check(meta)
        if not len(data):
            return b""
        # zipnn byte-reorders its input in place, so it gets a private copy.
        return bytes(_zipnn(meta.dtype).compress(bytearray(data)))

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        """Return the chunk decompressed with `zipnn`. Raises the same errors as `encode`."""
        self._check(meta)
        if not raw_length:
            return b""
        return bytes(_zipnn(meta.dtype).decompress(bytes(payload)))
