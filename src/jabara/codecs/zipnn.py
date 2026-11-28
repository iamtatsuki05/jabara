"""zipnn/1: the `zipnn` package behind the codec interface."""

from __future__ import annotations

import copy
import threading
import warnings
from typing import Any

from pydantic import BaseModel

from jabara.codecs.base import Codec
from jabara.codecs.registry import register_codec
from jabara.errors import MissingDependencyError, UnsupportedDtypeError
from jabara.types import TensorMeta

ZIPNN_DTYPES = frozenset({"float16", "bfloat16", "float32"})


_ZIPNN: Any = None
# `warnings.catch_warnings` is not thread-safe, so two threads must not run the filtered import at once.
_IMPORT_LOCK = threading.Lock()


def _zipnn_class() -> Any:
    """The `ZipNN` class, imported on the first call and kept. Only that import runs under a warnings filter.

    Threads that race on the first call take the lock in turn; the first imports, the others find the class.
    A failed import is not kept, so the next call tries again.
    """
    global _ZIPNN
    if _ZIPNN is None:
        with _IMPORT_LOCK:
            if _ZIPNN is None:
                try:
                    # Importing zipnn imports torch, whose `torch.jit.script` FutureWarning is not the caller's to act on.
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message=r".*torch\.jit\.script", category=FutureWarning)
                        from zipnn import ZipNN
                except ImportError as e:
                    raise MissingDependencyError(
                        "codec zipnn/1 needs the zipnn package; "
                        'install the zipnn extra (add --extra zipnn to your "uv sync --no-dev" command, or run pip install ".[zipnn]")'
                    ) from e
                _ZIPNN = ZipNN
    return _ZIPNN


def _zipnn(dtype: str, threads: int) -> Any:
    # One instance per call: ZipNN keeps the header of the call in progress on the instance.
    return _zipnn_class()(method="zstd", input_format="byte", bytearray_dtype=dtype, threads=threads)


@register_codec
class ZipNNCodec(Codec):
    """Lossless. Handles float16, bfloat16 and float32; any other dtype raises `UnsupportedDtypeError`.

    The third-party `zipnn` package is imported on first use. It imports torch, so the first call loads torch into
    the process, and torch's `torch.jit.script` `FutureWarning` comes from that import; the import hides it.

    `zipnn` holds the GIL for a whole call and runs the call on threads of its own, so the container's thread pool
    cannot run two chunks at once. `with_threads` hands it the caller's thread budget instead; the bytes it writes
    are the same for every thread count. An instance from `get_codec` uses one thread.
    """

    id = "zipnn/1"
    lossless = True

    def __init__(self, params: BaseModel | None = None, *, threads: int = 1) -> None:
        super().__init__(params)
        self.threads = threads

    def with_threads(self, threads: int) -> ZipNNCodec:
        """Return a copy that runs each `zipnn` call on `threads` threads."""
        codec = copy.copy(self)
        codec.threads = threads
        return codec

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
        # zipnn 0.5 reorders the bits of float32 and bfloat16 input in place, even through a read-only buffer, so
        # those get a private copy. It leaves float16 input as it is. It reads the length of a typed view in items.
        buf = data.cast("B") if meta.dtype == "float16" else bytearray(data)
        return bytes(_zipnn(meta.dtype, self.threads).compress(buf))

    def decode(
        self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None
    ) -> bytes | bytearray:
        """Return the chunk decompressed with `zipnn`. Raises the same errors as `encode`."""
        self._check(meta)
        if not raw_length:
            return b""
        out: bytearray = _zipnn(meta.dtype, self.threads).decompress(payload)
        return out
