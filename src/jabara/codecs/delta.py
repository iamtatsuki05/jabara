"""Lossless delta codecs: `xor-delta/1` and `sub-delta/1`."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, JsonValue

from jabara.codecs._references import LMC, ULPACK, ZIPNN_PAPER
from jabara.codecs.base import Codec, Reference
from jabara.codecs.registry import get_codec, register_codec
from jabara.errors import MissingBaseError, UnsupportedDtypeError
from jabara.types import DTYPE_ITEMSIZE, TensorMeta

Array = np.ndarray[Any, Any]
# numpy's widest unsigned integer, uint64.
_MAX_ITEMSIZE = 8
_SUB_DTYPES = frozenset(d for d, size in DTYPE_ITEMSIZE.items() if size <= _MAX_ITEMSIZE)


class DeltaParams(BaseModel, frozen=True, extra="forbid"):
    """`inner` is the id of the lossless codec that codes the difference, and `inner_params` are its parameters. The
    inner codec must not need a base.
    """

    #: The id of the lossless codec that codes the difference.
    inner: str = "bytegroup-zstd/1"
    #: The parameters of the inner codec.
    inner_params: dict[str, JsonValue] = {}


class _DeltaCodec(Codec):
    lossless = True
    needs_ref = True
    Params = DeltaParams
    params: DeltaParams

    def __init__(self, params: BaseModel | None = None) -> None:
        super().__init__(params)
        self._inner = get_codec(self.params.inner, self.params.inner_params)
        if not self._inner.lossless or self._inner.needs_ref:
            raise ValueError(f"{self.id}: inner codec {self.params.inner} must be lossless and must not need a ref")

    def _diff(self, data: Array, ref: Array) -> Array:
        raise NotImplementedError

    def _undiff(self, diff: Array, ref: Array) -> Array:
        raise NotImplementedError

    def _view(self, buf: memoryview | bytes | bytearray, meta: TensorMeta) -> Array:
        return np.frombuffer(buf, dtype=np.uint8)

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        if ref is None:
            raise MissingBaseError(f"{self.id} needs a ref chunk")
        if len(ref) != len(data):
            raise ValueError(f"{self.id}: ref has {len(ref)} bytes, data has {len(data)}")
        diff = self._diff(self._view(data, meta), self._view(ref, meta))
        return self._inner.encode(diff.view(np.uint8).data, meta)

    def decode(
        self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None
    ) -> memoryview:
        if ref is None:
            raise MissingBaseError(f"{self.id} needs a ref chunk")
        if len(ref) != raw_length:
            raise ValueError(f"{self.id}: ref has {len(ref)} bytes, expected {raw_length}")
        diff = self._view(self._inner.decode(payload, meta, raw_length), meta)
        return self._undiff(diff, self._view(ref, meta)).view(np.uint8).data


@register_codec
class XorDeltaCodec(_DeltaCodec):
    """Codes the bitwise XOR of the chunk and the same chunk of the base, with the inner codec. Accepts every dtype."""

    id = "xor-delta/1"
    # ZipNN codes the delta of two models as their XOR; LMC studies the XOR of consecutive checkpoint snapshots.
    references = (Reference(relation="related", work=ZIPNN_PAPER), Reference(relation="related", work=LMC))

    def _diff(self, data: Array, ref: Array) -> Array:
        return data ^ ref

    def _undiff(self, diff: Array, ref: Array) -> Array:
        return diff ^ ref


@register_codec
class SubDeltaCodec(_DeltaCodec):
    """Codes the wrap-around difference of the chunk and the base chunk, read as unsigned integers of the item size,
    with the inner codec. `complex128` raises `UnsupportedDtypeError`.
    """

    id = "sub-delta/1"
    dtypes = _SUB_DTYPES
    # ULPack differences the bit patterns of a checkpoint and a reference checkpoint as integers (after mapping
    # them to monotonic keys, which this codec does not).
    references = (Reference(relation="related", work=ULPACK),)

    def _view(self, buf: memoryview | bytes | bytearray, meta: TensorMeta) -> Array:
        if meta.dtype not in self.dtypes:
            raise UnsupportedDtypeError(f"{self.id}: no unsigned integer of {meta.itemsize} bytes for {meta.dtype}")
        return np.frombuffer(buf, dtype=f"<u{meta.itemsize}")

    def _diff(self, data: Array, ref: Array) -> Array:
        return data - ref

    def _undiff(self, diff: Array, ref: Array) -> Array:
        return diff + ref
