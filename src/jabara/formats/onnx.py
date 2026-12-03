"""ONNX models and the files that hold their external data, read with the protocol buffer wire format alone. See
DESIGN.md.

An ONNX model is a `ModelProto`; its graph (field 7) lists the weights as initializers (field 5), each a `TensorProto`
with its dimensions (1), data type (2), name (8), and bytes: `raw_data` (9), or `external_data` (13) that names a
file, an offset, and a length when `data_location` (14) is 1. Jabara takes the `raw_data` of each initializer of the
main graph as a tensor; every other byte (the graph, the typed `float_data` fields, the tensors of nodes and
subgraphs) stays as it is. An external data file is the bytes of its tensors back to back; its tensors are the ones
that the model next to it places in it.
"""

from __future__ import annotations

__all__ = [
    "Onnx",
    "OnnxData",
]

import math
import mmap
from collections.abc import Iterable
from pathlib import Path
from typing import BinaryIO, NamedTuple

from pydantic import JsonValue

from jabara.errors import ArchiveFormatError
from jabara.formats import _protobuf as pb
from jabara.formats import splice
from jabara.formats.base import CheckpointFormat, Split, TensorBytes
from jabara.formats.registry import register_format
from jabara.formats.splice import Span
from jabara.types import DTYPE_ITEMSIZE

# TensorProto.DataType values whose bytes are a plain little-endian array, by Jabara's dtype name.
_DTYPES = {
    1: "float32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    9: "bool",
    10: "float16",
    11: "float64",
    12: "uint32",
    13: "uint64",
    16: "bfloat16",
}
_GRAPH, _INITIALIZER = 7, 5
_DIMS, _DATA_TYPE, _NAME, _RAW_DATA, _EXTERNAL_DATA, _DATA_LOCATION = 1, 2, 8, 9, 13, 14
_EXTERNAL = 1
_DATA_SUFFIXES = (".data", "_data")


class _Initializer(NamedTuple):
    name: str
    dtype: str | None
    shape: list[int]
    #: The span of `raw_data`, when the bytes are in the model.
    raw: tuple[int, int] | None
    #: `location`, `offset`, and `length` when the bytes are in an external data file.
    external: dict[str, str] | None


def _tensor(raw: mmap.mmap, field: pb.Field, number: int, bad: pb.Bad) -> _Initializer:
    name, dtype = f"initializer/{number}", None
    shape: list[int] = []
    raw_data = None
    entries: dict[str, str] = {}
    external = False
    for f in pb.fields(raw, field.start, field.end, bad):
        if f.number == _DIMS:
            pb.dimensions(raw, f, bad, shape)
        elif f.number == _DATA_TYPE and f.wire == pb.VARINT:
            dtype = _DTYPES.get(f.value)
        elif f.number == _NAME:
            name = pb.text(raw, f, bad)
        elif f.number == _RAW_DATA and f.wire == pb.BYTES:
            raw_data = (f.start, f.end)
        elif f.number == _DATA_LOCATION and f.wire == pb.VARINT:
            external = f.value == _EXTERNAL
        elif f.number == _EXTERNAL_DATA and f.wire == pb.BYTES:
            pair = {g.number: pb.text(raw, g, bad) for g in pb.fields(raw, f.start, f.end, bad) if g.number in (1, 2)}
            entries[pair.get(1, "")] = pair.get(2, "")
    return _Initializer(name, dtype, shape, raw_data, entries if external else None)


def _initializers(raw: mmap.mmap, bad: pb.Bad) -> list[_Initializer]:
    """The initializers of the model's main graph, in file order."""
    found: list[_Initializer] = []
    for graph in pb.fields(raw, 0, len(raw), bad):
        if graph.number != _GRAPH or graph.wire != pb.BYTES:
            continue
        for f in pb.fields(raw, graph.start, graph.end, bad):
            if f.number == _INITIALIZER and f.wire == pb.BYTES:
                found.append(_tensor(raw, f, len(found), bad))
    return found


@register_format
class Onnx(CheckpointFormat):
    """An ONNX model: the `raw_data` of each initializer of its graph is a tensor, every other byte stays."""

    kind = "onnx"
    names = ("*.onnx",)
    in_directory = ()
    frameworks = (("ONNX (onnx.save, torch.onnx.export)", "*.onnx"),)

    def split(self, path: Path) -> Split:
        raw = splice.open_map(path, "an ONNX model")

        def bad(msg: str) -> ArchiveFormatError:
            return ArchiveFormatError(f"{path}: not an ONNX model that Jabara reads: {msg}")

        spans = [
            Span(t.raw[0], t.raw[1], splice.tensor_meta(t.name, t.dtype, t.shape, t.raw[1] - t.raw[0], "weight"))
            for t in _initializers(raw, bad)
            if t.raw is not None
        ]
        return Split(*splice.cut(path, raw, spans))

    def join(
        self,
        source: dict[str, JsonValue],
        remainder: bytes,
        tensors: Iterable[TensorBytes],
        out: BinaryIO,
        *,
        exact: bool,
    ) -> None:
        splice.join(source, remainder, tensors, out, exact=exact)


@register_format
class OnnxData(CheckpointFormat):
    """The external data file of an ONNX model, named after the model: `model.onnx.data` or `model.onnx_data` next to
    `model.onnx`. Its tensors are the initializers that the model places in it, at the offsets the model gives."""

    kind = "onnx-data"
    names = tuple(f"*.onnx{suffix}" for suffix in _DATA_SUFFIXES)
    in_directory = ()
    frameworks = (("ONNX, external data (onnx.save_model(save_as_external_data=True))", "*.onnx.data, *.onnx_data"),)

    def split(self, path: Path) -> Split:
        raw = splice.open_map(path, "an ONNX external data file")
        model = path.with_name(next(path.name.removesuffix(s) for s in _DATA_SUFFIXES if path.name.endswith(s)))

        def bad(msg: str) -> ArchiveFormatError:
            return ArchiveFormatError(f"{path}: not the external data of {model.name} that Jabara reads: {msg}")

        if not model.is_file():
            raise bad("there is no such model next to it, and only the model says where each tensor sits")
        spans = []
        for t in _initializers(splice.open_map(model, "an ONNX model"), bad):
            if t.external is None or t.external.get("location") != path.name:
                continue
            try:
                offset = int(t.external.get("offset", "0"))
                length = int(t.external["length"]) if "length" in t.external else None
            except ValueError as e:
                raise bad(f"tensor {t.name!r} has an offset or a length that is not a number") from e
            if length is None:  # the whole tensor, as its type and shape give it
                if t.dtype is None or any(n < 0 for n in t.shape):
                    raise bad(f"tensor {t.name!r} gives no length, and its type has no fixed size")
                length = DTYPE_ITEMSIZE[t.dtype] * math.prod(t.shape)
            if offset < 0 or length < 0:
                raise bad(f"tensor {t.name!r} has a negative offset or length")
            spans.append(Span(offset, offset + length, splice.tensor_meta(t.name, t.dtype, t.shape, length, "weight")))
        if not spans:
            raise bad("the model places no tensor in this file")
        return Split(*splice.cut(path, raw, spans))

    def join(
        self,
        source: dict[str, JsonValue],
        remainder: bytes,
        tensors: Iterable[TensorBytes],
        out: BinaryIO,
        *,
        exact: bool,
    ) -> None:
        splice.join(source, remainder, tensors, out, exact=exact)
