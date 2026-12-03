"""The weight file of a Core ML ML program: `Data/com.apple.CoreML/weights/weight.bin` in an `.mlpackage`, read with
`struct` alone. See DESIGN.md.

The file is a 64-byte header (the number of blobs, a uint32, and the version, 2), then per blob a 64-byte record (the
sentinel `0xDEADBEEF`, the blob's data type, its size, and its offset) and its bytes, each at an offset aligned to 64.
The program in `model.mlmodel` refers to a blob by the offset of its record, so Jabara names each blob
`blob/<offset>` by that offset, a flat tensor of its data type; any other type (fewer than 8 bits, as a palettized or
quantized weight has, or an 8-bit float) is kept as `uint8` bytes.
A `weight.bin` that `torch.save` wrote is a zip; the registry tells the two apart by their first bytes.
"""

from __future__ import annotations

__all__ = [
    "CoreMl",
]

import struct
from collections.abc import Iterable
from pathlib import Path
from typing import BinaryIO

from pydantic import JsonValue

from jabara.errors import ArchiveFormatError
from jabara.formats import splice
from jabara.formats.base import CheckpointFormat, Split, TensorBytes
from jabara.formats.registry import register_format
from jabara.formats.splice import Span
from jabara.types import DTYPE_ITEMSIZE

_HEADER = _RECORD = _ALIGN = 64
_VERSION = 2
_SENTINEL = 0xDEADBEEF
# Blob data types whose bytes are a plain little-endian array, by Jabara's dtype name.
_DTYPES = {
    1: "float16",
    2: "float32",
    3: "uint8",
    4: "int8",
    5: "bfloat16",
    6: "int16",
    7: "uint16",
    14: "int32",
    15: "uint32",
}


@register_format
class CoreMl(CheckpointFormat):
    """The `weight.bin` of a Core ML ML program: each blob is a tensor, the header and the records stay."""

    kind = "coreml-weights"
    names = ("weight.bin",)
    in_directory = ()
    frameworks = (("Core ML (an ML program's .mlpackage)", "Data/com.apple.CoreML/weights/weight.bin"),)

    def claims(self, head: bytes) -> bool:
        return len(head) >= _HEADER + _RECORD and struct.unpack_from("<I", head, _HEADER)[0] == _SENTINEL

    def split(self, path: Path) -> Split:
        raw = splice.open_map(path, "a Core ML weight file")

        def bad(msg: str) -> ArchiveFormatError:
            return ArchiveFormatError(f"{path}: not a Core ML weight file that Jabara reads: {msg}")

        if len(raw) < _HEADER:
            raise bad("it is shorter than its header")
        count, version = struct.unpack_from("<II", raw, 0)
        if version != _VERSION:
            raise bad(f"version {version}; Jabara reads version {_VERSION}")
        spans = []
        at = _HEADER
        for i in range(count):  # each blob moves `at` on by at least a record, so a hostile count runs out of file
            if at + _RECORD > len(raw):
                raise bad(f"the record of blob {i} runs past the end of the file")
            sentinel, kind, size, offset = struct.unpack_from("<IIQQ", raw, at)
            if sentinel != _SENTINEL:
                raise bad(f"the record of blob {i} has no sentinel")
            if offset < at + _RECORD or offset + size > len(raw):
                raise bad(f"blob {i} does not sit after its record inside the file")
            dtype = _DTYPES.get(kind)
            shape = [size // DTYPE_ITEMSIZE[dtype]] if dtype else []
            spans.append(Span(offset, offset + size, splice.tensor_meta(f"blob/{at}", dtype, shape, size, "weight")))
            at = offset + size + -(offset + size) % _ALIGN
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
