"""MindSpore checkpoints, the `*.ckpt` files of `mindspore.save_checkpoint`, read with the protocol buffer wire format
alone. See DESIGN.md.

The file is a `Checkpoint` message: a run of `value` fields (1), each a tag (1, the parameter's name) and a
`TensorProto` (2) with its dimensions (1), its type as text (2, such as `Float32`), and its bytes (3,
`tensor_content`). MindSpore writes a parameter of more than 512 MiB as several values with one tag, each holding a
part of its bytes; Jabara names them `<tag>/0`, `<tag>/1`, and so on, each a flat tensor. A file saved with
`crc_check=True` ends in `crc_num` and the CRC-32 of the rest, as 10 big-endian bytes. A `.ckpt` from PyTorch
Lightning is a zip; the registry tells the two apart by their first bytes.
"""

from __future__ import annotations

__all__ = [
    "MindSpore",
]

import mmap
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import BinaryIO

from pydantic import JsonValue

from jabara.errors import ArchiveFormatError
from jabara.formats import _protobuf as pb
from jabara.formats import splice
from jabara.formats.base import CheckpointFormat, Split, TensorBytes
from jabara.formats.registry import register_format
from jabara.formats.splice import Span
from jabara.types import DTYPE_ITEMSIZE

_DTYPES = {
    "Float16": "float16",
    "Float32": "float32",
    "Float64": "float64",
    "BFloat16": "bfloat16",
    "Int8": "int8",
    "UInt8": "uint8",
    "Int16": "int16",
    "UInt16": "uint16",
    "Int32": "int32",
    "UInt32": "uint32",
    "Int64": "int64",
    "UInt64": "uint64",
    "Bool": "bool",
}
# The names MindSpore's optimizers give their state: `moment1.<parameter>` and so on.
_ROLES = {"moment1": "adam_m", "adam_m": "adam_m", "moment2": "adam_v", "adam_v": "adam_v", "moments": "momentum"}
_VALUE, _TAG, _TENSOR = 1, 1, 2
_DIMS, _TYPE, _CONTENT = 1, 2, 3
_CRC_MARK, _CRC_TRAILER = b"crc_num", 17


def _values(raw: mmap.mmap, end: int, bad: pb.Bad) -> list[tuple[str, str | None, list[int], int, int]]:
    """Each value with a tensor: its tag, dtype, dimensions, and the span of its bytes, in file order."""
    found = []
    for value in pb.fields(raw, 0, end, bad):
        if value.number != _VALUE or value.wire != pb.BYTES:
            raise bad(f"it holds field {value.number}, which a MindSpore checkpoint does not")
        tag, tensor = "", None
        for f in pb.fields(raw, value.start, value.end, bad):
            if f.number == _TAG:
                tag = pb.text(raw, f, bad)
            elif f.number == _TENSOR and f.wire == pb.BYTES:
                tensor = f
        if tensor is None:  # a map parameter: it stays in the remainder
            continue
        dtype, content = None, None
        dims: list[int] = []
        for f in pb.fields(raw, tensor.start, tensor.end, bad):
            if f.number == _DIMS:
                pb.dimensions(raw, f, bad, dims)
            elif f.number == _TYPE:
                dtype = _DTYPES.get(pb.text(raw, f, bad))
            elif f.number == _CONTENT and f.wire == pb.BYTES:
                content = (f.start, f.end)
        if content is not None:
            found.append((tag, dtype, dims, *content))
    return found


@register_format
class MindSpore(CheckpointFormat):
    """A MindSpore checkpoint: every parameter's `tensor_content` is a tensor, the protocol buffer around them stays."""

    kind = "mindspore"
    names = ("*.ckpt",)
    in_directory = ("*.ckpt",)
    frameworks = (("MindSpore (save_checkpoint)", "*.ckpt"),)

    def claims(self, head: bytes) -> bool:
        return head[:1] == b"\x0a"  # field 1, length-delimited: the first value

    def split(self, path: Path) -> Split:
        raw = splice.open_map(path, "a MindSpore checkpoint")

        def bad(msg: str) -> ArchiveFormatError:
            return ArchiveFormatError(f"{path}: not a MindSpore checkpoint that Jabara reads: {msg}")

        end, lossless_only = len(raw), ""
        if raw[end - _CRC_TRAILER : end - _CRC_TRAILER + len(_CRC_MARK)] == _CRC_MARK:
            end -= _CRC_TRAILER
            lossless_only = (
                "it ends in a CRC-32 of its tensors (save_checkpoint(crc_check=True)) that MindSpore checks"
            )
        values = _values(raw, end, bad)
        parts = Counter(tag for tag, *_ in values)
        seen: Counter[str] = Counter()
        spans = []
        for tag, dtype, dims, start, stop in values:
            role = _ROLES.get(tag.split(".", 1)[0], "weight")
            if parts[tag] == 1:
                meta = splice.tensor_meta(tag, dtype, dims, stop - start, role)
            else:  # one part of a parameter that MindSpore cut up
                flat = [(stop - start) // DTYPE_ITEMSIZE[dtype]] if dtype else []
                meta = splice.tensor_meta(f"{tag}/{seen[tag]}", dtype, flat, stop - start, role)
                seen[tag] += 1
            spans.append(Span(start, stop, meta))
        return Split(*splice.cut(path, raw, spans), lossless_only=lossless_only)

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
