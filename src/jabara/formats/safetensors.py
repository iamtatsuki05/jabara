"""Parse and rebuild safetensors files without the safetensors package. See DESIGN.md."""

from __future__ import annotations

__all__ = [
    "Safetensors",
    "read_safetensors",
]

import json
import mmap
import os
import struct
from collections.abc import Iterable
from math import prod
from pathlib import Path
from typing import Annotated, BinaryIO

from pydantic import BaseModel, JsonValue, NonNegativeInt, Strict, ValidationError

from jabara import _durable
from jabara.errors import ArchiveFormatError
from jabara.formats.base import CheckpointFormat, Split, TensorBytes
from jabara.formats.registry import register_format
from jabara.types import TensorMeta, TensorRecord

# The header length that starts the file: a little-endian uint64.
_LENGTH_BYTES = 8
_DTYPES = {
    "BOOL": "bool",
    "U8": "uint8",
    "I8": "int8",
    "U16": "uint16",
    "I16": "int16",
    "F16": "float16",
    "BF16": "bfloat16",
    "U32": "uint32",
    "I32": "int32",
    "F32": "float32",
    "U64": "uint64",
    "I64": "int64",
    "F64": "float64",
    "C64": "complex64",
}
# The other dtypes of the safetensors specification (`Dtype` in safetensors' tensor.rs), by bits per element. Jabara
# has no numeric type for them, so their bytes are kept as uint8.
_BYTES_ONLY_BITS = {
    "F4": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "F8_E5M2": 8,
    "F8_E4M3": 8,
    "F8_E8M0": 8,
    "F8_E4M3FNUZ": 8,
    "F8_E5M2FNUZ": 8,
}

# Strict ints: JSON floats and booleans are not sizes, as in the reference parser.
_Size = Annotated[NonNegativeInt, Strict()]


class _Entry(BaseModel, frozen=True):
    """One tensor's entry in the header, as the format defines it."""

    dtype: str
    shape: tuple[_Size, ...]
    data_offsets: tuple[_Size, _Size]


def read_safetensors(path: str | os.PathLike[str]) -> tuple[bytes, list[TensorRecord]]:
    """Return the header bytes of a safetensors file and its tensors in file order, backed by a memory map. A tensor
    of a dtype in the specification that Jabara has no type for (`F8_E4M3`, `F4`, ...) is a `uint8` record of its
    bytes with role `other`. Raises `ArchiveFormatError` if the file is not a valid safetensors file or holds a dtype
    outside the specification.
    """

    def bad(msg: str) -> ArchiveFormatError:
        return ArchiveFormatError(f"{path}: not a valid safetensors file: {msg}")

    with Path(path).open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size < _LENGTH_BYTES:
            raise bad("shorter than the 8-byte header length")
        (n,) = struct.unpack("<Q", f.read(_LENGTH_BYTES))
        if _LENGTH_BYTES + n > size:
            raise bad("header length exceeds the file size")
        header = f.read(n)
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        parsed = json.loads(header)
    except (ValueError, RecursionError) as e:
        raise bad(f"header is not JSON ({e!r})") from e
    if not isinstance(parsed, dict):
        raise bad("header is not a JSON object")

    data_start = 8 + n
    entries = []
    for name, info in parsed.items():
        if name == "__metadata__":
            if not isinstance(info, dict) or not all(type(v) is str for v in info.values()):
                raise bad("__metadata__ is not an object of strings")
            continue
        try:
            entry = _Entry.model_validate(info)
        except ValidationError as e:
            raise bad(f"tensor {name!r} has a malformed entry ({e})") from e
        begin, end = entry.data_offsets
        if entry.dtype in _DTYPES:
            meta = TensorMeta(name=name, dtype=_DTYPES[entry.dtype], shape=entry.shape, role="weight")
            nbytes = meta.nbytes
        elif entry.dtype in _BYTES_ONLY_BITS:
            meta = TensorMeta(name=name, dtype="uint8", shape=(end - begin,), role="other")
            bits = prod(entry.shape) * _BYTES_ONLY_BITS[entry.dtype]
            if bits % 8:
                raise bad(f"tensor {name!r}: its {entry.dtype} elements end inside a byte")
            nbytes = bits // 8
        else:
            raise ArchiveFormatError(
                f"{path}: tensor {name!r} has the dtype {entry.dtype!r}, which is not in the safetensors "
                "specification that Jabara knows"
            )
        if end - begin != nbytes:
            raise bad(f"tensor {name!r}: data_offsets do not match dtype and shape")
        entries.append((begin, end, meta))
    # An empty tensor can share its start with a non-empty one; it must come first for the data to be contiguous.
    entries.sort(key=lambda e: (e[0], e[1]))

    view = memoryview(mm)
    records = []
    expected = 0
    for begin, end, meta in entries:
        if begin != expected:
            raise bad(f"tensor {meta.name!r} leaves a gap or overlap in the data section")
        expected = end
        records.append(TensorRecord(meta, view[data_start + begin : data_start + end]))
    if data_start + expected != size:
        raise bad("data section size does not match the header")
    return header, records


def write_safetensors(path: str | os.PathLike[str], header: bytes, tensors: Iterable[bytes]) -> None:
    """Write a safetensors file from its header bytes and the tensor bytes in order. The file is written to a new
    temporary file next to `path`, synced to stable storage, and renamed at the end. Raises `ValueError` if the
    tensor bytes do not add up to the header's offsets.
    """
    _write_file(path, header, (TensorBytes(t) for t in tensors))


def _write_file(path: str | os.PathLike[str], header: bytes, tensors: Iterable[TensorBytes]) -> None:
    """`write_safetensors` of tensors that come buffer by buffer."""
    expected = _data_size(header)
    with _durable.writing(path) as tmp, tmp.open("wb") as f:
        if (written := _write(f, header, tensors)) != expected:
            raise ValueError(_mismatch(written, expected))


def _data_size(header: bytes) -> int:
    """The size of the data section that a safetensors header describes."""
    expected = 0
    for name, info in json.loads(header).items():
        if name != "__metadata__" and "data_offsets" in info:
            expected = max(expected, info["data_offsets"][1])
    return expected


def _mismatch(written: int, expected: int) -> str:
    return f"tensor bytes ({written}) do not match the header ({expected})"


def _write(out: BinaryIO, header: bytes, tensors: Iterable[TensorBytes]) -> int:
    """Write the file from its header and its tensors' buffers as they come; return how many tensor bytes it wrote."""
    out.write(struct.pack("<Q", len(header)))
    out.write(header)
    written = 0
    for tensor in tensors:
        for part in tensor:
            out.write(part)
            written += len(part)
    return written


@register_format
class Safetensors(CheckpointFormat):
    """A safetensors file: a JSON header, then the bytes of every tensor. The header is kept as text."""

    kind = "safetensors"
    names = ("*.safetensors",)
    in_directory = ("*.safetensors",)
    frameworks = (("Hugging Face Transformers, Accelerate, PEFT, Diffusers, MLX", "*.safetensors"),)

    def split(self, path: Path) -> Split:
        header, records = read_safetensors(path)
        return Split(records, {"header": header.decode("utf-8")})

    def join(
        self,
        source: dict[str, JsonValue],
        remainder: bytes,  # noqa: ARG002 - CheckpointFormat.join's signature; the header is the whole remainder
        tensors: Iterable[TensorBytes],
        out: BinaryIO,
        *,
        exact: bool,  # noqa: ARG002 - CheckpointFormat.join's signature; the header holds no checksum
    ) -> None:
        header = source.get("header")
        if not isinstance(header, str):
            raise ArchiveFormatError("safetensors source has no header text")
        blob = header.encode("utf-8")
        try:
            expected = _data_size(blob)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as e:
            raise ArchiveFormatError(f"stored safetensors header does not fit its tensors ({e})") from e
        if (written := _write(out, blob, tensors)) != expected:
            raise ArchiveFormatError(
                f"stored safetensors header does not fit its tensors ({_mismatch(written, expected)})"
            )
