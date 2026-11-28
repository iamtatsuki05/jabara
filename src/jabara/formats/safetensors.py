"""Parse and rebuild safetensors files without the safetensors package. See DESIGN.md."""

from __future__ import annotations

import json
import mmap
import os
import struct
from collections.abc import Iterable
from math import prod
from pathlib import Path

from jabara import _durable
from jabara.errors import ArchiveFormatError
from jabara.types import DTYPE_ITEMSIZE, TensorMeta, TensorRecord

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


def read_safetensors(path: str | os.PathLike[str]) -> tuple[bytes, list[TensorRecord]]:
    """Return the header bytes of a safetensors file and its tensors in file order, backed by a memory map. Raises
    `ArchiveFormatError` if the file is not a valid safetensors file or holds a dtype that Jabara does not know.
    """

    def bad(msg: str) -> ArchiveFormatError:
        return ArchiveFormatError(f"{path}: not a valid safetensors file: {msg}")

    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size < 8:
            raise bad("shorter than the 8-byte header length")
        (n,) = struct.unpack("<Q", f.read(8))
        if 8 + n > size:
            raise bad("header length exceeds the file size")
        header = f.read(n)
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        parsed = json.loads(header)
    except ValueError as e:
        raise bad(f"header is not JSON ({e})") from e
    if not isinstance(parsed, dict):
        raise bad("header is not a JSON object")

    data_start = 8 + n
    entries = []
    for name, info in parsed.items():
        if name == "__metadata__":
            continue
        try:
            dtype = _DTYPES[info["dtype"]]
            shape = tuple(info["shape"])
            begin, end = info["data_offsets"]
        except (KeyError, TypeError, ValueError) as e:
            raise bad(f"tensor {name!r} has an unsupported or malformed entry ({e!r})") from e
        if end - begin != prod(shape) * DTYPE_ITEMSIZE[dtype]:
            raise bad(f"tensor {name!r}: data_offsets do not match dtype and shape")
        entries.append((begin, end, name, dtype, shape))
    entries.sort(key=lambda e: e[0])

    view = memoryview(mm)
    records = []
    expected = 0
    for begin, end, name, dtype, shape in entries:
        if begin != expected:
            raise bad(f"tensor {name!r} leaves a gap or overlap in the data section")
        expected = end
        records.append(
            TensorRecord(
                TensorMeta(name=name, dtype=dtype, shape=shape, role="weight"),
                view[data_start + begin : data_start + end],
            )
        )
    if data_start + expected != size:
        raise bad("data section size does not match the header")
    return header, records


def write_safetensors(path: str | os.PathLike[str], header: bytes, tensors: Iterable[bytes]) -> None:
    """Write a safetensors file from its header bytes and the tensor bytes in order. The file is written to `path`
    plus `.tmp`, synced to stable storage, and renamed at the end. Raises `ValueError` if the tensor bytes do not
    add up to the header's offsets.
    """
    final = Path(path)
    tmp = final.with_name(final.name + ".tmp")
    expected = 0
    for info in json.loads(header).values():
        if "data_offsets" in info:
            expected = max(expected, info["data_offsets"][1])
    try:
        with open(tmp, "wb") as f:
            f.write(struct.pack("<Q", len(header)))
            f.write(header)
            written = 0
            for chunk in tensors:
                f.write(chunk)
                written += len(chunk)
        if written != expected:
            raise ValueError(f"tensor bytes ({written}) do not match the header ({expected})")
        _durable.replace(tmp, final)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
