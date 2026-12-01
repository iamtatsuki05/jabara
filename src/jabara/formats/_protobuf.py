"""The protocol buffer wire format, read in place: enough to find the bytes fields that hold tensors in ONNX, MindSpore,
and TensorFlow files without a protobuf library or the frameworks' schemas.

A message is a run of fields, each a varint key (field number and wire type) and a value: a varint (type 0), 8 bytes
(type 1), a length-delimited run of bytes (type 2: bytes, a string, a nested message, or a packed repeated field), or 4
bytes (type 5). The reader yields each field's number and value, a length-delimited value as its span in the file, so
nothing is copied. Groups (types 3 and 4) are refused: none of these formats writes them.
"""

from __future__ import annotations

import mmap
from collections.abc import Callable, Iterator
from typing import NamedTuple

from jabara.errors import ArchiveFormatError

VARINT, FIXED64, BYTES, FIXED32 = 0, 1, 2, 5
_MAX_VARINT = 10  # bytes of a 64-bit varint
#: The most dimensions a tensor may have (TensorFlow allows 254), so that a hostile packed field cannot fill memory
#: with sizes.
MAX_DIMS = 255

Bad = Callable[[str], ArchiveFormatError]
#: The bytes of a file: a memory map, or bytes in a test.
Raw = bytes | mmap.mmap


class Field(NamedTuple):
    number: int
    wire: int
    #: The value of a varint or fixed field; 0 for a length-delimited one.
    value: int
    #: Where the value sits: a length-delimited field's bytes are `raw[start:end]`.
    start: int
    end: int


def varint(raw: Raw, at: int, end: int, bad: Bad) -> tuple[int, int]:
    """The varint at `raw[at:end]` and the offset after it."""
    value = shift = 0
    for i in range(_MAX_VARINT):
        if at + i >= end:
            raise bad("a varint runs past the end of its message")
        byte = raw[at + i]
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            if value >> 64:
                raise bad("a varint is longer than 64 bits")
            return value, at + i + 1
        shift += 7
    raise bad("a varint is longer than 64 bits")


def fields(raw: Raw, start: int, end: int, bad: Bad) -> Iterator[Field]:
    """The fields of the message `raw[start:end]`, in file order."""
    at = start
    while at < end:
        key, at = varint(raw, at, end, bad)
        number, wire = key >> 3, key & 7
        if number == 0:
            raise bad("a field has the number 0")
        if wire == VARINT:
            value, after = varint(raw, at, end, bad)
            yield Field(number, wire, value, at, after)
            at = after
        elif wire in (FIXED64, FIXED32):
            size = 8 if wire == FIXED64 else 4
            if at + size > end:
                raise bad("a fixed-size field runs past the end of its message")
            yield Field(number, wire, int.from_bytes(raw[at : at + size], "little"), at, at + size)
            at += size
        elif wire == BYTES:
            length, at = varint(raw, at, end, bad)
            if length > end - at:
                raise bad("a field runs past the end of its message")
            yield Field(number, wire, 0, at, at + length)
            at += length
        else:
            raise bad(f"a field has the wire type {wire}, which these files do not use")


def dimensions(raw: Raw, field: Field, bad: Bad, into: list[int]) -> None:
    """Append the sizes of one occurrence of a repeated `int64` dimension field, one varint or a packed run of them,
    to `into`; a negative size is kept as it is. More than `MAX_DIMS` in all is refused."""
    if field.wire == VARINT:
        values = [field.value]
    elif field.wire == BYTES:
        values = []
        at = field.start
        while at < field.end and len(values) <= MAX_DIMS:
            value, at = varint(raw, at, field.end, bad)
            values.append(value)
    else:
        raise bad(f"field {field.number} is not an integer")
    into += [value - (1 << 64) if value >> 63 else value for value in values]
    if len(into) > MAX_DIMS:
        raise bad(f"a tensor has more than {MAX_DIMS} dimensions")


def text(raw: Raw, field: Field, bad: Bad) -> str:
    """A string field's text."""
    if field.wire != BYTES:
        raise bad(f"field {field.number} is not a string")
    try:
        return bytes(raw[field.start : field.end]).decode("utf-8")
    except UnicodeDecodeError as e:
        raise bad(f"field {field.number} is not UTF-8 text") from e
