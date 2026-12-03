"""Flax msgpack files: what `flax.serialization.to_bytes` writes, such as the `flax_model.msgpack` of a Hugging Face
Flax model, read without msgpack or Flax. See DESIGN.md.

The file is one msgpack object, a tree of maps (the parameters' names) whose leaves are arrays. Flax writes an array
as msgpack extension type 1, whose payload is itself msgpack: the shape, the dtype's name, and the array's bytes in C
order. Jabara takes those bytes as a tensor named by the path of map keys (and list indices) that leads to it; every
other byte (the keys, the scalars, the headers) stays as it is. An array larger than Flax's chunk size is written as
a map of chunks, each an array of its own, so each chunk is a tensor.
"""

from __future__ import annotations

__all__ = [
    "FlaxMsgpack",
]

import mmap
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import BinaryIO

from pydantic import JsonValue

from jabara.errors import ArchiveFormatError
from jabara.formats import splice
from jabara.formats.base import CheckpointFormat, Split, TensorBytes
from jabara.formats.registry import register_format
from jabara.formats.splice import Span
from jabara.types import DTYPE_ITEMSIZE

_NDARRAY = 1  # Flax's extension type of an array
_MAX_DEPTH = 64  # maps and lists nested deeper than any parameter tree, and dimensions of an array
_OPTIMIZER = "opt_state"  # where a Flax TrainState keeps the optimizer state
# Tensor names repeat the keys above them; this bounds the bytes they spell out, which a long key reused under many
# small arrays would otherwise multiply.
_NAME_BUDGET = 16
_LIST_OF_THREE = 0x93

# Type bytes that hold a small value or length themselves.
_POSITIVE, _NEGATIVE = range(0x80), range(0xE0, 0x100)
_FIXMAP, _FIXARRAY, _FIXSTR = range(0x80, 0x90), range(0x90, 0xA0), range(0xA0, 0xC0)
# Type bytes of a value of fixed size, by that size: nil, booleans, floats, unsigned and signed integers.
_FIXED = {0xC0: 0, 0xC2: 0, 0xC3: 0, 0xCA: 4, 0xCB: 8, 0xCC: 1, 0xCD: 2, 0xCE: 4, 0xCF: 8, 0xD0: 1, 0xD1: 2}
_FIXED |= {0xD2: 4, 0xD3: 8}
_INTEGERS = range(0xCC, 0xD4)
_SIGNED = range(0xD0, 0xD4)
# Type bytes followed by a length of 1, 2, or 4 bytes, by the size of that length.
_BIN = {0xC4: 1, 0xC5: 2, 0xC6: 4}
_EXT = {0xC7: 1, 0xC8: 2, 0xC9: 4}
_STR = {0xD9: 1, 0xDA: 2, 0xDB: 4}
_ARRAY = {0xDC: 2, 0xDD: 4}
_MAP = {0xDE: 2, 0xDF: 4}
# Extensions of a fixed payload size.
_FIXEXT = {0xD4: 1, 0xD5: 2, 0xD6: 4, 0xD7: 8, 0xD8: 16}

Bad = Callable[[str], ArchiveFormatError]


class _Reader:
    """Walks the msgpack object of `raw` from the front and collects the span of each array's bytes;
    `ArchiveFormatError` for anything that runs past the end of the file or nests too deep."""

    def __init__(self, raw: mmap.mmap, bad: Bad) -> None:
        self.raw, self.bad, self.at = raw, bad, 0
        self.spans: list[Span] = []
        self.budget = _NAME_BUDGET * len(raw)

    def take(self, n: int) -> int:
        """Skip `n` bytes; return where they start."""
        if n > len(self.raw) - self.at:
            raise self.bad("a value runs past the end of the file")
        self.at += n
        return self.at - n

    def uint(self, n: int) -> int:
        start = self.take(n)
        return int.from_bytes(self.raw[start : self.at], "big")

    def text(self, n: int) -> str:
        start = self.take(n)
        try:
            return bytes(self.raw[start : self.at]).decode("utf-8")
        except UnicodeDecodeError as e:
            raise self.bad("a string is not UTF-8") from e

    def value(self, path: tuple[str, ...]) -> str | int | None:
        """Read one value; return it when it is a string or an integer (a map key may be either), else None."""
        if len(path) > _MAX_DEPTH:
            raise self.bad(f"it nests deeper than {_MAX_DEPTH} levels")
        kind = self.raw[self.take(1)]
        if kind in _POSITIVE:
            return kind
        if kind in _NEGATIVE:
            return kind - 0x100
        if kind in _FIXMAP:
            self.map(kind - _FIXMAP.start, path)
        elif kind in _FIXARRAY:
            self.array(kind - _FIXARRAY.start, path)
        elif kind in _FIXSTR:
            return self.text(kind - _FIXSTR.start)
        elif kind in _FIXED:
            start = self.take(_FIXED[kind])
            if kind in _INTEGERS:
                return int.from_bytes(self.raw[start : self.at], "big", signed=kind in _SIGNED)
        elif kind in _STR:
            return self.text(self.uint(_STR[kind]))
        elif kind in _BIN:
            self.take(self.uint(_BIN[kind]))
        elif kind in _ARRAY:
            self.array(self.uint(_ARRAY[kind]), path)
        elif kind in _MAP:
            self.map(self.uint(_MAP[kind]), path)
        elif kind in _EXT or kind in _FIXEXT:
            size = self.uint(_EXT[kind]) if kind in _EXT else _FIXEXT[kind]
            code = self.raw[self.take(1)]
            start = self.take(size)
            if code == _NDARRAY:
                self.ndarray(start, start + size, path)
        else:
            raise self.bad(f"the type byte {kind:#04x} is not msgpack")
        return None

    def array(self, n: int, path: tuple[str, ...]) -> None:
        for i in range(n):  # each value takes at least a byte, so a hostile count runs out of file
            self.value((*path, str(i)))

    def map(self, n: int, path: tuple[str, ...]) -> None:
        for i in range(n):
            key = self.value((*path, ""))
            self.value((*path, f"#{i}" if key is None else str(key)))

    def integer(self, what: str) -> int:
        """A msgpack integer that is not negative; `what` names it in the error otherwise."""
        kind = self.raw[self.take(1)]
        if kind in _POSITIVE:
            return kind
        if kind in _INTEGERS:
            start = self.take(_FIXED[kind])
            value = int.from_bytes(self.raw[start : self.at], "big", signed=kind in _SIGNED)
            if value >= 0:
                return value
        raise self.bad(f"{what} is not a size")

    def string(self, what: str) -> str:
        kind = self.raw[self.take(1)]
        if kind in _FIXSTR:
            return self.text(kind - _FIXSTR.start)
        if kind in _STR:
            return self.text(self.uint(_STR[kind]))
        raise self.bad(f"{what} is not a string")

    def ndarray(self, start: int, end: int, path: tuple[str, ...]) -> None:
        """Read the payload `raw[start:end]` of an array, msgpack of (shape, dtype name, bytes), and record the span
        of its bytes; then go on after the payload. It reads no nested value, so it does not recurse."""
        self.budget -= sum(len(key) + 1 for key in path)
        if self.budget < 0:
            raise self.bad("the names of its arrays spell out more bytes than the file holds many times over")
        name = "/".join(path)
        self.at = start
        if self.raw[self.take(1)] != _LIST_OF_THREE:
            raise self.bad(f"array {name!r} is not a shape, a dtype, and bytes")
        kind = self.raw[self.take(1)]
        if kind in _FIXARRAY:
            dims = kind - _FIXARRAY.start
        elif kind in _ARRAY:
            dims = self.uint(_ARRAY[kind])
        else:
            raise self.bad(f"array {name!r} has no shape")
        if dims > _MAX_DEPTH:
            raise self.bad(f"array {name!r} has more than {_MAX_DEPTH} dimensions")
        shape = [self.integer(f"a dimension of array {name!r}") for _ in range(dims)]
        dtype = self.string(f"the dtype of array {name!r}")
        kind = self.raw[self.take(1)]
        if kind not in _BIN:
            raise self.bad(f"array {name!r} has no bytes")
        size = self.uint(_BIN[kind])
        data = self.take(size)
        if self.at != end:
            raise self.bad(f"array {name!r} does not fill its extension")
        known = dtype if dtype in DTYPE_ITEMSIZE else None
        role = "other" if _OPTIMIZER in path else "weight"
        self.spans.append(Span(data, data + size, splice.tensor_meta(name, known, shape, size, role)))


@register_format
class FlaxMsgpack(CheckpointFormat):
    """A Flax msgpack file: the bytes of each array are a tensor, the msgpack around them stays."""

    kind = "flax-msgpack"
    names = ("*.msgpack",)
    in_directory = ("flax_model*.msgpack",)
    frameworks = (("Flax (flax.serialization.to_bytes), Hugging Face Flax models", "*.msgpack, flax_model.msgpack"),)

    def split(self, path: Path) -> Split:
        raw = splice.open_map(path, "a Flax msgpack file")

        def bad(msg: str) -> ArchiveFormatError:
            return ArchiveFormatError(f"{path}: not a Flax msgpack file that Jabara reads: {msg}")

        reader = _Reader(raw, bad)
        reader.value(())
        if reader.at != len(raw):
            raise bad("bytes follow its msgpack object")
        return Split(*splice.cut(path, raw, reader.spans))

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
