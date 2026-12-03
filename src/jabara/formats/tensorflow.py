"""TensorFlow checkpoints: each data shard (`<prefix>.data-00000-of-00001`), with its tensors located by the index next
to it (`<prefix>.index`), which is read without TensorFlow. See DESIGN.md.

A shard is the bytes of its tensors back to back. The index is a table in the LevelDB layout: a footer at the end
points to an index block, whose entries point to data blocks, whose entries map each key (a tensor's name; a slice of a
partitioned tensor has a binary key) to a `BundleEntryProto`: dtype (1), shape (2), shard (3), offset (4), size (5),
CRC32C (6), and slices (7). The empty key holds the `BundleHeaderProto`: the number of shards (1) and the byte order
(2). TensorFlow writes the blocks uncompressed; a compressed block is refused. The index stays as it is, and only a
lossless archive restores a shard, since the index keeps the CRC32C of each tensor and TensorFlow checks it.
"""

from __future__ import annotations

__all__ = [
    "TensorFlow",
]

import mmap
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import BinaryIO

from pydantic import JsonValue

from jabara.errors import ArchiveFormatError
from jabara.formats import _protobuf as pb
from jabara.formats import splice
from jabara.formats.base import CheckpointFormat, Split, TensorBytes
from jabara.formats.registry import register_format
from jabara.formats.splice import Span

_SHARD = re.compile(r"(?P<prefix>.+)\.data-(?P<shard>[0-9]{5})-of-(?P<shards>[0-9]{5})")
_TABLE_MAGIC = (0xDB4775248B80FB57).to_bytes(8, "little")
_FOOTER = 48
_TRAILER = 5  # after each block: its compression type, then a masked CRC32C
_U32 = 4
# Each key is stored as the bytes it shares with the key before it and the rest; this bounds the bytes of the keys
# they spell out. TensorFlow stores a whole key at least every 16 entries.
_KEY_BUDGET = 16
# DataType values whose bytes are a plain little-endian array, by Jabara's dtype name.
_DTYPES = {
    1: "float32",
    2: "float64",
    3: "int32",
    4: "uint8",
    5: "int16",
    6: "int8",
    9: "int64",
    10: "bool",
    14: "bfloat16",
    17: "uint16",
    19: "float16",
    22: "uint32",
    23: "uint64",
}
_DTYPE, _SHAPE, _SHARD_ID, _OFFSET, _SIZE, _SLICES = 1, 2, 3, 4, 5, 7
_NUM_SHARDS, _ENDIANNESS, _BIG = 1, 2, 1
_DIM, _DIM_SIZE = 2, 1
_LOSSLESS_ONLY = "TensorFlow checks each tensor against the CRC32C that the index, another file, keeps of it"


class _Index:
    """Reads the table of `raw`; `ArchiveFormatError` for anything that runs outside its block."""

    def __init__(self, raw: mmap.mmap, bad: pb.Bad) -> None:
        self.raw, self.bad = raw, bad
        self.budget = _KEY_BUDGET * len(raw)

    def block(self, offset: int, size: int) -> Iterator[tuple[bytes, int, int]]:
        """The key and the span of the value of each entry of the block at `offset`."""
        raw, bad = self.raw, self.bad
        end = offset + size
        if end + _TRAILER > len(raw) or size < _U32:
            raise bad("a block of its index runs past the end of the file")
        if raw[end] != 0:
            raise bad(f"a block of its index is compressed (type {raw[end]}), which TensorFlow does not write")
        restarts = int.from_bytes(raw[end - _U32 : end], "little")
        limit = end - _U32 * (restarts + 1)
        if restarts == 0 or limit < offset:
            raise bad("a block of its index has no room for its entries")
        key = bytearray()
        at = offset
        while at < limit:
            shared, at = pb.varint(raw, at, limit, bad)
            unshared, at = pb.varint(raw, at, limit, bad)
            length, at = pb.varint(raw, at, limit, bad)
            if shared > len(key) or unshared + length > limit - at:
                raise bad("an entry of its index runs outside its block")
            del key[shared:]
            key += raw[at : at + unshared]
            self.budget -= len(key)
            if self.budget < 0:
                raise bad("the keys of its index spell out more bytes than TensorFlow writes")
            at += unshared
            yield bytes(key), at, at + length
            at += length

    def entries(self) -> Iterator[tuple[bytes, int, int]]:
        """Every entry of every data block, in file order."""
        raw, bad = self.raw, self.bad
        if len(raw) < _FOOTER or raw[-len(_TABLE_MAGIC) :] != _TABLE_MAGIC:
            raise bad("its index does not end in the magic number of a table")
        footer = len(raw) - _FOOTER
        _, at = self.handle(footer, footer + _FOOTER)  # the meta-index block, which TensorFlow leaves empty
        index = self.handle(at, footer + _FOOTER)[0]
        last = 0
        for _, start, end in self.block(*index):
            (offset, size), _ = self.handle(start, end)
            if offset < last:  # each data block once, in order, so that a hostile index cannot read one many times
                raise bad("its index lists its blocks out of order")
            last = offset + size + _TRAILER
            yield from self.block(offset, size)

    def handle(self, at: int, end: int) -> tuple[tuple[int, int], int]:
        offset, at = pb.varint(self.raw, at, end, self.bad)
        size, at = pb.varint(self.raw, at, end, self.bad)
        return (offset, size), at


def _name(key: bytes) -> str:
    """The key as a name: the tensor's name, or a slice's binary key with its unprintable bytes written as `\\xNN`."""
    text = key.decode("utf-8", "backslashreplace")
    return "".join(c if c.isprintable() else f"\\x{ord(c):02x}" for c in text)


def _role(name: str) -> str:
    """`other` for an optimizer's state: a tf.keras slot (`.OPTIMIZER_SLOT`), or a Keras 3 optimizer's variables,
    which it saves under `optimizer/` (beside the model's own, under `optimizer/_trainable_variables/`)."""
    keras3 = name.startswith("optimizer/") and not name.startswith("optimizer/_trainable_variables/")
    return "other" if keras3 or "/.OPTIMIZER_SLOT/" in name else "weight"


def _spans(index: _Index, shard: int, shards: int, bad: pb.Bad) -> list[Span]:
    raw = index.raw
    spans = []
    for key, start, end in index.entries():
        fields = {f.number: f for f in pb.fields(raw, start, end, bad)}
        if not key:  # the header
            if (n := fields.get(_NUM_SHARDS)) is not None and n.value != shards:
                raise bad(f"its index is of {n.value} shards, and the file name says {shards}")
            if (order := fields.get(_ENDIANNESS)) is not None and order.value == _BIG:
                raise bad("its index is of a big-endian checkpoint")
            continue
        size = fields[_SIZE].value if _SIZE in fields else 0
        at = fields[_SHARD_ID].value if _SHARD_ID in fields else 0
        if _SLICES in fields or size == 0 or at != shard:  # a partitioned tensor's slices have entries of their own
            continue
        offset = fields[_OFFSET].value if _OFFSET in fields else 0
        dtype = _DTYPES.get(fields[_DTYPE].value) if _DTYPE in fields else None
        dims: list[int] = []
        if (shape := fields.get(_SHAPE)) is not None and shape.wire == pb.BYTES:
            for dim in pb.fields(raw, shape.start, shape.end, bad):
                if dim.number == _DIM and dim.wire == pb.BYTES:
                    size_field = pb.Field(_DIM_SIZE, pb.VARINT, 0, dim.start, dim.start)  # absent: 0
                    for f in pb.fields(raw, dim.start, dim.end, bad):
                        if f.number == _DIM_SIZE:
                            size_field = f
                    pb.dimensions(raw, size_field, bad, dims)
        name = _name(key)
        spans.append(Span(offset, offset + size, splice.tensor_meta(name, dtype, dims, size, _role(name))))
    return spans


@register_format
class TensorFlow(CheckpointFormat):
    """A data shard of a TensorFlow checkpoint (tf.train.Checkpoint, tf.compat.v1.train.Saver, a SavedModel's
    `variables/`): its tensors are where the index next to it says."""

    kind = "tensorflow"
    names = ("*.data-?????-of-?????",)
    in_directory = ("*.data-?????-of-?????",)
    frameworks = (
        ("TensorFlow (tf.train.Checkpoint, Saver, a SavedModel's variables)", "*.data-?????-of-?????, with *.index"),
    )

    def split(self, path: Path) -> Split:
        def bad(msg: str) -> ArchiveFormatError:
            return ArchiveFormatError(f"{path}: not a TensorFlow data shard that Jabara reads: {msg}")

        match = _SHARD.fullmatch(path.name)
        if match is None:
            raise bad("its name is not <prefix>.data-<shard>-of-<shards>")
        index_path = path.with_name(match["prefix"] + ".index")
        if not index_path.is_file():
            raise bad(
                f"there is no index {index_path.name} next to it, and only the index says where each tensor sits"
            )
        raw = splice.open_map(path, "a TensorFlow data shard")
        index = _Index(splice.open_map(index_path, "a TensorFlow index"), bad)
        spans = _spans(index, int(match["shard"]), int(match["shards"]), bad)
        return Split(*splice.cut(path, raw, spans), lossless_only=_LOSSLESS_ONLY)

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
