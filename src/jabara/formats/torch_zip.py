"""The zip files that `torch.save` writes, taken apart without unpickling them. See DESIGN.md.

`torch.save` writes a zip whose members are stored, not compressed: `data.pkl`, the pickle of the object, and one
member `data/<key>` per tensor storage, which holds the storage's bytes as they are in memory. The split keeps the
storage members as tensors and every other byte of the file (local headers, `data.pkl`, the central directory) as
the remainder, so the file comes back byte for byte.

The dtype and size of each storage are read from the persistent ids in `data.pkl` with `pickletools`, which only
parses opcodes: no class is imported and no code in the file runs. Tensor names and roles need the object itself,
so they come from `torch.load(weights_only=True)`, which refuses any class that is not on PyTorch's allow-list;
when it refuses, or torch is not installed, every storage keeps a name from its key and the role `other`.
"""

from __future__ import annotations

import mmap
import os
import pickletools
import re
import struct
import warnings
import zipfile
import zlib
from collections.abc import Callable, Iterable
from itertools import pairwise
from math import prod
from pathlib import Path
from typing import Any, NamedTuple

from pydantic import BaseModel, JsonValue, NonNegativeInt, ValidationError

from jabara import _durable
from jabara.container import MAGIC
from jabara.errors import ArchiveFormatError, RolesUnknownWarning
from jabara.formats.base import CheckpointFormat, Split
from jabara.formats.registry import register_format
from jabara.schemas import OptimizerSchema
from jabara.types import DTYPE_ITEMSIZE, TensorMeta, TensorRecord

# The storage classes in a persistent id, by the dtype their bytes hold. Any other class keeps its bytes as uint8.
_STORAGE_DTYPES = {
    "FloatStorage": "float32",
    "DoubleStorage": "float64",
    "HalfStorage": "float16",
    "BFloat16Storage": "bfloat16",
    "LongStorage": "int64",
    "IntStorage": "int32",
    "ShortStorage": "int16",
    "CharStorage": "int8",
    "ByteStorage": "uint8",
    "BoolStorage": "bool",
    "ComplexFloatStorage": "complex64",
    "ComplexDoubleStorage": "complex128",
}
_U32 = struct.Struct("<I")
_LOCAL_HEADER = b"PK\x03\x04"
_CENTRAL_HEADER = b"PK\x01\x02"
_END = b"PK\x05\x06"
_END64_LOCATOR = b"PK\x06\x07"
_END64 = b"PK\x06\x06"
_DESCRIPTOR = b"PK\x07\x08"
# The opcodes that push a string or an integer: the parts of a storage id.
_LITERALS = {
    "BINUNICODE",
    "SHORT_BINUNICODE",
    "BINUNICODE8",
    "UNICODE",
    "BININT",
    "BININT1",
    "BININT2",
    "LONG1",
    "LONG4",
}
_USES_DESCRIPTOR = 0x08
_UTF8_NAME = 0x800


class _Source(BaseModel, frozen=True, extra="ignore"):
    """What `join` reads from the archive index: the file's size and CRC-32, and for each storage in file order its
    offset, its length, and where the file records its CRC-32."""

    size: NonNegativeInt
    crc32: NonNegativeInt
    storages: list[tuple[NonNegativeInt, NonNegativeInt, list[NonNegativeInt]]]


class _Storage(NamedTuple):
    key: str
    start: int
    end: int
    crc_at: list[int]  # where the file records this member's CRC-32: local header, data descriptor, central directory
    dtype: str
    numel: int


def _u16(raw: Any, at: int) -> int:  # noqa: ANN401 - bytes or an mmap
    return int.from_bytes(raw[at : at + 2], "little")


def _u32(raw: Any, at: int) -> int:  # noqa: ANN401 - bytes or an mmap
    return int.from_bytes(raw[at : at + 4], "little")


def _u64(raw: Any, at: int) -> int:  # noqa: ANN401 - bytes or an mmap
    return int.from_bytes(raw[at : at + 8], "little")


def _central_crc_positions(raw: Any, bad: Callable[[str], ArchiveFormatError]) -> dict[bytes, int]:  # noqa: ANN401 - an mmap
    """The position of each member's CRC-32 in the central directory, by raw member name."""
    end = raw.rfind(_END, max(0, len(raw) - 65_557))
    if end < 0:
        raise bad("no end of central directory record")
    count, start = _u16(raw, end + 10), _u32(raw, end + 16)
    if start == 0xFFFFFFFF or count == 0xFFFF:  # noqa: PLR2004 - ZIP64 markers
        locator = end - 20
        if raw[locator : locator + 4] != _END64_LOCATOR:
            raise bad("ZIP64 end record locator missing")
        end64 = _u64(raw, locator + 8)
        if raw[end64 : end64 + 4] != _END64:
            raise bad("ZIP64 end record missing")
        count, start = _u64(raw, end64 + 32), _u64(raw, end64 + 48)
    found = {}
    at = start
    for _ in range(count):
        if raw[at : at + 4] != _CENTRAL_HEADER:
            raise bad("malformed central directory")
        n, e, c = _u16(raw, at + 28), _u16(raw, at + 30), _u16(raw, at + 32)
        found[bytes(raw[at + 46 : at + 46 + n])] = at + 16
        at += 46 + n + e + c
    return found


def _storage_ids(pkl: bytes, bad: Callable[[str], ArchiveFormatError]) -> list[tuple[str, str, int]]:
    """(key, storage class, numel) of each persistent id in `data.pkl`, in the order the pickle names them first.
    Only the opcodes are parsed: a value that is not a string or an integer becomes `None`."""
    stack: list[object] = []
    marks: list[int] = []  # where each open mark sits in `stack`, so finding one costs nothing whatever the depth
    memo: dict[int, object] = {}
    found: list[tuple[str, str, int]] = []
    seen: set[str] = set()

    def to_mark() -> list[object]:
        i = marks.pop()  # IndexError on a mark that is not there, which the caller reports
        items = stack[i + 1 :]
        del stack[i:]
        return items

    def step(op: pickletools.OpcodeInfo, arg: object) -> None:
        name = op.name
        if name in _LITERALS:
            stack.append(arg)
        elif name == "GLOBAL":
            stack.append(str(arg).replace(" ", "."))
        elif name == "STACK_GLOBAL":
            attr, module = stack.pop(), stack.pop()
            stack.append(f"{module}.{attr}")
        elif name in {"PUT", "BINPUT", "LONG_BINPUT"}:
            memo[int(arg)] = stack[-1]  # type: ignore[call-overload]
        elif name == "MEMOIZE":
            memo[len(memo)] = stack[-1]
        elif name in {"GET", "BINGET", "LONG_BINGET"}:
            stack.append(memo[int(arg)])  # type: ignore[call-overload]
        elif name == "MARK":
            marks.append(len(stack))
            stack.append(None)
        elif name == "TUPLE":
            stack.append(tuple(to_mark()))
        elif name in {"TUPLE1", "TUPLE2", "TUPLE3"}:
            n = int(name[-1])
            items = stack[-n:]
            del stack[-n:]
            stack.append(tuple(items))
        elif name == "BINPERSID":
            pid = stack.pop()
            if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage"):  # noqa: PLR2004 - its shape
                raise bad(f"data.pkl has a persistent id that is not a storage ({pid!r})")
            _, cls, key, _, numel = pid
            if not (isinstance(cls, str) and isinstance(key, str) and isinstance(numel, int)):
                raise bad(f"data.pkl has a storage id of an unexpected shape ({pid!r})")
            if key not in seen:
                seen.add(key)
                found.append((key, cls.rsplit(".", 1)[-1], numel))
            stack.append(None)
        elif name == "PERSID":
            raise bad("data.pkl uses a text persistent id, which torch.save does not write")
        else:  # any other opcode: only its effect on the stack matters
            before = op.stack_before
            if pickletools.markobject in before:
                to_mark()
                pops = before.index(pickletools.markobject)  # the items below the mark that it consumes too
            else:
                pops = len(before)
            if pops:
                del stack[-pops:]
            while marks and marks[-1] >= len(stack):  # a malformed pickle popped past a mark
                marks.pop()
            stack.extend([None] * len(op.stack_after))

    try:
        for op, arg, _ in pickletools.genops(pkl):
            step(op, arg)
    except (IndexError, KeyError, ValueError, EOFError) as e:
        raise bad(f"data.pkl does not parse as a pickle ({e!r})") from e
    return found


def _layout(path: Path, raw: Any) -> tuple[list[_Storage], list[str]]:  # noqa: ANN401 - an mmap
    """The storage members of a torch zip in file order, and their keys in the order `data.pkl` names them first.
    Raises `ArchiveFormatError` for a file that is not such a zip."""

    def bad(msg: str) -> ArchiveFormatError:
        return ArchiveFormatError(f"{path}: not a zip file written by torch.save: {msg}")

    if raw[: len(MAGIC)] == MAGIC:
        raise ArchiveFormatError(f"{path}: already a Jabara archive, such as a .ckpt that the Lightning plugin writes")
    if not zipfile.is_zipfile(path):
        if raw[:2] == b"\x80\x02" or raw[:1] == b"\x80":
            raise ArchiveFormatError(
                f"{path}: a torch.save file in the legacy format (before PyTorch 1.6), which Jabara does not take; "
                "load it and save it again with a current PyTorch"
            )
        raise bad("not a zip file")
    try:
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()
    except (zipfile.BadZipFile, ValueError) as e:
        raise bad(str(e)) from e
    prefixes = {i.filename.split("/", 1)[0] for i in infos}
    if len(prefixes) != 1 or any("/" not in i.filename for i in infos):
        raise bad("its members are not all in one top-level directory")
    (prefix,) = prefixes
    by_name = {i.filename: i for i in infos}
    pkl_info = by_name.get(f"{prefix}/data.pkl")
    if pkl_info is None:
        raise bad("no data.pkl")
    if compressed := [i.filename for i in infos if i.compress_type != zipfile.ZIP_STORED]:
        raise bad(f"{', '.join(compressed[:3])} is compressed in the zip; torch.save stores every member as it is")
    central = _central_crc_positions(raw, bad)

    def data_span(info: zipfile.ZipInfo) -> tuple[int, int]:
        at = info.header_offset
        if raw[at : at + 4] != _LOCAL_HEADER:
            raise bad(f"no local header for {info.filename}")
        start = at + 30 + _u16(raw, at + 26) + _u16(raw, at + 28)
        return start, start + info.file_size

    start, end = data_span(pkl_info)
    ids = _storage_ids(bytes(raw[start:end]), bad)
    storages = []
    for key, cls, numel in ids:
        info = by_name.get(f"{prefix}/data/{key}")
        if info is None:
            raise bad(f"data.pkl names storage {key!r}, which the zip does not hold")
        start, end = data_span(info)
        raw_name = info.filename.encode("utf-8" if info.flag_bits & _UTF8_NAME else "cp437")
        if raw_name not in central:
            raise bad(f"{info.filename} is not in the central directory")
        crc_at = [central[raw_name]]
        if _u32(raw, info.header_offset + 14) == info.CRC:
            crc_at.append(info.header_offset + 14)
        if info.flag_bits & _USES_DESCRIPTOR:
            crc_at.append(end + 4 if raw[end : end + 4] == _DESCRIPTOR else end)
        dtype = _STORAGE_DTYPES.get(cls, "uint8")
        if numel * DTYPE_ITEMSIZE[dtype] == end - start:
            storages.append(_Storage(key, start, end, crc_at, dtype, numel))
        else:
            storages.append(_Storage(key, start, end, crc_at, "uint8", end - start))
    held = {n.rsplit("/", 1)[1] for n in by_name if n.startswith(f"{prefix}/data/")}
    if extra := held - {s.key for s in storages}:
        raise bad(f"the zip holds storages that data.pkl does not name ({', '.join(sorted(extra)[:3])})")
    storages.sort(key=lambda s: s.start)
    spans = sorted([(s.start, s.end) for s in storages] + [data_span(pkl_info)])
    if any(b < a_end for (_, a_end), (b, _) in pairwise(spans)) or spans[-1][1] > len(raw):
        raise bad("its members overlap or run past the end of the file")
    return storages, [key for key, _, _ in ids]


def _names_and_roles(path: Path, sizes: dict[str, int]) -> dict[str, tuple[str, str, tuple[int, ...] | None]]:
    """`sizes` holds the byte size of each storage by key, in the order `data.pkl` names them first. For each key, the path of the first tensor that views it (keys joined by `/`, as `save_state`
    names them), its role by `OptimizerSchema`, and the tensor's shape when it covers the whole storage. Raises
    `RuntimeError` with the reason when `torch.load(weights_only=True)` cannot read the file."""
    try:
        import torch
    except ImportError as e:
        raise RuntimeError("torch is not installed") from e

    order = iter(sizes)
    by_ptr: dict[int, str] = {}
    misplaced: list[str] = []

    def place(storage: Any, location: str) -> Any:  # noqa: ANN401, ARG001 - map_location's signature; torch's storage type
        # torch.load calls this once per storage, in the order the pickle names them first: the order of `sizes`.
        # A size that differs means that order does not hold, and the names would go to the wrong storages.
        key = next(order, "")
        if sizes.get(key) != storage.nbytes():
            misplaced.append(key)
        elif storage.nbytes():
            by_ptr[storage.data_ptr()] = key
        return storage

    try:
        obj = torch.load(path, map_location=place, weights_only=True, mmap=True)
    except Exception as e:  # any failure to read means no names, never a failed compression
        refused = re.search(r"GLOBAL ([\w.]+)", str(e))
        hint = f"it holds {refused.group(1)}, which is not on its allow-list" if refused else type(e).__name__
        raise RuntimeError(f"torch.load(weights_only=True) does not read it ({hint})") from e
    if misplaced or next(order, None) is not None:
        raise RuntimeError("torch.load did not read the storages in the order data.pkl names them")
    schema = OptimizerSchema()
    found: dict[str, tuple[str, str, tuple[int, ...] | None]] = {}

    def walk(x: object, at: tuple[str, ...]) -> None:
        if isinstance(x, torch.Tensor):
            storage = x.untyped_storage()
            key = by_ptr.get(storage.data_ptr()) if storage.nbytes() else None
            if key is not None and key not in found:
                whole = x.storage_offset() == 0 and x.is_contiguous() and x.nbytes == storage.nbytes()
                found[key] = ("/".join(at), schema.role(at), tuple(x.shape) if whole else None)
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(v, (*at, str(k)))
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, (*at, str(i)))

    walk(obj, ())
    return found


@register_format
class TorchZip(CheckpointFormat):
    """A file `torch.save` wrote in its zip layout (PyTorch 1.6 and later), whatever object it holds."""

    kind = "torch-zip"
    names = ("*.pt", "*.pth", "*.bin", "*.ckpt")
    in_directory = (
        "optimizer.pt",
        "optimizer.bin",
        "pytorch_model*.bin",
        "*.ckpt",
        "mp_rank_*_model_states.pt",
        "*_optim_states.pt",
        "model_optim_rng.pt",
    )
    frameworks = (
        ("Hugging Face Transformers", "optimizer.pt, pytorch_model*.bin"),
        ("Accelerate", "optimizer.bin, pytorch_model*.bin"),
        ("PyTorch Lightning", "*.ckpt"),
        ("DeepSpeed", "mp_rank_*_model_states.pt, *_optim_states.pt"),
        ("Megatron-LM (torch format)", "model_optim_rng.pt"),
        ("PyTorch", "*.pt, *.pth, *.bin, named on their own"),
    )

    def split(self, path: Path) -> Split:
        with path.open("rb") as f:
            if os.fstat(f.fileno()).st_size == 0:
                raise ArchiveFormatError(f"{path}: an empty file, not a zip file written by torch.save")
            raw = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        storages, keys = _layout(path, raw)
        by_key = {s.key: s.end - s.start for s in storages}
        try:
            named = _names_and_roles(path, {k: by_key[k] for k in keys})
        except RuntimeError as e:
            warnings.warn(
                RolesUnknownWarning(f"{path}: {e}; its tensors are stored with the role 'other'"), stacklevel=2
            )
            named = {}
        view = memoryview(raw)
        records, used = [], set()
        for s in storages:
            name, role, shape = named.get(s.key, (f"storage/{s.key}", "other", None))
            if name in used:
                name = f"{name}#{s.key}"
            used.add(name)
            if shape is None or prod(shape) != s.numel:  # a view of part of a storage, or a dtype read as uint8
                shape = (s.numel,)
            meta = TensorMeta(name=name, dtype=s.dtype, shape=shape, role=role)
            records.append(TensorRecord(meta, view[s.start : s.end]))
        remainder = bytearray()
        last = 0
        for s in storages:
            remainder += raw[last : s.start]
            last = s.end
        remainder += raw[last:]
        source = _Source(
            size=len(raw), crc32=zlib.crc32(view), storages=[(s.start, s.end - s.start, s.crc_at) for s in storages]
        )
        return Split(records, source.model_dump(mode="json"), bytes(remainder))

    def join(
        self, source: dict[str, JsonValue], remainder: bytes, tensors: Iterable[bytes], out: Path, *, exact: bool
    ) -> None:
        try:
            parsed = _Source.model_validate(source)
        except ValidationError as e:
            raise ArchiveFormatError(f"{out}: torch-zip source is malformed ({e})") from e
        size, crc, spans = parsed.size, parsed.crc32, parsed.storages
        if size != len(remainder) + sum(n for _, n, _ in spans):
            raise ArchiveFormatError(f"{out}: torch-zip source does not fit the stored bytes")
        with _durable.writing(out) as tmp, tmp.open("w+b") as f:
            written = taken = running = 0
            patches = []
            pending = iter(tensors)
            for start, length, crc_at in spans:
                head = remainder[taken : taken + start - written]
                data = next(pending, None)
                if data is None or len(data) != length:
                    raise ArchiveFormatError(f"{out}: a stored tensor does not fit its place in the zip")
                for part in (head, data):
                    f.write(part)
                    running = zlib.crc32(part, running)
                taken, written = taken + len(head), start + length
                patches += [(at, zlib.crc32(data)) for at in crc_at]
            tail = remainder[taken:]
            f.write(tail)
            running = zlib.crc32(tail, running)
            if next(pending, None) is not None:
                raise ArchiveFormatError(f"{out}: the archive holds more tensors than the zip has places for")
            if exact and running != crc:
                raise ArchiveFormatError(f"{out}: the rebuilt file does not match the CRC-32 of the original")
            if not exact:
                # Lossy tensors change the bytes of their members; the zip's own checksums must follow them.
                for at, value in patches:
                    f.seek(at)
                    f.write(_U32.pack(value))
