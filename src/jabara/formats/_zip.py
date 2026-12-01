"""The members of a zip whose members are stored, not compressed, and where it records their CRC-32."""

from __future__ import annotations

import mmap
import zipfile
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

from jabara.errors import ArchiveFormatError

_LOCAL_HEADER = b"PK\x03\x04"
_CENTRAL_HEADER = b"PK\x01\x02"
_END = b"PK\x05\x06"
_END64_LOCATOR = b"PK\x06\x07"
_END64 = b"PK\x06\x06"
_DESCRIPTOR = b"PK\x07\x08"
_USES_DESCRIPTOR = 0x08
_UTF8_NAME = 0x800


class Member(NamedTuple):
    start: int  # the first byte of the member's data
    end: int
    crc_at: tuple[int, ...]  # where the zip records the member's CRC-32: central directory, local header, descriptor


def _u16(raw: mmap.mmap, at: int) -> int:
    return int.from_bytes(raw[at : at + 2], "little")


def _u32(raw: mmap.mmap, at: int) -> int:
    return int.from_bytes(raw[at : at + 4], "little")


def _u64(raw: mmap.mmap, at: int) -> int:
    return int.from_bytes(raw[at : at + 8], "little")


def _central_crc_positions(raw: mmap.mmap, bad: Callable[[str], ArchiveFormatError]) -> dict[bytes, int]:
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


def starts_as_zip(path: Path) -> bool:
    """Whether the file starts with a zip local header, as `torch.save` writes it. `torch.load` reads any other file
    as a legacy pickle, a path that can run code up to torch 2.5.1 even with `weights_only=True` (CVE-2025-32434),
    while `zipfile.is_zipfile` also accepts a zip that follows other bytes."""
    with path.open("rb") as f:
        return f.read(len(_LOCAL_HEADER)) == _LOCAL_HEADER


def stored_members(
    path: Path, raw: mmap.mmap, bad: Callable[[str], ArchiveFormatError], why_stored: str
) -> dict[str, Member]:
    """Every member of the zip, by name. Raises `bad(...)` for a file that is not a zip, a member that is compressed
    (`why_stored` says why that matters), members that overlap or run past the end of the file, and a member missing
    from the central directory."""
    if not zipfile.is_zipfile(path):
        raise bad("not a zip file")
    try:
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()
    except Exception as e:  # zipfile raises BadZipFile, NotImplementedError, OverflowError, ... for a damaged zip
        raise bad(f"{type(e).__name__}: {e}") from e
    if compressed := [i.filename for i in infos if i.compress_type != zipfile.ZIP_STORED]:
        raise bad(f"{', '.join(compressed[:3])} is compressed in the zip; {why_stored}")
    central = _central_crc_positions(raw, bad)
    members = {}
    for info in infos:
        at = info.header_offset
        if raw[at : at + 4] != _LOCAL_HEADER:
            raise bad(f"no local header for {info.filename}")
        start = at + 30 + _u16(raw, at + 26) + _u16(raw, at + 28)
        end = start + info.file_size
        raw_name = info.filename.encode("utf-8" if info.flag_bits & _UTF8_NAME else "cp437")
        if raw_name not in central:
            raise bad(f"{info.filename} is not in the central directory")
        crc_at = [central[raw_name]]
        if _u32(raw, at + 14) == info.CRC:
            crc_at.append(at + 14)
        if info.flag_bits & _USES_DESCRIPTOR:
            crc_at.append(end + 4 if raw[end : end + 4] == _DESCRIPTOR else end)
        members[info.filename] = Member(start, end, tuple(crc_at))
    spans = sorted((m.start, m.end) for m in members.values())
    if any(b < a_end for (_, a_end), (b, _) in pairwise(spans)) or (spans and spans[-1][1] > len(raw)):
        raise bad("its members overlap or run past the end of the file")
    return members
