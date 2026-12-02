"""An archive laid out as several files: how a size is read, where to cut, and the file that reads the parts back as
one. See DESIGN.md, "Split archives"."""

from __future__ import annotations

__all__ = [
    "HEADER_SIZE",
    "MAX_PARTS",
    "PART_MAGIC",
    "parse_size",
    "remove",
]

import os
import re
import secrets
import struct
import zlib
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from jabara import _durable
from jabara.errors import ArchiveFormatError

#: The first 8 bytes of every part of a split archive. The last byte is the version of the part layout.
PART_MAGIC = b"JABARAP\x01"
_HEADER = struct.Struct("<8sIIQIQQI")  # magic, number, count, total, index crc, start, length, data crc
#: The bytes a part holds before its share of the archive: the fields above and the CRC-32 of them.
HEADER_SIZE = _HEADER.size + 4
#: The most parts one archive is cut into, so that a damaged header cannot ask for billions of files.
MAX_PARTS = 100_000
_COPY = 1 << 20
_UNITS = {
    "": 1,
    "B": 1,
    "KB": 10**3,
    "MB": 10**6,
    "GB": 10**9,
    "TB": 10**12,
    "KIB": 1 << 10,
    "MIB": 1 << 20,
    "GIB": 1 << 30,
    "TIB": 1 << 40,
}
_SIZE = re.compile(r"([0-9]+)([A-Za-z]*)", re.ASCII)


def parse_size(text: str) -> int:
    """The number of bytes that `text` writes: ASCII digits and a unit, as `500MiB` or `2GB`. KB, MB, GB, and TB are
    powers of 1000; KiB, MiB, GiB, and TiB are powers of 1024, the unit of the 16 MiB chunk; B or no unit is a count of
    bytes. Units are not case-sensitive. Raises `ValueError` for anything else and for zero."""
    found = _SIZE.fullmatch(text.strip())
    unit = _UNITS.get(found.group(2).upper()) if found else None
    if found is None or unit is None or int(found.group(1)) * unit < 1:
        raise ValueError(
            f"{text!r}: not a size; write a positive whole number and a unit, such as 500MiB or 2GB "
            "(KB, MB, GB, TB count 1000s; KiB, MiB, GiB, TiB count 1024s)"
        )
    return int(found.group(1)) * unit


def part_path(first: str | os.PathLike[str], number: int) -> Path:
    """The file of part `number` (from 1) of the archive whose first part is `first`: `first` itself, then `first`
    with `.002`, `.003`, and so on appended (at least three digits)."""
    return Path(first) if number == 1 else Path(f"{os.fspath(first)}.{number:03d}")


@dataclass(frozen=True)
class _Part:
    number: int
    count: int
    total: int
    index_crc: int
    start: int
    length: int
    data_crc: int


def _read_part(path: Path) -> _Part:
    try:
        with path.open("rb") as f:
            raw = f.read(HEADER_SIZE)
            size = os.fstat(f.fileno()).st_size
    except FileNotFoundError:
        raise
    except OSError as e:
        raise ArchiveFormatError(f"{path}: cannot read this part ({e.strerror or e})") from None
    if len(raw) < HEADER_SIZE or raw[: len(PART_MAGIC)] != PART_MAGIC:
        raise ArchiveFormatError(f"{path}: not a part of a split Jabara archive")
    if zlib.crc32(raw[:-4]) != struct.unpack("<I", raw[-4:])[0]:
        raise ArchiveFormatError(f"{path}: part header checksum mismatch")
    _, number, count, total, index_crc, start, length, data_crc = _HEADER.unpack(raw[:-4])
    if not (1 <= number <= count <= MAX_PARTS and length >= 1 and start + length <= total):
        raise ArchiveFormatError(f"{path}: part header is inconsistent")
    if size != HEADER_SIZE + length:
        raise ArchiveFormatError(
            f"{path}: part is {size} bytes but its header says {HEADER_SIZE + length}; it is truncated or changed"
        )
    return _Part(number, count, total, index_crc, start, length, data_crc)


def is_split(path: str | os.PathLike[str]) -> bool:
    """Whether the file at `path` is a part of a split archive (its first bytes are `PART_MAGIC`)."""
    try:
        with Path(path).open("rb") as f:
            return f.read(len(PART_MAGIC)) == PART_MAGIC
    except OSError:
        return False


def describe(first: Path) -> list[_Part]:
    """The headers of every part of the archive whose first part is `first`, checked against each other and against
    the files. Raises `ArchiveFormatError` for a part that is missing, out of place, truncated, changed, or cut from
    another archive."""
    head = _read_part(first)
    if head.number == 1 and head.start != 0:
        raise ArchiveFormatError(f"{first}: the first part starts at byte {head.start}, not 0")
    if head.number != 1:
        raise ArchiveFormatError(
            f"{first}: is part {head.number} of {head.count} of a split archive; open its first part, the .jbr file"
        )
    parts = [head]
    end = head.length
    for number in range(2, head.count + 1):
        path = part_path(first, number)
        try:
            part = _read_part(path)
        except FileNotFoundError:
            raise ArchiveFormatError(f"{path}: part {number} of {head.count} is missing") from None
        if (part.count, part.total, part.index_crc) != (head.count, head.total, head.index_crc):
            raise ArchiveFormatError(f"{path}: is a part of another archive, not of {first}")
        if part.number != number:
            raise ArchiveFormatError(f"{path}: is part {part.number} of {head.count}, not part {number}")
        if part.start != end:
            raise ArchiveFormatError(f"{path}: starts at byte {part.start}, but the parts before it end at {end}")
        parts.append(part)
        end += part.length
    if end != head.total:
        raise ArchiveFormatError(f"{first}: its parts hold {end} bytes, but the archive has {head.total}")
    return parts


def continuation_paths(first: str | os.PathLike[str]) -> list[Path]:
    """The existing files of parts 2 and up of the archive whose first part is `first`; none when `first` is no part or
    its header cannot be read."""
    try:
        count = _read_part(Path(first)).count
    except (OSError, ArchiveFormatError):
        return []
    return [p for p in (part_path(first, n) for n in range(2, count + 1)) if p.exists()]


def remove(first: str | os.PathLike[str]) -> None:
    """Delete the archive at `first` and, when it is split, its other parts, those first so that an interrupted
    removal leaves a first part that says which part is missing."""
    for path in continuation_paths(first):
        path.unlink(missing_ok=True)
    Path(first).unlink(missing_ok=True)


class PartsFile:
    """The bytes of a split archive, read as the one file they were cut from: `seek`, `tell`, `read`, `fileno` and
    `close` as a binary file has them. The parts are checked when it is built (`describe`). The first part stays open;
    the one that a read last needed is kept open beside it. `path` is the path as it was given, for messages; a read
    opens the later parts by `files`, fixed when it is built, so a later change of the current directory does not
    move them, and `holds` tells them by what they were on disk then."""

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self._parts = describe(self.path)
        # `absolute` keeps `..`: after a symbolic link it does not mean the parent of the link's name.
        where = Path(path).absolute()
        #: The file of every part, in order, as an absolute path that resolves no symbolic link.
        self.files = [part_path(where, n) for n in range(1, len(self._parts) + 1)]
        self._ids = [_identity(p) for p in self.files]
        #: The size of the whole archive.
        self.size = self._parts[0].total
        #: The CRC-32 of the archive's index, which every part records.
        self.index_crc = self._parts[0].index_crc
        self._starts = [p.start for p in self._parts]
        self._first = self.path.open("rb")
        self._other: tuple[int, BinaryIO] | None = None
        self._pos = 0

    def holds(self, st: os.stat_result) -> bool:
        """Whether the file that `st` describes is one of the parts after the first, by the device and inode each
        had when this was built, so neither a change of directory nor a rename hides one; a part whose identity is
        unknown (no file system inode number) is compared through its path instead."""
        for path, known in zip(self.files[1:], self._ids[1:], strict=True):
            if known is not None:
                if (st.st_dev, st.st_ino) == known:
                    return True
            elif path.exists() and os.path.samestat(st, path.stat()):
                return True
        return False

    def fileno(self) -> int:
        """The descriptor of the first part, which has the path the archive is known by."""
        return self._first.fileno()

    def check_index(self, crc: int) -> None:
        """Raise `ArchiveFormatError` unless `crc`, that of the index read through this file, is the one the parts record."""
        if crc != self.index_crc:
            raise ArchiveFormatError(f"{self.path}: the parts were cut from an archive with another index")

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        origin = {os.SEEK_SET: 0, os.SEEK_CUR: self._pos, os.SEEK_END: self.size}[whence]
        if origin + offset < 0:
            raise ValueError(f"negative seek position {origin + offset}")
        self._pos = origin + offset
        return self._pos

    def read(self, n: int) -> bytes:
        """Up to `n` bytes from the current position; fewer only at the end of the archive."""
        out: list[bytes] = []
        while n > 0 and self._pos < self.size:
            i = bisect_right(self._starts, self._pos) - 1
            part = self._parts[i]
            take = min(n, part.start + part.length - self._pos)
            f = self._handle(i)
            f.seek(HEADER_SIZE + self._pos - part.start)
            data = f.read(take)
            if len(data) != take:
                raise ArchiveFormatError(f"{part_path(self.path, i + 1)}: part is shorter than its header says")
            out.append(data)
            self._pos += take
            n -= take
        return b"".join(out)

    def _handle(self, index: int) -> BinaryIO:
        if index == 0:
            return self._first
        if self._other is None or self._other[0] != index:
            self.close_other()
            try:
                f = self.files[index].open("rb")
            except FileNotFoundError:
                raise ArchiveFormatError(
                    f"{part_path(self.path, index + 1)}: part {index + 1} of {len(self._parts)} is missing; "
                    "it was moved or deleted after the archive was opened"
                ) from None
            except OSError as e:
                raise ArchiveFormatError(
                    f"{part_path(self.path, index + 1)}: cannot read this part ({e.strerror or e})"
                ) from None
            self._other = (index, f)
        return self._other[1]

    def close_other(self) -> None:
        if self._other is not None:
            self._other[1].close()
            self._other = None

    def close(self) -> None:
        self.close_other()
        self._first.close()


def copy_joined(first: str | os.PathLike[str], out: BinaryIO) -> tuple[int, int]:
    """Write the archive whose first part is `first` to `out`, whole, after checking each part's data against the
    CRC-32 in its header: a changed byte is an `ArchiveFormatError` here, with no decoding, so a delta archive is
    checked too. Returns the number of parts and the CRC-32 of the index that the parts record."""
    parts = describe(Path(first))
    for number, part in enumerate(parts, start=1):
        path = part_path(first, number)
        crc = 0
        with path.open("rb") as f:
            f.seek(HEADER_SIZE)
            left = part.length
            while left:
                data = f.read(min(left, _COPY))
                if not data:
                    raise ArchiveFormatError(f"{path}: part is shorter than its header says")
                crc = zlib.crc32(data, crc)
                out.write(data)
                left -= len(data)
        if crc != part.data_crc:
            raise ArchiveFormatError(f"{path}: part data checksum mismatch; the part is damaged")
    return len(parts), parts[0].index_crc


def plan_cuts(boundaries: Sequence[int], *, part_size: int | None, parts: int | None) -> list[int]:
    """Where to cut an archive: ascending offsets, each one of `boundaries` (the sorted offsets that cut no chunk, the
    first 0 and the last the size of the archive), that end every part but the last. With `part_size`, every part,
    its header included, is at most that many bytes, and the parts are as few as greedy cutting makes them. With
    `parts`, there are exactly that many (at least 2), as near the same size as the boundaries allow. No cuts when
    the archive fits in one part. Raises `ValueError` when no cut satisfies the request."""
    if parts is not None:
        if part_size is not None:
            raise ValueError("give either a maximum part size or a number of parts, not both")
        return _equal_cuts(boundaries, parts)
    if part_size is None:
        raise ValueError("give either a maximum part size or a number of parts")
    total = boundaries[-1]
    if total <= part_size:
        return []
    room = part_size - HEADER_SIZE
    if room < 1:
        raise ValueError(
            f"a part of {part_size} bytes has no room beside its {HEADER_SIZE}-byte header; use a larger size"
        )
    cuts: list[int] = []
    start = 0
    while total - start > room:
        i = bisect_right(boundaries, start + room) - 1
        if boundaries[i] <= start:
            unit = boundaries[i + 1] - start
            raise ValueError(
                f"a chunk (or the index) of {unit} bytes cannot be cut, and it does not fit in a part of "
                f"{part_size} bytes with its {HEADER_SIZE}-byte header; use a larger size"
            )
        cuts.append(boundaries[i])
        start = boundaries[i]
    if len(cuts) + 1 > MAX_PARTS:
        raise ValueError(
            f"that makes {len(cuts) + 1} parts, more than the {MAX_PARTS} Jabara allows; use a larger size"
        )
    return cuts


def _equal_cuts(boundaries: Sequence[int], parts: int) -> list[int]:
    if parts < 2:  # noqa: PLR2004 - one part is no split
        raise ValueError(f"cannot split into {parts} parts; give 2 or more")
    if parts > MAX_PARTS:
        raise ValueError(f"cannot split into {parts} parts; Jabara allows at most {MAX_PARTS}")
    total = boundaries[-1]
    inner = [b for b in boundaries if 0 < b < total]
    if len(inner) < parts - 1:
        raise ValueError(
            f"cannot split into {parts} parts: the archive can be cut in {len(inner)} places (after each chunk), "
            f"which makes at most {len(inner) + 1} parts"
        )
    cuts: list[int] = []
    low = 0
    for i in range(1, parts):
        high = len(inner) - (parts - i)  # leaves one place for each cut still to come
        target = total * i / parts
        j = bisect_left(inner, target, low, high + 1)
        j = min((k for k in (j - 1, j) if low <= k <= high), key=lambda k: abs(inner[k] - target))
        cuts.append(inner[j])
        low = j + 1
    return cuts


def write_parts(
    src: Path,
    first: Path,
    cuts: Sequence[int],
    *,
    total: int,
    index_crc: int,
    mode: int,
    replacing: Sequence[Path] = (),
) -> list[Path]:
    """Write the archive in the file `src` (`total` bytes, index CRC-32 `index_crc`) as parts that end at `cuts`, the
    first at `first` and the others beside it, and return their paths. Every part is written under a temporary name
    first and gets the permission bits `mode`, which the sync before its rename covers. Then the existing parts after
    the first that `replacing` lists (those of the archive being replaced) are renamed aside, the new parts after the
    first are renamed into place, and the first part last, which commits. After an exception or an interrupt at any step, the file at `first` decides, by device and inode: the new
    first part, and the old parts are deleted; the old one, and the old parts are put back and the new ones removed,
    so the old archive is as it was and the call can run again. Only a kill, a second error or interrupt inside that
    cleanup, or a file system with no inode numbers (cleanup then touches nothing) can leave new parts under their
    names, temporary files, or the old parts under `*.old.<hex>.tmp` names beside them (DESIGN.md, "Split
    archives"). A part after the first that exists and is not in `replacing` is not overwritten (`FileExistsError`,
    before anything is written)."""
    edges = [0, *cuts, total]
    count = len(edges) - 1
    paths = [part_path(first, n) for n in range(1, count + 1)]
    old = set(replacing)
    if taken := [p for p in paths[1:] if p.exists() and p not in old]:
        raise FileExistsError(f"{taken[0]}: already exists; move it away, it is not a part of {first}")
    with ExitStack() as stack:
        temps = [stack.enter_context(_durable.scratch(p)) for p in paths]
        with src.open("rb") as source:
            for number, (tmp, lo, hi) in enumerate(zip(temps, edges[:-1], edges[1:], strict=True), start=1):
                with tmp.open("wb") as out:
                    out.write(bytes(HEADER_SIZE))
                    crc = _copy_range(source, out, lo, hi)
                    header = _HEADER.pack(PART_MAGIC, number, count, total, index_crc, lo, hi - lo, crc)
                    out.seek(0)
                    out.write(header + struct.pack("<I", zlib.crc32(header)))
                _durable.set_bits(tmp, mode)
        # Closed before the renames: `src` may be `first`, and Windows refuses to replace a file that is open.
        _install(temps, paths, [p for p in old if p.exists()])
    return paths


def _install(temps: Sequence[Path], paths: Sequence[Path], replaced: Sequence[Path]) -> None:
    # `.old.` tells an old part set aside from a new part's temporary file, for someone recovering after a kill.
    aside = {p: Path(f"{p}.old.{secrets.token_hex(4)}.tmp") for p in replaced}
    ours = [_identity(tmp) for tmp in temps]
    done = False
    try:
        for p, moved in aside.items():
            os.replace(p, moved)  # noqa: PTH105 - as _durable.replace renames
        for tmp, path in [*zip(temps[1:], paths[1:], strict=True), (temps[0], paths[0])]:
            _durable.replace(tmp, path)
        done = True
    finally:
        # When the loop was cut short the disk decides, not how far it got: a rename has happened when a directory
        # sync after it fails or an interrupt lands before the call returns. The first part is the commit.
        if done or (ours[0] is not None and _identity(paths[0]) == ours[0]):
            for moved in aside.values():
                moved.unlink(missing_ok=True)
        elif None not in ours:  # put the old parts back first, so the old archive is readable soonest
            for p, moved in aside.items():
                if moved.exists():
                    os.replace(moved, p)  # noqa: PTH105
            for path, mine in zip(paths[1:], ours[1:], strict=True):
                if _identity(path) == mine:
                    path.unlink()
        # Otherwise the file system gives no inode numbers: touch nothing, as after a kill.


def _identity(path: Path) -> tuple[int, int] | None:
    """The device and inode of the file at `path`, which a rename keeps; None when there is no file or the file
    system gives no inode number (0)."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return (st.st_dev, st.st_ino) if st.st_ino else None


def _copy_range(source: BinaryIO, out: BinaryIO, lo: int, hi: int) -> int:
    """Copy bytes `lo` to `hi` of `source` to `out`; return their CRC-32."""
    source.seek(lo)
    left, crc = hi - lo, 0
    while left:
        data = source.read(min(left, _COPY))
        if not data:
            raise ArchiveFormatError(f"{source.name}: is shorter than the archive it was to hold")
        out.write(data)
        crc = zlib.crc32(data, crc)
        left -= len(data)
    return crc
