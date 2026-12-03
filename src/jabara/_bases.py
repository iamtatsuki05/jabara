"""Which archive is the base of a delta archive, whether a directory can serve as a base, and which archives may not
be deleted or replaced because a delta archive needs them. See DESIGN.md, "Files".

Two rules match a recorded base (`BaseRef`) to a file, each under its own name: `base_by_crc`, by index CRC-32 with
the file name as a tie-break, and the rule of `ParentScan`, by file name and index CRC-32 in another directory. Two
sets of directories are searched, `Neighbourhood.beside` and `Neighbourhood.of`.

`jabara.files` calls this module, so what these answers depend on lives here too: the archives of a directory, its
checkpoint files, the checkpoint directories of a parent, and which files are linked. `jabara.files` publishes
`checkpoint_files` and `checkpoint_dirs`.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from jabara import parts as _parts
from jabara.container import _TRAILER, MAGIC, MAGIC_END, Archive, BaseRef
from jabara.errors import ArchiveFormatError, BaseMismatchError, JabaraError
from jabara.formats import format_in_directory

SUFFIX = ".jbr"


def archive_files(directory: Path) -> list[Path]:
    """The `*.jbr` files of `directory`, in name order."""
    return [p for p in sorted(directory.glob(f"*{SUFFIX}")) if p.is_file()]


def why_linked(path: Path) -> str | None:
    """Why `compress` and `decompress` leave the file `path` alone, or None: another name reaches its data, so
    replacing it would free nothing and could break that name (DESIGN.md, "Linked files")."""
    if path.is_symlink():
        return "is a symbolic link"
    if (n := path.stat().st_nlink) > 1:
        return f"is one of {n} hard links to its data"
    return None


def checkpoint_files(path: str | os.PathLike[str], *, links: bool = False) -> list[Path]:
    """`jabara.files.checkpoint_files`."""
    found = []
    for p in sorted(Path(path).iterdir()):
        if p.is_file() and format_in_directory(p) is not None and (links or not why_linked(p)):
            with p.open("rb") as f:
                if f.read(len(MAGIC)) != MAGIC:
                    found.append(p)
    return found


def refuse_incomplete_base(directory: Path) -> None:
    """Raise `ValueError` unless every checkpoint file of `directory`, a linked one included, has its archive beside
    it: writing against it would silently lose the reference of a tensor of such a file. Delta archives and archives
    whose index does not open pass here; opening them decides."""
    bare = [p for p in checkpoint_files(directory, links=True) if not p.with_name(p.name + SUFFIX).exists()]
    if linked := [p.name for p in bare if why_linked(p)]:
        raise ValueError(
            f"{directory}: base directory holds {', '.join(linked)} without an archive, and compress leaves a linked "
            "file alone; put a copy of its target in its place and compress it first"
        )
    if bare:
        raise ValueError(
            f"{directory}: base directory holds {', '.join(p.name for p in bare)} without an archive; compress it first"
        )


class Indexed(NamedTuple):
    """What a scan reads of an archive: its index CRC-32, the bases it records, and its raw and stored tensor bytes."""

    crc: int
    refs: list[BaseRef]
    raw: int
    stored: int


def index_of(archive: Path) -> Indexed:
    with Archive.open(archive) as a:
        chunks = [c for t in a.index.tensors for c in t.chunks]
        return Indexed(
            a.index_crc, a.index.base_refs(), sum(c.raw_length for c in chunks), sum(c.length for c in chunks)
        )


def recorded_crc(archive: Path) -> int | None:
    """The index CRC-32 that `archive` records, read without reading its index: from the header of its first part
    when it is split, else from its trailer. None when that is not there to read either."""
    try:
        if _parts.is_split(archive):
            return _parts._read_part(archive).index_crc  # noqa: SLF001 - package-internal: every part records it
        with archive.open("rb") as f:
            size = f.seek(0, os.SEEK_END)
            if size < len(MAGIC) + _TRAILER:
                return None
            f.seek(size - _TRAILER)
            tail = f.read(_TRAILER)
    except (OSError, ArchiveFormatError):
        return None
    # The trailer is the index length (8 bytes), the index CRC-32 (4), and the end magic, as `Archive.open` reads it.
    if tail[12:] != MAGIC_END:
        return None
    crc: int = struct.unpack("<QI", tail[:12])[1]
    return crc


def file_id(path: Path) -> tuple[int, int] | None:
    """The device and inode of `path`, which every name of one file shares; None when there is no such file."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_dev, st.st_ino


@dataclass(frozen=True)
class Neighbourhood:
    """The archives of some directories, read once: the index of each, and for one whose index cannot be read, the
    index CRC-32 that its trailer or first part records. It does not follow later changes on disk: build another."""

    #: Each directory searched, in search order, with its archives in name order.
    archives: Mapping[Path, list[Path]]
    #: The archives whose index opens.
    indexes: Mapping[Path, Indexed]
    #: Those archives by index CRC-32, in search order.
    by_crc: Mapping[int, list[Path]]
    #: The archives whose index does not open, by the index CRC-32 they record, in search order.
    unreadable_by_crc: Mapping[int, list[Path]]

    @classmethod
    def beside(cls, directory: Path) -> Neighbourhood:
        """The archives of `directory`, of the other subdirectories of its parent, and of the parent itself. Skips
        hidden and linked subdirectories, and what it may not read: the parent can be any directory. A `directory`
        reached through a link has two parents, the one its path names and the one it is in, and both are read."""
        seen = {file_id(directory)}
        dirs = [directory]
        # abspath normalises `..` without resolving links; resolve() finds where the directory really is.
        for parent in [Path(os.path.abspath(directory)).parent, directory.resolve().parent]:
            try:
                others = sorted(
                    d for d in parent.iterdir() if not d.name.startswith(".") and not d.is_symlink() and d.is_dir()
                )
            except OSError:
                others = []
            for d in [*others, parent]:
                if (key := file_id(d)) not in seen:
                    seen.add(key)
                    dirs.append(d)
        found = {}
        for d in dirs:
            try:
                found[d] = archive_files(d)
            except OSError:
                continue
        return cls._read(found)

    @classmethod
    def _read(cls, archives: dict[Path, list[Path]]) -> Neighbourhood:
        indexes: dict[Path, Indexed] = {}
        by_crc: dict[int, list[Path]] = {}
        unreadable: dict[int, list[Path]] = {}
        for a in (a for found in archives.values() for a in found):
            try:
                index = index_of(a)
            except (JabaraError, OSError):
                if (crc := recorded_crc(a)) is not None:
                    unreadable.setdefault(crc, []).append(a)
                continue
            indexes[a] = index
            by_crc.setdefault(index.crc, []).append(a)
        return cls(archives, indexes, by_crc, unreadable)


def base_by_crc(archive: Path, ref: BaseRef, near: Neighbourhood) -> Path:
    """The archive of `near` that is the base `ref` of `archive`: one with its index CRC-32 that is not `archive`
    itself, the one with the recorded file name first, else the first in search order. `BaseMismatchError` when
    there is none."""
    found = [a for a in near.by_crc.get(ref.index_crc, []) if not a.samefile(archive)]
    if not found:
        raise BaseMismatchError(
            f"{archive}: written against base {ref.name!r} (index crc {ref.index_crc}), "
            "which is not among the archives beside it"
        )
    return next((a for a in found if a.name == ref.name), found[0])
