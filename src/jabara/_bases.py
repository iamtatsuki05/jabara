"""Which archive is the base of a delta archive, whether a directory can serve as a base, and which archives may not
be deleted or replaced because a delta archive needs them. See DESIGN.md, "Files".

Where its callers answer a question by different rules, each rule has its own name here:

- Which file is the recorded base (`BaseRef`): `base_by_crc`, by index CRC-32 with the file name as a tie-break,
  for the bases of a base (`jabara.files.open_bases`); `base_by_name_and_crc`, by file name and index CRC-32 in
  another directory, for `ParentScan` (`--recursive`, `jabara.hf`), with `damaged_base_by_name_and_crc` for one
  whose index does not open.
- Where to look: `Neighbourhood.beside` (a directory, the other subdirectories of its parent, and the parent),
  `Neighbourhood.of` (the checkpoint directories given), and `run_checkpoints` (the `checkpoint-<n>` directories of
  a Trainer run).
- Whether a directory can serve as a base: `refuse_incomplete_base` (to write against `--base`), `is_full_base`
  (`jabara.hf`), and `refuse_delta_first` (the first checkpoint of `--delta`).
- What may not be deleted or replaced: `dependants` (a copy that stays serves) and `stranded` (a linked delta
  archive that stays).

`jabara.files` calls this module, so what these answers depend on lives here too: the archives of a directory, its
checkpoint files, the checkpoint directories of a parent, and which files are linked. `jabara.files` publishes
`checkpoint_files` and `checkpoint_dirs`.
"""

from __future__ import annotations

import os
import re
import struct
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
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


def _natural_key(name: str) -> tuple[list[int | str], str]:
    """Digit runs compare as numbers, so `checkpoint-200` comes before `checkpoint-1000`. The name itself breaks ties
    (`a1` and `a01`)."""
    return [int(t) if i % 2 else t for i, t in enumerate(re.split(r"([0-9]+)", name))], name


def _is_checkpoint_dir(directory: Path, *, links: bool) -> bool:
    return any(checkpoint_files(directory, links=links)) or bool(archive_files(directory))


def checkpoint_dirs(path: str | os.PathLike[str], *, links: bool = False) -> list[Path]:
    """`jabara.files.checkpoint_dirs`."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"{root}: no such file or directory")
    if not root.is_dir():
        raise NotADirectoryError(f"{root}: not a directory")
    kids = [d for d in root.iterdir() if not d.name.startswith(".") and not d.is_symlink() and d.is_dir()]
    found = [d for d in sorted(kids, key=lambda d: _natural_key(d.name)) if _is_checkpoint_dir(d, links=links)]
    return [*found, root] if _is_checkpoint_dir(root, links=links) else found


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


def refuse_delta_first(directory: Path) -> None:
    """Raise `ValueError` when an archive of `directory`, the first checkpoint of `compress --recursive --delta`, is a
    delta archive: the first checkpoint is the base of the others. An index that does not open raises its error."""
    for a in archive_files(directory):
        with Archive.open(a) as archive:
            if archive.index.base_refs():
                raise ValueError(
                    f"{a}: is a delta archive; the first checkpoint is the base of the others, so it must hold full archives"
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
    def of(cls, directories: Sequence[Path]) -> Neighbourhood:
        """The archives of `directories`, searched in the order given: the checkpoint directories of a parent, as
        `--recursive` and `jabara.hf` take them."""
        return cls._read({d: archive_files(d) for d in directories})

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

    def every(self) -> Iterator[Path]:
        """Every archive, in search order."""
        return (a for found in self.archives.values() for a in found)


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


def base_by_name_and_crc(archive: Path, ref: BaseRef, near: Neighbourhood) -> Path | None:
    """The archive of `near` that is the base `ref` of `archive` by the rule of `ParentScan`: one with the recorded
    file name and index CRC-32, in another directory than that of `archive`, the first in search order. None when there
    is none."""
    return next(
        (b for b in near.by_crc.get(ref.index_crc, []) if b.name == ref.name and b.parent != archive.parent), None
    )


def damaged_base_by_name_and_crc(archive: Path, ref: BaseRef, near: Neighbourhood) -> Path | None:
    """An archive of `near` whose index does not open but that is the base `ref` of `archive` by the rule of
    `ParentScan`, by the index CRC-32 that its trailer, or the header of its first part, records: the base, there but
    damaged. The first in search order; None when there is none."""
    return next(
        (
            b
            for b in near.unreadable_by_crc.get(ref.index_crc, [])
            if b.name == ref.name and b.parent != archive.parent
        ),
        None,
    )


def missing_base(ref: BaseRef) -> str:
    return f"base {ref.name} (index crc {ref.index_crc}) is missing or changed"


def names(paths: Sequence[Path], like: Path) -> str:
    """The first few of `paths` for a message. A scan reads absolute paths; when the caller gave `like` relative, they
    are shown relative too."""
    shown = ", ".join(str(p if like.is_absolute() else os.path.relpath(p)) for p in paths[:3])
    return shown if len(paths) <= 3 else f"{shown} and {len(paths) - 3} more"  # noqa: PLR2004 - how many to name


class ParentScan:
    """The indexes of the archives in the checkpoint directories `dirs` of one parent, read once and closed: which
    archive each delta archive is written against, and so in which order the directories can be restored.

    A base is found by the file name and index CRC-32 that the delta archive records, among the archives of the
    other directories (`base_by_name_and_crc`). An archive whose index cannot be read names no base and is nobody's;
    reading it fails where it is used. Such an archive still records the index CRC-32 of its index, so `damaged_bases`
    can tell that a base is there but damaged.
    """

    def __init__(self, dirs: Sequence[Path]) -> None:
        self.dirs = list(dirs)
        self.near = Neighbourhood.of(self.dirs)

    def archives(self, directory: Path) -> list[Path]:
        return self.near.archives[directory]

    def sizes(self, archives: Iterable[Path]) -> tuple[int, int]:
        """The raw and the stored tensor bytes of the readable ones of `archives`, archives of the directories."""
        found = [self.near.indexes[a] for a in archives if a in self.near.indexes]
        return sum(i.raw for i in found), sum(i.stored for i in found)

    def resolve(self, archive: Path) -> tuple[list[Path], list[BaseRef]]:
        """The archives of the other directories that `archive` is written against, and the recorded bases that none
        holds."""
        found, missing = [], []
        index = self.near.indexes.get(archive)
        for ref in index.refs if index else []:
            hit = base_by_name_and_crc(archive, ref, self.near)
            if hit is None:
                missing.append(ref)
            else:
                found.append(hit)
        return found, missing

    def damaged_bases(self, archive: Path) -> list[Path]:
        """The archives of the other directories, among those whose index cannot be read, that are the recorded bases
        `resolve` finds missing for `archive` (`damaged_base_by_name_and_crc`)."""
        hits = (damaged_base_by_name_and_crc(archive, ref, self.near) for ref in self.resolve(archive)[1])
        return [b for b in hits if b is not None]

    def chain(self, archive: Path) -> tuple[list[Path], tuple[Path, BaseRef] | None]:
        """The archives that `archive` needs, its bases and theirs in turn, nearest first, and the first base that no
        other directory holds with the archive that is written against it, or None when none is missing. A base that
        a chain reaches twice is listed once."""
        found: list[Path] = []
        pending = [archive]
        while pending:
            current = pending.pop(0)
            bases, missing = self.resolve(current)
            if missing:
                return found, (current, missing[0])
            for b in bases:
                if b not in found and b != archive:
                    found.append(b)
                    pending.append(b)
        return found, None

    def bases(self, directory: Path) -> list[Path]:
        """The base archives that the archives of `directory` need, those they are written against directly. A base of
        theirs that no other directory holds is as much a failure: the restore would stop at it. `ValueError` for a base
        that is missing, naming the archive written against it."""
        out: list[Path] = []
        for a in self.near.archives[directory]:
            _, missing = self.chain(a)
            if missing:
                owner, ref = missing
                raise ValueError(f"{a}: {missing_base(ref)}" if owner == a else f"{a}: {owner}: {missing_base(ref)}")
            out += [b for b in self.resolve(a)[0] if b not in out]
        return out

    def needs(self, directory: Path) -> set[Path]:
        """The other directories that hold an archive that an archive of `directory` is written against."""
        return {b.parent for a in self.near.archives[directory] for b in self.resolve(a)[0]}

    def restore_order(self) -> list[Path]:
        """The directories, dependants first: a directory is restored before any directory that holds an archive it
        needs, because restoring deletes its archives. Natural order otherwise. `ValueError` for a cycle."""
        needs = {d: self.needs(d) for d in self.dirs}
        left, order = list(self.dirs), []
        while left:
            free = next((d for d in left if not any(d in needs[o] for o in left)), None)
            if free is None:
                raise ValueError(
                    f"{names(left, left[0])}: their archives are each other's bases; cannot order the restore"
                )
            left.remove(free)
            order.append(free)
        return order


def dependants(directory: Path, archives: Sequence[Path]) -> list[Path]:
    """The delta archives that cannot be read once `archives`, which are in `directory`, are gone: those written
    against one of them, among the archives of `Neighbourhood.beside(directory)`. Bases match by index CRC-32 alone,
    as `Archive.open` matches (a renamed base still decodes), so an archive with the same index CRC-32 that stays among
    them is a copy that serves, and no archive depends on that CRC. An archive that cannot be read names no base and is
    nobody's."""
    doomed = set()
    for a in archives:
        try:
            doomed.add(index_of(a).crc)
        except (JabaraError, OSError):
            continue
    if not doomed:
        return []
    gone = {file_id(a) for a in archives}
    near = Neighbourhood.beside(directory)
    staying = [(a, near.indexes[a]) for a in near.every() if file_id(a) not in gone and a in near.indexes]
    lost = doomed - {index.crc for _, index in staying}
    return [a for a, index in staying if any(r.index_crc in lost for r in index.refs)]


def refuse_to_orphan(directory: Path, archives: Sequence[Path]) -> None:
    """Raise `ValueError` when deleting `archives`, which `decompress` does unless told to keep them, would leave a
    delta archive of a sibling checkpoint directory without its base. Decompress those first, or keep the archives."""
    if found := dependants(directory, archives):
        raise ValueError(
            f"{directory}: {names(found, directory)} are delta archives written against archives that this would delete; "
            "decompress those first, or pass --keep"
        )


def refuse_to_replace(archive: Path) -> None:
    """Raise `ValueError` when `archive`, which `compress_file` would write over, exists and a delta archive beside it
    (`dependants`) is written against it."""
    if archive.exists() and (needing := dependants(archive.parent, [archive])):
        raise ValueError(
            f"{archive}: is the base of {names(needing, archive)}; replacing it would make them unreadable"
        )


def stranded(kept: Collection[Path], doomed: Iterable[Path], indexes: Mapping[Path, Indexed]) -> list[Path]:
    """The archives of `kept`, which stay, written against a base of which every copy is among `doomed`, which go.
    Bases match by index CRC-32 alone, as `Archive.open` matches, so a renamed base counts and a copy that stays
    serves; an archive of `kept` that reaches one that goes (a symbolic link to it) is no copy, which `file_id` tells.
    An archive missing from `indexes` (its index does not open) is neither."""
    going = [a for a in doomed if a in indexes]
    gone = {file_id(a) for a in going}
    deleted = {indexes[a].crc for a in going}
    stays = {indexes[a].crc for a in kept if a in indexes and file_id(a) not in gone}
    return [a for a in kept if a in indexes and any(r.index_crc in deleted - stays for r in indexes[a].refs)]


def refuse_to_strand(path: Path, scan: ParentScan, linked: Collection[Path]) -> None:
    """Refuse a restore of the directories of `scan` without --keep that would delete the only copy of a base of a
    linked archive, which stays (`stranded`)."""
    near = scan.near
    if needing := stranded(linked, (a for a in near.every() if a not in linked), near.indexes):
        raise ValueError(
            f"{path}: {', '.join(str(a) for a in needing)} are linked delta archives, which decompress leaves "
            "alone, written against archives that this would delete; nothing was restored; pass --keep"
        )


def refuse_to_delete_bases(directory: Path, left: Sequence[Path], deleted: Sequence[Path]) -> None:
    """Raise `ValueError` when a linked delta archive that `decompress_dir` leaves alone (`left`) is written against
    one of the archives it would delete (`deleted`), before anything changes (`stranded`). An index that does not
    open raises its error here."""
    indexes = {a: index_of(a) for a in [*left, *deleted]}
    if needing := stranded(left, deleted, indexes):
        raise ValueError(
            f"{directory}: {names(needing, directory)} are linked delta archives, left alone, written against "
            "archives that this would delete; decompress them first, or pass keep"
        )


def run_checkpoints(run_dir: str) -> list[Path]:
    """The `checkpoint-<n>` directories of a Trainer run, where `jabara.hf` looks for a base to write against and
    which it rotates: found by name, in no order, a symbolic link to a directory included."""
    return [d for d in Path(run_dir).glob("checkpoint-*") if d.is_dir() and re.fullmatch(r"checkpoint-[0-9]+", d.name)]


def is_full_base(directory: Path) -> bool:
    """Whether `jabara.hf` writes against `directory`: it holds an archive, every checkpoint file of it, a linked one
    included, has its archive, every index opens, and no archive is a delta."""
    archives = sorted(directory.glob(f"*{SUFFIX}"))
    if not archives or any(not p.with_name(p.name + SUFFIX).exists() for p in checkpoint_files(directory, links=True)):
        return False
    for a in archives:
        try:
            with Archive.open(a) as opened:
                if opened.index.base_refs():
                    return False
        except (JabaraError, OSError):
            return False  # a damaged archive is no base; it must not stop every later save
    return True


def sibling_bases(archive: Path) -> list[Path] | None:
    """The archives that the delta archive `archive` is written against, found among the checkpoint directories of
    the parent of its own (`ParentScan`), as a `jabara.hf` resume restores it; None for a full archive.
    `BaseMismatchError` names a base that no sibling holds."""
    with Archive.open(archive) as a:
        if not a.index.base_refs():
            return None
    found, missing = ParentScan(checkpoint_dirs(archive.parent.parent)).resolve(archive)
    if missing:
        raise BaseMismatchError(f"{archive}: {missing_base(missing[0])}")
    return found
