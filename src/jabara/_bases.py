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
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, cast

from jabara import container as _container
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


def _subdirs(directory: Path, *, every: bool) -> list[Path]:
    """The subdirectories of `directory` in natural order of name; with `every`, hidden ones and symbolic links to
    directories too. None of a directory it may not read: the parent of an archive can be any directory. The entries
    of the listing tell their type, so no entry is looked up again."""
    try:
        with os.scandir(directory) as entries:
            kids = [
                Path(e.path)
                for e in entries
                if (e.is_dir(follow_symlinks=False) and (every or not e.name.startswith(".")))
                or (every and e.is_symlink() and e.is_dir())
            ]
    except OSError:
        return []
    return sorted(kids, key=lambda d: _natural_key(d.name))


def _spelled(found: Path, like: Path) -> Path:
    """`found`, an absolute path, spelled relative to the current directory when `like` is relative, as a command
    given a relative path names what it finds; absolute where no relative path reaches it (another drive)."""
    if like.is_absolute():
        return found
    try:
        return Path(os.path.relpath(found))
    except ValueError:
        return found


class _Unreadable(NamedTuple):
    """An archive whose index does not open: the index CRC-32 that its trailer, or the header of its first part,
    records (None when that is not there either), and why it does not open."""

    crc: int | None
    reason: str


class _Near(NamedTuple):
    """The archives of one neighbourhood, in search order: the readable ones by index CRC-32, and the others by the
    index CRC-32 they record."""

    by_crc: dict[int, list[Path]]
    damaged: dict[int, list[Path]]


class Scan:
    """Finds base archives and the archives that need them, by one rule (DESIGN.md, "Files"), reading each
    directory listing and each archive's index once, when first asked. It does not follow later changes on disk:
    build another.

    The neighbourhood of an archive in directory `D` with parent `P` is `D`, the subdirectories of `D`, the other
    subdirectories of `P` in natural order, and `P`, skipping hidden directories and symbolic links to directories;
    for a `D` reached through a link, both the parent its path names and the parent it is really in. A base `BaseRef`
    of an archive is an archive of its neighbourhood whose index opens and has the recorded index CRC-32, other than
    the archive itself; the recorded file name only puts first the one that has it, then the search order goes. With
    none, an archive of the neighbourhood with the recorded name whose index does not open but whose trailer or first
    part records that CRC is the base, damaged. A guard looks further than a reader: at every directory whose
    neighbourhood holds the archive, hidden and linked ones included.
    """

    def __init__(self) -> None:
        self._subdirs: dict[tuple[Path, bool], list[Path]] = {}
        self._around: dict[tuple[Path, bool], list[Path]] = {}
        self._listed: dict[Path, list[str]] = {}
        self._read: dict[Path, Indexed | _Unreadable] = {}
        self._restores: dict[Path, bool] = {}
        self._near: dict[Path, _Near] = {}
        self._ids: dict[Path, tuple[int, int] | None] = {}

    def archives(self, directory: Path) -> list[Path]:
        """The `*.jbr` files of `directory`, in name order, spelled from `directory`."""
        key = Path(os.path.abspath(directory))
        if key not in self._listed:
            try:
                self._listed[key] = [p.name for p in archive_files(key)]
            except OSError:
                self._listed[key] = []
        return [directory / n for n in self._listed[key]]

    def read(self, archive: Path) -> Indexed | _Unreadable:
        key = Path(os.path.abspath(archive))
        if key not in self._read:
            try:
                self._read[key] = index_of(key)
            except (JabaraError, OSError) as e:
                self._read[key] = _Unreadable(recorded_crc(key), " ".join(str(e).split()))
        return self._read[key]

    def remember(self, archive: Archive) -> Indexed:
        """The index of `archive`, already open, kept so that it is not read again."""
        chunks = [c for t in archive.index.tensors for c in t.chunks]
        index = Indexed(
            archive.index_crc,
            archive.index.base_refs(),
            sum(c.raw_length for c in chunks),
            sum(c.length for c in chunks),
        )
        self._read[Path(os.path.abspath(archive.path))] = index
        return index

    def known(self, archive: Path) -> bool:
        return Path(os.path.abspath(archive)) in self._read

    def _dirs(self, directory: Path, *, every: bool) -> list[Path]:
        """The neighbourhood of an archive in `directory`, absolute; with `every`, hidden and linked subdirectories
        too, which only a guard looks at."""
        here = Path(os.path.abspath(directory))
        if (here, every) not in self._around:
            dirs = [here, *self._kids(here, every=every)]
            # abspath normalises `..` without resolving links. Only a `here` that is itself a link has a second parent,
            # the one it is really in; a link further up leads both parents to the same directory.
            parents = [here.parent, here.resolve().parent] if here.is_symlink() else [here.parent]
            for parent in dict.fromkeys(parents):
                dirs += [*self._kids(parent, every=every), parent]
            seen, found = set(), []
            for d in dirs:
                if (key := self._dir_id(d)) is not None and key not in seen:
                    seen.add(key)
                    found.append(d)
            self._around[here, every] = found
        return self._around[here, every]

    def _dir_id(self, directory: Path) -> tuple[int, int] | None:
        """`file_id` of a directory, read once: directories do not move during a command."""
        if directory not in self._ids:
            self._ids[directory] = file_id(directory)
        return self._ids[directory]

    def _kids(self, directory: Path, *, every: bool) -> list[Path]:
        if (directory, every) not in self._subdirs:
            self._subdirs[directory, every] = _subdirs(directory, every=every)
        return self._subdirs[directory, every]

    def near(self, directory: Path) -> _Near:
        """The archives of the neighbourhood of an archive in `directory`, in search order, by index CRC-32: the
        readable ones by the CRC of their index and the others by the CRC they record."""
        here = Path(os.path.abspath(directory))
        if here not in self._near:
            every = [a for d in self._dirs(here, every=False) for a in self.archives(d)]
            by_crc: dict[int, list[Path]] = {}
            damaged: dict[int, list[Path]] = {}
            for a in every:
                read = self.read(a)
                if isinstance(read, Indexed):
                    by_crc.setdefault(read.crc, []).append(a)
                elif read.crc is not None:
                    damaged.setdefault(read.crc, []).append(a)
            self._near[here] = _Near(by_crc, damaged)
        return self._near[here]

    def locate(self, archive: Path, ref: BaseRef) -> tuple[Path, str | None] | None:
        """The base `ref` of `archive`, with why it is damaged or None when its index opens; None when it is
        missing."""
        near = self.near(archive.parent)
        me = file_id(archive)
        found = [a for a in near.by_crc.get(ref.index_crc, []) if file_id(a) != me]
        if found:
            return _spelled(next((a for a in found if a.name == ref.name), found[0]), archive), None
        for a in near.damaged.get(ref.index_crc, []):
            if a.name == ref.name:
                return _spelled(a, archive), cast("_Unreadable", self.read(a)).reason
        return None

    def find(self, archive: Path, ref: BaseRef) -> Path:
        """The base `ref` of `archive`. `BaseMismatchError` when it is missing or damaged."""
        hit = self.locate(archive, ref)
        if hit is None:
            raise BaseMismatchError(f"{archive}: {missing_base(ref)}")
        if hit[1] is not None:
            raise BaseMismatchError(f"{archive}: {damaged_base(ref, hit[1])}")
        return hit[0]

    def bases(self, archive: Path) -> list[Path]:
        """The archives that `archive` is written against (`find`); none for an archive whose index does not open,
        which fails where it is read."""
        index = self.read(archive)
        return [self.find(archive, r) for r in index.refs] if isinstance(index, Indexed) else []

    def candidates(self, archive: Path) -> list[Path]:
        """The bases of `archive` that are there, the damaged ones included: what checks it can be given, so that a
        damaged base is blamed as damaged and a missing one as missing."""
        index = self.read(archive)
        hits = [self.locate(archive, r) for r in index.refs] if isinstance(index, Indexed) else []
        return [h[0] for h in hits if h is not None]

    def chain(self, archive: Path) -> list[Path]:
        """The archives that `archive` needs, its bases and theirs in turn, nearest first, each once.
        `BaseMismatchError` for one missing or damaged, naming, when it is not a base of `archive` itself, the archive
        written against it (`<archive>: <owner>: base ...`)."""
        found: dict[str, Path] = {}
        pending = [archive]
        while pending:
            current = pending.pop(0)
            try:
                bases = self.bases(current)
            except BaseMismatchError as e:
                if current is archive:
                    raise
                raise BaseMismatchError(f"{archive}: {e}") from None
            for b in bases:
                if (key := os.path.abspath(b)) not in found and key != os.path.abspath(archive):
                    found[key] = b
                    pending.append(b)
        return list(found.values())

    def needs(self, directory: Path) -> set[Path]:
        """The directories, absolute, that hold an archive, intact or damaged, that an archive of `directory` is
        written against."""
        return {Path(os.path.abspath(b.parent)) for a in self.archives(directory) for b in self.candidates(a)}

    def sizes(self, archives: Iterable[Path]) -> tuple[int, int]:
        """The raw and the stored tensor bytes of the readable ones of `archives`."""
        found = [i for a in archives if isinstance(i := self.read(a), Indexed)]
        return sum(i.raw for i in found), sum(i.stored for i in found)

    def restores(self, archive: Path) -> bool:
        """Whether `archive`, opened with its bases, decodes every chunk to its CRC-32 (`Archive.verify`)."""
        key = Path(os.path.abspath(archive))
        if key not in self._restores:
            try:
                with ExitStack() as stack:
                    Chain(stack, self).open(archive).verify()
                self._restores[key] = True
            except (JabaraError, OSError, ValueError):
                self._restores[key] = False
        return self._restores[key]

    def dependants(self, doomed: Sequence[Path], among: Iterable[Path] | None = None) -> list[Path]:
        """The delta archives that cannot be read once `doomed` are gone: written against one of them, by index
        CRC-32, or, for one whose index does not open, by its name and the index CRC-32 it records (a damaged base is
        still the base), when no other archive with that CRC-32 in their neighbourhood restores (`restores`): a copy
        lifts the protection only once it is shown to restore. Searched among `among`, else among the archives of
        every directory whose neighbourhood holds one of `doomed`, hidden and linked ones included. One of `doomed`
        under another name (a link to it) is no copy and no dependant."""
        keys: set[tuple[int, str | None]] = set()
        for a in doomed:
            r = self.read(a)
            if isinstance(r, Indexed):
                keys.add((r.crc, None))
            elif r.crc is not None:
                keys.add((r.crc, a.name))
        if not keys:
            return []
        gone = {file_id(a) for a in doomed} | {None}  # a file deleted since it was listed is no copy and no dependant
        if among is None:
            dirs = dict.fromkeys(d for a in doomed for d in self._dirs(a.parent, every=True))
            among = [y for d in dirs for y in self.archives(d)]
        found: dict[tuple[int, int] | None, Path] = {}
        for y in among:
            index = self.read(y)
            if not isinstance(index, Indexed):
                continue
            hit = [r for r in index.refs if (r.index_crc, None) in keys or (r.index_crc, r.name) in keys]
            if (
                hit
                and (key := file_id(y)) not in gone
                and key not in found
                and any(self._lost(y, r, gone) for r in hit)
            ):
                found[key] = y
        return list(found.values())

    def _lost(self, archive: Path, ref: BaseRef, gone: set[tuple[int, int] | None]) -> bool:
        copies = (a for a in self.near(archive.parent).by_crc.get(ref.index_crc, []) if file_id(a) not in gone)
        return not any(self.restores(a) for a in copies)

    def restore_order(self, dirs: Sequence[Path]) -> list[Path]:
        """`dirs`, dependants first: a directory is restored before any directory that holds an archive it needs,
        because restoring deletes its archives. Natural order otherwise. `ValueError` for a cycle."""
        absolute = {d: Path(os.path.abspath(d)) for d in dirs}
        need = {d: self.needs(d) for d in dirs}
        needs = {d: {o for o in dirs if absolute[o] in need[d] and o != d} for d in dirs}
        left, order = list(dirs), []
        while left:
            free = next((d for d in left if not any(d in needs[o] for o in left)), None)
            if free is None:
                raise ValueError(
                    f"{names(left, left[0])}: their archives are each other's bases; cannot order the restore"
                )
            left.remove(free)
            order.append(free)
        return order


class Chain:
    """Opens archives together with the archives they are written against (`Scan.find`), and closes all of them
    with `stack`. An archive is opened once, however many others are written against it. `writing` lets one more
    link through: a base for a new archive may have as many behind it as an archive that is read, and
    `write_archive` refuses the new one with its own message."""

    def __init__(self, stack: ExitStack, scan: Scan | None = None, *, writing: bool = False) -> None:
        self.stack = stack
        self.scan = scan or Scan()
        self.writing = writing
        self._opened: dict[str, Archive] = {}

    def open(self, path: Path, trail: tuple[str, ...] = ()) -> Archive:
        key = os.path.realpath(path)
        if key in self._opened:
            return self._opened[key]
        if key in trail:
            raise BaseMismatchError(f"{path}: is, through its bases, written against itself")
        limit = _container.MAX_CHAIN  # read when called: a test lifts it to write an older, longer chain
        # `path` is a base, so the archive it is opened for has one more behind it than `trail` holds.
        if len(trail) >= limit + self.writing:
            raise BaseMismatchError(
                f"{path}: is more than {limit} archives down a chain of bases; keep a long run as several parents"
            )
        archive: Archive | None = None
        if self.scan.known(path):
            index = self.scan.read(path)
            refs = index.refs if isinstance(index, Indexed) else []
        else:  # the first archive of a chain, which no scan has read: its own open tells whether it has bases
            archive = Archive.open(path)
            try:
                refs = self.scan.remember(archive).refs
            except BaseException:
                archive.close()
                raise
            if refs:
                archive.close()
                archive = None
        if archive is None:
            bases = [self.open(self.scan.find(path, r), (*trail, key)) for r in refs]
            archive = Archive.open(path, base=bases)
        self._opened[key] = self.stack.enter_context(archive)
        return self._opened[key]


def damaged_base(ref: BaseRef, reason: str) -> str:
    return f"base {ref.name} (index crc {ref.index_crc}) is damaged: {reason}"


def run_checkpoint_dirs(run_dir: str) -> list[Path]:
    """The `checkpoint-<n>` directories of a Trainer run, where `jabara.hf` looks for a base to write against and
    which it rotates, in no order. A symbolic link to a directory is left out, as the neighbourhood of an archive
    leaves it out: a base there would not be found on resume, and the adapter never deletes through a link."""
    return [
        d
        for d in Path(run_dir).glob("checkpoint-*")
        if d.is_dir() and not d.is_symlink() and re.fullmatch(r"checkpoint-[0-9]+", d.name)
    ]


def full_base(directory: Path) -> bool:
    """Whether `jabara.hf` writes against `directory`: it holds an archive, every checkpoint file of it, a linked one
    included, has its archive (`refuse_incomplete_base`), every index opens, and no archive is a delta
    (`refuse_delta_first`). Indexes only; no chunk is read."""
    if not archive_files(directory):
        return False
    try:
        refuse_incomplete_base(directory)
        refuse_delta_first(directory)
    except (ValueError, JabaraError, OSError):
        return False  # a damaged archive is no base; it must not stop every later save
    return True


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
    """Raise `ValueError` when `archive`, which `compress_file` would write over, exists and a delta archive needs it
    (`Scan.dependants`): a damaged one too, which its name and the index CRC-32 it records still tell."""
    if archive.exists() and (needing := Scan().dependants([archive])):
        raise ValueError(
            f"{archive}: is the base of {names(needing, archive)}; replacing it would make them unreadable"
        )


def refuse_to_delete(
    path: Path, doomed: Sequence[Path], scan: Scan, linked: Callable[[Path], bool] | None = None
) -> None:
    """Raise `ValueError` when deleting `doomed`, which `decompress` does without --keep, would leave a delta archive
    that stays without its base (`Scan.dependants`): first for one that `linked` says decompress leaves alone, which
    no order of the restore can save, then for any other. `path` is what the command was given."""
    needing = scan.dependants(doomed)
    if linked and (stays := [a for a in needing if linked(a)]):
        shown = ", ".join(str(a if path.is_absolute() else os.path.relpath(a)) for a in stays)
        raise ValueError(
            f"{path}: {shown} are linked delta archives, which decompress leaves alone, written against archives "
            "that this would delete; nothing was restored; pass --keep"
        )
    if needing:
        raise ValueError(
            f"{path}: {names(needing, path)} are delta archives written against archives that this would delete; "
            "decompress those first, or pass --keep"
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
    one of the archives it would delete (`deleted`), before anything changes (`Scan.dependants` among `left`). An
    index of `left` that does not open raises its error here: that archive might be written against them."""
    for a in left:
        index_of(a)
    if needing := Scan().dependants(deleted, among=left):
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
