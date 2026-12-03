"""Which archive is the base of a delta archive, whether a directory can serve as a base, and which archives may not
be deleted or replaced because a delta archive needs them, by one rule. See DESIGN.md, "Files".

- `Scan` answers every question about bases from one neighbourhood (its docstring states the rule), reading each
  directory listing and each index once: the base of a recorded `BaseRef` (`find`, `bases`, `chain`, `candidates`),
  what a checkpoint directory needs (`needs`, `restore_order`), and which delta archives deleting some archives
  would leave without a base (`dependants`). `Chain` opens an archive with its bases.
- Whether a directory can serve as a base: `refuse_incomplete_base` (to write against `--base`),
  `refuse_delta_first` (the first checkpoint of `--delta`), and `full_base`, both of them (`jabara.hf`).
- Guards: `refuse_to_replace` (`compress_file`), `refuse_to_delete` (`decompress` without --keep), and
  `refuse_to_delete_bases` (a linked delta archive that `decompress_dir` leaves alone).

`jabara.files` calls this module, so what these answers depend on lives here too: the archives of a directory, its
checkpoint files, the checkpoint directories of a parent, the `checkpoint-<n>` directories of a Trainer run, and which
files are linked. `jabara.files` publishes `checkpoint_files` and `checkpoint_dirs`.
"""

from __future__ import annotations

import os
import re
import struct
from collections.abc import Callable, Iterable, Sequence
from contextlib import ExitStack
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


class _Found(NamedTuple):
    """A base found for a recorded `BaseRef`: the archive, why it is damaged (None when its index opens), and whether
    it is usable (`Scan._usable`). One that is not usable is the base only for want of another: reading through it
    fails further down."""

    path: Path
    damaged: str | None
    usable: bool


class _Index(NamedTuple):
    """The archives of some directories, in search order: the readable ones by index CRC-32, and the others by the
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
    the archive itself: of several, ordered by the recorded file name first and then by the search order, the first
    that is usable (every base down its chain is found in turn, each usable, by indexes alone), else the first. With
    none, an archive of the neighbourhood with the recorded name whose index does not open but whose trailer or first
    part records that CRC is the base, damaged. A guard looks at the same list from the base's side, hidden and linked directories included:
    every directory whose neighbourhood holds the archive.
    """

    def __init__(self) -> None:
        self._subdirs: dict[tuple[Path, bool], list[Path]] = {}
        self._usable_known: dict[Path, bool] = {}
        self._resolving: set[Path] = set()
        self._located: dict[tuple[Path, str, int], _Found | None] = {}
        self._listed: dict[Path, list[str]] = {}
        self._read: dict[Path, Indexed | _Unreadable] = {}
        self._restores: dict[Path, str | None] = {}
        self._near: dict[Path, list[_Index]] = {}
        self._indexes: dict[tuple[Path, bool], _Index] = {}
        self._ids: dict[Path, tuple[int, int] | None] = {}
        self._gone: set[tuple[int, int] | None] = set()
        self._failed: dict[Path, tuple[Path, str]] = {}

    def archives(self, directory: Path) -> list[Path]:
        """The `*.jbr` files of `directory`, in name order, spelled from `directory`."""
        key = Path(os.path.abspath(directory))
        if key not in self._listed:
            try:
                self._listed[key] = [p.name for p in archive_files(key)]
            except OSError:
                self._listed[key] = []
        listed = [directory / n for n in self._listed[key]]
        return [a for a in listed if file_id(a) not in self._gone] if self._gone else listed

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

    def _groups(self, directory: Path, *, every: bool) -> list[tuple[tuple[Path, bool], list[Path]]]:
        """The neighbourhood of an archive in `directory`, absolute, in search order, as groups keyed by the
        directory listed and whether the group is its own: `directory` with its subdirectories, then for each parent
        its subdirectories with itself, a group that every subdirectory of that parent shares. With `every`, hidden
        and linked subdirectories too, which only a guard looks at."""
        here = Path(os.path.abspath(directory))
        # abspath normalises `..` without resolving links. Only a `here` that is itself a link has a second parent,
        # the one it is really in; a link further up leads both parents to the same directory.
        parents = [here.parent, here.resolve().parent] if here.is_symlink() else [here.parent]
        own = ((here, True), [here, *self._kids(here, every=every)])
        return [own, *(((p, False), [*self._kids(p, every=every), p]) for p in dict.fromkeys(parents))]

    def _watched(self, doomed: Sequence[Path]) -> list[Path]:
        """The directories, absolute, whose neighbourhood holds one of `doomed`, hidden and linked ones included: the
        neighbourhood of each one's directory with `every`, which is that list seen from the other side. Each
        directory and each group is taken once, so a parent of many checkpoints is listed once."""
        groups: dict[tuple[Path, bool], list[Path]] = {}
        for d in dict.fromkeys(Path(os.path.abspath(a.parent)) for a in doomed):
            for key, dirs in self._groups(d, every=True):
                groups.setdefault(key, dirs)
        seen, found = set(), []
        for d in (d for dirs in groups.values() for d in dirs):
            if (ident := self._dir_id(d)) is not None and ident not in seen:
                seen.add(ident)
                found.append(d)
        return found

    def _dir_id(self, directory: Path) -> tuple[int, int] | None:
        """`file_id` of a directory, read once: directories do not move during a command."""
        if directory not in self._ids:
            self._ids[directory] = file_id(directory)
        return self._ids[directory]

    def _kids(self, directory: Path, *, every: bool) -> list[Path]:
        if (directory, every) not in self._subdirs:
            self._subdirs[directory, every] = _subdirs(directory, every=every)
        return self._subdirs[directory, every]

    def near(self, directory: Path) -> list[_Index]:
        """The archives of the neighbourhood of an archive in `directory`, in search order, as one index by CRC-32 per
        group of `_groups`, so a parent of many checkpoints is indexed once. An archive may appear in two of them;
        the first place counts."""
        here = Path(os.path.abspath(directory))
        if here not in self._near:
            self._near[here] = [self._index(key, dirs) for key, dirs in self._groups(here, every=False)]
        return self._near[here]

    def _index(self, key: tuple[Path, bool], dirs: list[Path]) -> _Index:
        if key not in self._indexes:
            by_crc: dict[int, list[Path]] = {}
            damaged: dict[int, list[Path]] = {}
            for a in (a for d in dirs for a in self.archives(d)):
                read = self.read(a)
                if isinstance(read, Indexed):
                    by_crc.setdefault(read.crc, []).append(a)
                elif read.crc is not None:
                    damaged.setdefault(read.crc, []).append(a)
            self._indexes[key] = _Index(by_crc, damaged)
        return self._indexes[key]

    def locate(self, archive: Path, ref: BaseRef) -> _Found | None:
        """The base `ref` of `archive`, spelled as `archive` is; None when it is missing."""
        hit = self._locate(Path(os.path.abspath(archive)), ref, 0)[0]
        return None if hit is None else hit._replace(path=_spelled(hit.path, archive))

    def _locate(self, archive: Path, ref: BaseRef, depth: int) -> tuple[_Found | None, bool]:
        """`locate` for `archive`, absolute, `depth` links below the archive first asked about, and whether the
        answer holds whatever that depth (`_usable`). Only such an answer is kept: a chain is looked up once to choose
        and again as `Chain` opens it."""
        key = (archive, ref.name, ref.index_crc)
        if key in self._located:
            return self._located[key], True
        found = self._candidates(archive, ref)
        hit, settled = None, True
        for a in found:
            usable, sure = self._usable(a, depth)
            settled = settled and sure
            if usable:
                hit = _Found(a, None, usable=True)
                break
        else:
            hit = _Found(found[0], None, usable=False) if found else self._damaged(archive, ref)
        if settled:
            self._located[key] = hit
        return hit, settled

    def _candidates(self, archive: Path, ref: BaseRef) -> list[Path]:
        """The archives of the neighbourhood of `archive`, absolute, whose index opens with the index CRC-32 of
        `ref`, other than `archive` itself: the recorded name first, then the search order."""
        me = file_id(archive)
        found: list[Path] = []
        for index in self.near(archive.parent):
            found += [a for a in index.by_crc.get(ref.index_crc, []) if a not in found and file_id(a) != me]
        found.sort(key=lambda a: a.name != ref.name)  # stable: the search order among those of one name
        return found

    def _damaged(self, archive: Path, ref: BaseRef) -> _Found | None:
        for a in (a for index in self.near(archive.parent) for a in index.damaged.get(ref.index_crc, [])):
            if a.name == ref.name:
                return _Found(a, cast("_Unreadable", self.read(a)).reason, usable=False)
        return None

    def _usable(self, archive: Path, depth: int) -> tuple[bool, bool]:
        """Whether `archive`, absolute, `depth` links below the archive first asked about, can serve as a base: its
        index opens and each of its bases is found, usable in turn, down the chain. Indexes only; no chunk is read.
        And whether that answer holds whatever the depth, which only such an answer is kept for.

        Past the longest chain that `Chain` opens, a candidate counts as usable without a look: `Chain` refuses the
        chain for its length before it reaches that link, whichever candidates it takes, since an index CRC-32 fixes
        the bases behind it. That answer depends on where the lookup started, so it is not kept, nor any answer it
        decided; a break found within the limit holds from wherever the lookup starts. A chain that comes back to an
        archive, which only a forged index CRC-32 makes, is not usable."""
        if archive in self._usable_known:
            return self._usable_known[archive], True
        if depth > _container.MAX_CHAIN:
            return True, False
        if archive in self._resolving:
            return False, True
        index = self.read(archive)
        usable, settled = isinstance(index, Indexed), True
        if isinstance(index, Indexed):
            self._resolving.add(archive)
            try:
                for r in index.refs:
                    hit, sure = self._locate(archive, r, depth + 1)
                    if hit is None or not hit.usable:
                        usable, settled = False, True
                        break
                    settled = settled and sure
            finally:
                self._resolving.discard(archive)
        if settled:
            self._usable_known[archive] = usable
        return usable, settled

    def find(self, archive: Path, ref: BaseRef) -> Path:
        """The base `ref` of `archive`: the usable one, else the first candidate, whose chain gives the error as
        `Chain` opens it. `BaseMismatchError` when it is missing or damaged."""
        hit = self.locate(archive, ref)
        if hit is None:
            raise BaseMismatchError(f"{archive}: {missing_base(ref)}")
        if hit.damaged is not None:
            raise BaseMismatchError(f"{archive}: {damaged_base(ref, hit.damaged)}")
        return hit.path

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
        return [h.path for h in hits if h is not None]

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

    def _unrestored(self, archive: Path) -> str | None:
        """Why `archive`, opened with its bases, does not decode every chunk to its CRC-32 (`Archive.verify`); None
        when it does. Each archive is verified once."""
        key = Path(os.path.abspath(archive))
        if key not in self._restores:
            try:
                with ExitStack() as stack:
                    Chain(stack, self).open(key).verify()
                self._restores[key] = None
            except (JabaraError, OSError, ValueError) as e:
                self._restores[key] = " ".join(str(e).split()).removeprefix(f"{key}: ")
        return self._restores[key]

    def failed_copy(self, needing: Sequence[Path], like: Path) -> str:
        """For a refusal about `needing`, delta archives that `dependants` returned: the first copy that one of them
        would read once the base is gone and that does not restore, spelled as `names` spells paths, and why, as a
        clause to append; empty when there is none."""
        for y in needing:
            if (failed := self._failed.get(Path(os.path.abspath(y)))) is not None:
                return f"; the copy {names([failed[0]], like)} does not count, since it does not restore: {failed[1]}"
        return ""

    def dependants(self, doomed: Sequence[Path], among: Iterable[Path] | None = None) -> list[Path]:
        """The delta archives that cannot be read once `doomed` are gone: written against one of them, by index
        CRC-32, or, for one whose index does not open, by its name and the index CRC-32 it records (a damaged base is
        still the base), unless the base that its readers would then find restores (`Archive.verify`): a copy lifts
        the protection only when it is the one read in its place, and only once it is shown to restore. Searched
        among `among`, else among the archives of every directory whose neighbourhood holds one of `doomed`, hidden
        and linked ones included. One of `doomed` under another name (a link to it) is no copy and no dependant."""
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
            among = [y for d in self._watched(doomed) for y in self.archives(d)]
        after = self._without(gone)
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
                and any(self._lost(after, y, r) for r in hit)
            ):
                found[key] = y
        return list(found.values())

    def _without(self, gone: set[tuple[int, int] | None]) -> Scan:
        """A scan that sees the files as readers will once `gone` are deleted. It shares what they do not change: the
        listings, the indexes and the subdirectories read."""
        after = Scan()
        after._listed, after._read, after._subdirs, after._ids = self._listed, self._read, self._subdirs, self._ids
        after._gone = gone
        return after

    def _lost(self, after: Scan, archive: Path, ref: BaseRef) -> bool:
        """Whether `archive` cannot read its base `ref` in `after`: none is found there, or the one found does not
        restore, which is kept for the refusal (`failed_copy`)."""
        hit = after.locate(archive, ref)
        if hit is None or hit.damaged is not None:
            return True
        if (why := after._unrestored(hit.path)) is None:
            return False
        self._failed.setdefault(Path(os.path.abspath(archive)), (hit.path, why))
        return True

    def restore_order(self, dirs: Sequence[Path]) -> list[Path]:
        """`dirs`, dependants first: a directory is restored before any directory that holds an archive it needs,
        because restoring deletes its archives. Natural order otherwise. `ValueError` for a cycle."""
        spelled = {Path(os.path.abspath(d)): d for d in dirs}
        needs = {d: {spelled[n] for n in self.needs(d) if n in spelled} - {d} for d in dirs}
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


def refuse_to_replace(archive: Path) -> None:
    """Raise `ValueError` when `archive`, which `compress_file` would write over, exists and a delta archive needs it
    (`Scan.dependants`): a damaged one too, which its name and the index CRC-32 it records still tell."""
    scan = Scan()
    if archive.exists() and (needing := scan.dependants([archive])):
        raise ValueError(
            f"{archive}: is the base of {names(needing, archive)}; replacing it would make them unreadable"
            + scan.failed_copy(needing, archive)
        )


def refuse_to_delete(
    path: Path,
    doomed: Sequence[Path],
    scan: Scan,
    linked: Callable[[Path], bool] | None = None,
    *,
    keep: str = "--keep",
) -> None:
    """Raise `ValueError` when deleting `doomed`, which `decompress` does without keep, would leave a delta archive
    that stays without its base (`Scan.dependants`): first for one that `linked` says decompress leaves alone, which
    no order of the restore can save, then for any other. `path` is what the caller was given, and `keep` how the
    caller spells keeping the archives (`--keep` on the command line, `keep=True` in Python)."""
    needing = scan.dependants(doomed)
    if linked and (stays := [a for a in needing if linked(a)]):
        shown = ", ".join(str(a if path.is_absolute() else os.path.relpath(a)) for a in stays)
        raise ValueError(
            f"{path}: {shown} are linked delta archives, which decompress leaves alone, written against archives "
            f"that this would delete; nothing was restored; pass {keep}" + scan.failed_copy(stays, path)
        )
    if needing:
        raise ValueError(
            f"{path}: {names(needing, path)} are delta archives written against archives that this would delete; "
            f"decompress those first, or pass {keep}" + scan.failed_copy(needing, path)
        )


def refuse_to_delete_bases(directory: Path, left: Sequence[Path], deleted: Sequence[Path]) -> None:
    """Raise `ValueError` when a linked delta archive that `decompress_dir` leaves alone (`left`) is written against
    one of the archives it would delete (`deleted`), before anything changes (`Scan.dependants` among `left`). An
    index of `left` that does not open raises its error here: that archive might be written against them."""
    for a in left:
        index_of(a)
    scan = Scan()
    if needing := scan.dependants(deleted, among=left):
        raise ValueError(
            f"{directory}: {names(needing, directory)} are linked delta archives, left alone, written against "
            "archives that this would delete; decompress them first, or pass keep"
            + scan.failed_copy(needing, directory)
        )
