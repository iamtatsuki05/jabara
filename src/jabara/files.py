"""Compress and restore checkpoint files and directories. See DESIGN.md."""

from __future__ import annotations

__all__ = [
    "MAX_CHAIN",
    "SUFFIX",
    "Mismatch",
    "archive_differs",
    "checkpoint_dirs",
    "checkpoint_files",
    "compress_dir",
    "compress_file",
    "decompress_dir",
    "decompress_file",
    "export_weights",
    "join_archive",
    "load_records",
    "restore",
    "split_archive",
]

import io
import json
import os
import re
import shlex
import shutil
import struct
import warnings
import zlib
from collections.abc import Collection, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Literal, NamedTuple

from pydantic import BaseModel, JsonValue

from jabara import _durable
from jabara import container as _container
from jabara import parts as _parts
from jabara._pool import _thread_count
from jabara.assign import Assigner, CodecChoice, DefaultAssigner, UniformAssigner
from jabara.container import (
    _TRAILER,
    MAGIC,
    MAGIC_END,
    Archive,
    ArchiveIndex,
    ArchiveInfo,
    BaseRef,
    _check_base_chain,
    _make_source,
    _read_source,
    _Source,
    write_archive,
)
from jabara.errors import (
    ArchiveFormatError,
    BaseMismatchError,
    JabaraError,
    LinkLeftAloneWarning,
    LossyNotAllowedError,
    MissingDependencyError,
    UnsupportedDtypeError,
)
from jabara.formats import (
    CheckpointFormat,
    Split,
    file_patterns,
    format_in_directory,
    format_of_file,
    format_of_kind,
)
from jabara.formats.safetensors import _DTYPES, write_safetensors
from jabara.torch import load_state
from jabara.types import TensorMeta, TensorRecord, as_memoryview

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

#: The suffix an archive adds to the name of the file it restores.
SUFFIX = ".jbr"
#: The name of the tensor that holds the bytes of a file that are not tensor data (see `Split.remainder`).
REMAINDER = "(remainder)"
_SAFETENSORS_DTYPES = {name: code for code, name in _DTYPES.items()}
BASE_FALLBACK = CodecChoice(codec_id="bytegroup-zstd/1")
DELTA_CODEC = CodecChoice(codec_id="xor-delta/1", fallback=BASE_FALLBACK)
_READ = 1 << 24  # bytes read at a time to checksum a file


def _archive_files(directory: Path) -> list[Path]:
    return [p for p in sorted(directory.glob(f"*{SUFFIX}")) if p.is_file()]


@contextmanager
def open_bases(
    base: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] | None, *, to_write: bool = False
) -> Iterator[list[Archive]]:
    """The base archives `base` names, open: none for None, the archive itself for a file, and every `*.jbr` file of a
    directory, in name order. A sequence of paths stands for each of them in turn. To write against a directory, it
    must hold an archive, and every checkpoint file in it must have its archive beside it, so that no tensor silently
    loses its reference.

    A base that is itself a delta archive (a chain, `--delta previous`) is opened with its own bases, which are the
    archives with the recorded index CRC-32 among those beside it: in its directory, in the other subdirectories of
    its parent, and in the parent. `BaseMismatchError` names the one that is missing."""
    if base is None:
        yield []
        return
    if not isinstance(base, (str, os.PathLike)):
        with ExitStack() as stack:
            yield [a for item in base for a in stack.enter_context(open_bases(item, to_write=to_write))]
        return
    b = Path(base)
    if not b.is_dir():
        with ExitStack() as stack:
            yield [_Chain(stack).open(b)]
        return
    dangling = [p.name for p in sorted(b.glob(f"*{SUFFIX}")) if p.is_symlink() and not p.exists()]
    if dangling:
        raise FileNotFoundError(f"{b}: base archive {', '.join(dangling)} is a symbolic link to nothing")
    paths = _archive_files(b)
    if not paths:
        raise FileNotFoundError(f"{b}: no *{SUFFIX} archives in this base directory; compress it first")
    if to_write:
        bare = [p for p in checkpoint_files(b, links=True) if not p.with_name(p.name + SUFFIX).exists()]
        if linked := [p.name for p in bare if _linked(p)]:
            raise ValueError(
                f"{b}: base directory holds {', '.join(linked)} without an archive, and compress leaves a linked file "
                "alone; put a copy of its target in its place and compress it first"
            )
        if bare:
            raise ValueError(
                f"{b}: base directory holds {', '.join(p.name for p in bare)} without an archive; compress it first"
            )
    with ExitStack() as stack:
        chain = _Chain(stack)
        yield [chain.open(p) for p in paths]


#: The longest chain of bases that is read or written: at most this many archives behind one. Decoding recurses once
#: per link. The same number as `jabara.container.MAX_CHAIN`, which `write_archive` enforces.
MAX_CHAIN = _container.MAX_CHAIN


class _Chain:
    """Opens archives together with the archives they are written against, found beside them, and closes all of them
    with `stack`. An archive is opened once, however many others are written against it."""

    def __init__(self, stack: ExitStack) -> None:
        self.stack = stack
        self._opened: dict[str, Archive] = {}
        self._beside: dict[Path, dict[int, list[Path]]] = {}

    def open(self, path: Path, trail: tuple[str, ...] = ()) -> Archive:
        key = os.path.realpath(path)
        if key in self._opened:
            return self._opened[key]
        if key in trail:
            raise BaseMismatchError(f"{path}: is, through its bases, written against itself")
        # `path` is a base, so the archive it is opened for has one more behind it than `trail` holds.
        if len(trail) >= MAX_CHAIN:
            raise BaseMismatchError(
                f"{path}: is more than {MAX_CHAIN} archives down a chain of bases; keep a long run as several parents"
            )
        bases = [self.open(self._find(path, ref), (*trail, key)) for ref in _index_of(path).refs]
        archive = self.stack.enter_context(Archive.open(path, base=bases))
        self._opened[key] = archive
        return archive

    def _find(self, path: Path, ref: BaseRef) -> Path:
        # Every directory of one parent sees the same archives beside it, so one scan serves the whole chain.
        directory = Path(os.path.abspath(path.parent)).parent
        if directory not in self._beside:
            by_crc: dict[int, list[Path]] = {}
            for a in _scanned_archives(path.parent):
                try:
                    by_crc.setdefault(_index_of(a).crc, []).append(a)
                except (JabaraError, OSError):
                    continue
            self._beside[directory] = by_crc
        found = [a for a in self._beside[directory].get(ref.index_crc, []) if not a.samefile(path)]
        if not found:
            raise BaseMismatchError(
                f"{path}: written against base {ref.name!r} (index crc {ref.index_crc}), "
                "which is not among the archives beside it"
            )
        return next((a for a in found if a.name == ref.name), found[0])


def check_source(src: Path) -> CheckpointFormat:
    """The format of `src`, a file `compress_file` takes. Raises `FileNotFoundError` or `ValueError` otherwise."""
    _refuse_linked(src)
    if not src.is_file():
        raise FileNotFoundError(f"{src}: no such file")
    return format_of_file(src)


class _KeepRemainder(Assigner):
    """`assign`, except that the remainder of a file is always stored losslessly and never as a delta: it holds the
    structure of the file, which no tensor codec understands."""

    def __init__(self, assign: Assigner | None) -> None:
        self.assign = assign or DefaultAssigner()

    def choose(self, meta: TensorMeta) -> CodecChoice:
        return BASE_FALLBACK if meta.name == REMAINDER else self.assign.choose(meta)


def _part_size(part_size: int | str | None, parts: int | None) -> int | None:
    """`part_size` in bytes (None if not given), after checking it and `parts`: at most one is given, a size is
    positive, and `parts` is 2 or more."""
    if part_size is not None and parts is not None:
        raise ValueError("give either part_size or parts, not both")
    if parts is not None and parts < 2:  # noqa: PLR2004 - one part is no split
        raise ValueError(f"parts is {parts}; a split archive has 2 or more")
    if part_size is None:
        return None
    size = _parts.parse_size(part_size) if isinstance(part_size, str) else part_size
    if size < 1:
        raise ValueError(f"part_size is {size}; it must be a positive number of bytes")
    return size


def split_archive(
    path: str | os.PathLike[str], *, part_size: int | str | None = None, parts: int | None = None
) -> list[Path]:
    """Cut the archive at `path` into several files without re-encoding it, and return their paths, the first being
    `path` itself. Give `part_size`, the most bytes of a part, as a number or a string such as `"500MiB"` or
    `"2GB"` (`parse_size`), or `parts`, how many parts, 2 or more. Cuts fall between chunks, so no chunk is split and
    each chunk's CRC-32 still covers it; the cut points are the same for the same archive and request. The archive
    comes back whole as `join_archive` writes it, byte for byte. An archive that already fits `part_size` stays as
    it is, and the result is `[path]`.

    Raises `ValueError` when the archive is already split, a part would hold more than `part_size` because one
    chunk is larger, `parts` is more than the archive has cut points for, or `path` is a symbolic link or has more
    than one hard link (see `skip_links`), and `FileExistsError` when a file that the parts need already exists.
    Nothing is changed in those cases."""
    first = Path(path)
    size = _part_size(part_size, parts)
    if _parts.is_split(first):
        raise ValueError(f"{first}: is already split; join it first")
    with Archive.open(first) as archive:
        bounds, index_crc = archive.boundaries(), archive.index_crc
    _refuse_linked(first, "split and join")
    cuts = _parts.plan_cuts(bounds, part_size=size, parts=parts)
    if not cuts:
        return [first]
    return _parts.write_parts(first, first, cuts, total=bounds[-1], index_crc=index_crc, mode=_durable.bits(first))


def join_archive(path: str | os.PathLike[str]) -> Path:
    """Join the parts of the split archive whose first part is `path` into one archive at `path`, and delete the other
    parts. The result is the archive that was split, byte for byte. Raises `ArchiveFormatError` for a part that is
    missing, out of place, truncated, changed, or cut from another archive, and `ValueError` for an archive that is
    not split or has a part that is a symbolic link or has more than one hard link. Nothing is changed in those
    cases; the joined file is renamed over `path` before the other parts are deleted."""
    first = Path(path)
    if not first.exists():
        raise FileNotFoundError(f"{first}: no such file")
    if not _parts.is_split(first):
        raise ValueError(f"{first}: is not split")
    rest = _parts.continuation_paths(first)
    for p in (first, *rest):
        _refuse_linked(p, "split and join")
    with _durable.writing(first) as tmp:
        with tmp.open("wb") as out:
            _, index_crc = _parts.copy_joined(first, out)
        with Archive.open(tmp) as joined:
            if joined.index_crc != index_crc:
                raise ArchiveFormatError(f"{first}: the parts were cut from an archive with another index")
    for p in rest:
        p.unlink(missing_ok=True)
    return first


def compress_file(
    path: str | os.PathLike[str],
    *,
    keep: bool = False,
    threads: int | None = None,
    assign: Assigner | None = None,
    allow_lossy: bool = False,
    base: str | os.PathLike[str] | None = None,
    part_size: int | str | None = None,
    parts: int | None = None,
) -> ArchiveInfo:
    """Compress one file next to itself. With `base`, an archive of an earlier checkpoint or a directory of such
    archives, float tensors are stored as `xor-delta/1` against the tensor of the same name, dtype, and shape in
    them unless `assign` says otherwise; tensors without one are stored without a delta.

    With `part_size` (bytes, or a size such as `"2GiB"`) or `parts`, the archive is cut into several files, as
    `split_archive` does. The archive is written and verified under a temporary name and only then renamed to its
    own, so an archive under the final name has always been verified. A set of parts is renamed into place with its
    first part last, so until then the first part's path holds what it held before. When the archive replaced was
    split, its other parts are set aside first, then deleted once the new archive is in place or put back if it is
    not, so the old archive or the new one is complete at every step.

    Raises `ValueError` when the archive would replace a file that `base` reads, or that an archive behind it reads,
    or one that a delta archive beside it is written against."""
    src = Path(path)
    size = _part_size(part_size, parts)
    fmt = check_source(src)
    mode = _durable.bits(src)
    out = src.with_name(src.name + SUFFIX)
    if out.exists() and (needing := dependants(src.parent, [out])):
        raise ValueError(f"{out}: is the base of {_names(needing, src)}; replacing it would make them unreadable")
    with open_bases(base, to_write=True) as bases:
        if bases and assign is None:
            assign = UniformAssigner(DELTA_CODEC)
        # write_archive runs this walk on its temporary file, not on `out`.
        _check_base_chain(out, bases)
        _refuse_linked_archive(out)  # replacing it deletes every part
        split = fmt.split(src)
        source = _make_source(fmt.kind, split.source, REMAINDER if split.remainder else None)
        records = split.records
        if split.remainder:
            if any(r.meta.name == REMAINDER for r in records):
                raise ArchiveFormatError(f"{src}: a tensor is named {REMAINDER!r}, the name of the file's remainder")
            meta = TensorMeta(name=REMAINDER, dtype="uint8", shape=(len(split.remainder),), role="other")
            records = [*records, TensorRecord(meta, split.remainder)]
            assign = _KeepRemainder(assign)
        original = _size_and_crc(src)
        old = _parts.continuation_paths(out)  # of an archive that this one replaces
        with _durable.scratch(out) as tmp:
            try:
                info = write_archive(
                    tmp,
                    records,
                    source=source,
                    assign=assign,
                    threads=threads,
                    allow_lossy=allow_lossy and not split.lossless_only,
                    base=bases,
                )
            except LossyNotAllowedError as e:
                if not (allow_lossy and split.lossless_only):
                    raise
                raise LossyNotAllowedError(f"{src}: {split.lossless_only}; {e}") from e
            with Archive.open(tmp, base=bases) as archive:
                _check_restore(archive, src, split, original, threads=threads)
                bounds, index_crc = archive.boundaries(), archive.index_crc
            cuts = _parts.plan_cuts(bounds, part_size=size, parts=parts) if (size or parts) else []
            if cuts:
                _parts.write_parts(tmp, out, cuts, total=bounds[-1], index_crc=index_crc, mode=mode, replacing=old)
            else:
                _durable.set_bits(tmp, mode)  # before the rename, whose sync covers the bits
                _parts._install([tmp], [out], [p for p in old if p.exists()])  # noqa: SLF001 - package-internal: write_parts installs the same way
    # The records are views of a map of the file, and Windows refuses to delete a file that is mapped.
    del split, records
    if not keep:
        src.unlink()
    return info.model_copy(update={"path": os.fspath(out)})


class _Crc32(io.RawIOBase, BinaryIO):
    """A file that keeps only the size and CRC-32 of the bytes written to it, in order: `compress_file` restores into
    it to check an archive without writing the file again. It cannot seek or read."""

    def __init__(self) -> None:
        super().__init__()
        self.size = self.crc = 0

    def writable(self) -> bool:
        return True

    def write(self, data: ReadableBuffer, /) -> int:
        n = memoryview(data).nbytes
        self.crc = zlib.crc32(data, self.crc)
        self.size += n
        return n


def _size_and_crc(path: Path) -> tuple[int, int]:
    sink = _Crc32()
    with path.open("rb") as f:
        shutil.copyfileobj(f, sink, _READ)
    return sink.size, sink.crc


def _check_restore(
    archive: Archive, src: Path, split: Split, original: tuple[int, int], *, threads: int | None
) -> None:
    """Raise unless restoring `archive`, written from `split` of the file `src` of this size and CRC-32, gives that
    file back. A lossless archive is restored as `decompress_file` restores it, decoding and checking every chunk. A
    lossy one cannot give the original back: every chunk is decoded and checked, and the format must rebuild the
    original from the tensors that `split` read."""
    sink = _Crc32()
    if _exact(archive):
        _rebuild(archive, sink, name=src, threads=threads)
    else:
        archive.verify(threads=threads)
        fmt, source = _format_of(archive)
        _join(fmt, source.fields, split.remainder, (bytes(r.data) for r in split.records), sink, exact=True, name=src)
    if (sink.size, sink.crc) != original:
        raise ArchiveFormatError(
            f"{src}: its archive restores {sink.size} bytes with CRC-32 {sink.crc:08x}, "
            f"not the {original[0]} bytes with CRC-32 {original[1]:08x} of the file"
        )


class Mismatch(BaseModel, frozen=True, extra="forbid"):
    """Why an archive does not give a file back (`archive_differs`), and what was found."""

    #: `file`: the archive restores, but not to the bytes the file holds now, so the file changed after it was
    #: compressed and the archive holds the earlier content. The next four are for an archive that gives no file back
    #: (damaged, a link, or stored lossy), and say what the file is; their reason is the archive's, then the file's.
    #: `archive`: the file is what was compressed: it matches the CRC-32 of every chunk and the `source` that the
    #: archive's index records, so removing the archive loses nothing. `both`: the file is not what was compressed: it
    #: differs from what the index records, or its format refuses it although the index records a file of that kind.
    #: `unchecked`: the file cannot be compared with what was compressed: the index cannot be read, the archive is
    #: lossy, or the index records a file of another kind (or none), so the file may never have been compressed.
    #: `missing-dependency`: the file cannot be examined here, because its format needs a package that is not
    #: installed, which the reason names. `base`: the base archives of a delta archive are missing or not the ones it
    #: was written against, or a file given as one is not an archive at all or a later part of a split one.
    #: `damaged-base`: a base archive that it records is there but damaged, so the archive cannot be checked; the
    #: reason is that base's own error.
    side: Literal["file", "archive", "both", "unchecked", "missing-dependency", "base", "damaged-base"]
    #: What differs or failed, in a few words.
    reason: str


def archive_differs(
    src: str | os.PathLike[str],
    archive: str | os.PathLike[str],
    *,
    base: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] | None = None,
    threads: int | None = None,
) -> Mismatch | None:
    """None when the archive at `archive` gives the file `src` back, else why not. Gives back means what
    `compress_file` checks before it deletes an original: the archive, opened with `base` as `decompress_file` opens
    it, is restored into a sink that keeps only the size and CRC-32, decoding and checking every chunk, and both equal
    those of `src`. A linked archive does not count, since `decompress` leaves it alone, and neither does one stored
    lossy, a damaged one, or a delta archive whose base `base` does not hold. When the archive gives no file back,
    `src` is taken apart by its format, as `compress_file` would, and compared with what the archive's index records,
    to tell whether it is what was compressed; that reads all of `src` once and only the index of the archive."""
    src, archive = Path(src), Path(archive)
    if (part := _linked_part(archive)) is not None:
        which = "the archive" if part == archive else f"its part {part}"
        return _no_file_back(src, archive, f"{which} {_linked(part)}, which decompress leaves alone")
    sink = _Crc32()
    with ExitStack() as stack:
        try:
            bases = stack.enter_context(open_bases(base))
        except ArchiveFormatError as e:
            if later := _later_part(base, archive):
                return Mismatch(side="base", reason=later)
            # A file that does not even start as an archive is not the base, rather than a damaged one.
            return Mismatch(side="base" if _not_an_archive(base) else "damaged-base", reason=_one_line(e))
        except (JabaraError, OSError, ValueError) as e:
            return Mismatch(side="base", reason=_one_line(e))
        used: list[Archive] = []
        try:
            a = stack.enter_context(Archive.open(archive, base=bases))
            used = [b for b in bases if b.index_crc in {r.index_crc for r in a.index.base_refs()}]
            given = {b.index_crc for b in bases}
            if missing := next((r for r in a.index.base_refs() if r.index_crc not in given), None):
                return Mismatch(side="base", reason=missing_base(missing))
            if lossy := next((t.name for t in a.index.tensors if t.max_abs_err is not None), None):
                return _no_file_back(
                    src, archive, f"tensor {lossy!r} is stored lossy, so the archive cannot give the file back"
                )
            _rebuild(a, sink, name=src, threads=threads)
        except BaseMismatchError as e:
            return Mismatch(side="base", reason=_one_line(e))
        except (JabaraError, OSError, ValueError) as e:
            # A delta archive also reads its bases' chunks: a damaged base is the base's fault, not the archive's.
            if damage := _first_damage(used):
                return Mismatch(side="damaged-base", reason=damage)
            return _no_file_back(src, archive, _one_line(e))
    size, crc = _size_and_crc(src)
    if (sink.size, sink.crc) != (size, crc):
        return Mismatch(
            side="file",
            reason=f"the archive restores {sink.size} bytes with CRC-32 {sink.crc:08x}, not the {size} bytes with "
            f"CRC-32 {crc:08x} of the file",
        )
    return None


def _one_line(e: BaseException) -> str:
    return " ".join(str(e).split())


def _no_file_back(src: Path, archive: Path, reason: str) -> Mismatch:
    """What `src` is beside `archive`, which gives no file back for `reason`: `src` is taken apart by its format, as
    `compress_file` takes it apart, and compared with what the archive's index records (`Mismatch.side`)."""
    try:
        with Archive.open(archive) as a:  # without its bases: the index names them, and no chunk is read
            index: ArchiveIndex | None = a.index
    except (JabaraError, OSError, ValueError):
        index = None
    kind = _read_source(index.source).kind if index is not None else None
    fmt: CheckpointFormat | None = None
    try:
        fmt = format_of_file(src)
        with warnings.catch_warnings():  # a warning about the file's roles would only precede the refusal
            warnings.simplefilter("ignore")
            split = fmt.split(src)
    except MissingDependencyError as e:
        return Mismatch(side="missing-dependency", reason=f"{reason}, and {src}: {_one_line(e)}")
    except (JabaraError, OSError, ValueError) as e:
        # Compress took apart a file of the kind the index records, so a refusal of that kind means the file changed.
        changed = fmt is not None and kind == fmt.kind
        return Mismatch(side="both" if changed else "unchecked", reason=f"{reason}, and {_one_line(e)}")
    try:
        if index is None:
            why = f"without its index {src} cannot be compared with what was compressed"
            return Mismatch(side="unchecked", reason=f"{reason}, and {why}")
        if kind != fmt.kind:
            why = f"the archive holds a file of kind {kind!r}, not the {fmt.kind!r} file {src}"
            return Mismatch(side="unchecked", reason=f"{reason}, and {why}")
        if any(t.max_abs_err is not None for t in index.tensors):
            return Mismatch(side="unchecked", reason=f"{reason}, and {src} cannot be compared with a lossy archive")
        # Other tensors (a torch file read without torch names its storages otherwise) leave nothing to compare. The
        # remainder is left out: its length is that of the bytes outside the tensors, which `_differs` compares.
        layout = {r.meta.name: (r.meta.dtype, tuple(r.meta.shape)) for r in split.records}
        if layout != {t.name: (t.dtype, tuple(t.shape)) for t in index.tensors if t.name != REMAINDER}:
            why = f"{src} is taken apart into other tensors than the archive records, so it cannot be compared"
            return Mismatch(side="unchecked", reason=f"{reason}, and {why}")
        if differs := _differs(fmt.kind, split, index):
            return Mismatch(side="both", reason=f"{reason}, and {src} is not what was compressed: {differs}")
        return Mismatch(side="archive", reason=reason)
    finally:
        del split  # its records map the file, and Windows refuses to delete a mapped file


def _records(split: Split) -> dict[str, TensorRecord]:
    """The tensors of a file that `split` took apart by name, its remainder among them, as `compress_file` stores them."""
    records = {r.meta.name: r for r in split.records}
    if split.remainder:
        meta = TensorMeta(name=REMAINDER, dtype="uint8", shape=(len(split.remainder),), role="other")
        records[REMAINDER] = TensorRecord(meta, split.remainder)
    return records


def _differs(kind: str, split: Split, index: ArchiveIndex) -> str | None:
    """What of the file that `split` took apart differs from what `index`, the index of a lossless archive of a
    `kind` file with the same tensors (names, dtypes, shapes) outside the remainder, records, in a few words; None
    when nothing does. The CRC-32 of every chunk is that of the bytes it restores, and `source` with the remainder
    covers the bytes outside the tensors, so together they cover the file."""
    records = _records(split)
    for t in index.tensors:
        if t.name not in records:  # the tensors agree, so this is the remainder: the file has none
            return "it differs outside its tensors"
        data, at = as_memoryview(records[t.name].data), 0
        for c in t.chunks:
            if zlib.crc32(data[at : at + c.raw_length]) != c.crc32:
                return "it differs outside its tensors" if t.name == REMAINDER else f"tensor {t.name!r} differs"
            at += c.raw_length
        if at != len(data):  # bytes past what the chunks cover
            return "it differs outside its tensors"
    if index.source != _make_source(kind, split.source, REMAINDER if split.remainder else None):
        return "it differs outside its tensors"
    return None


def _later_part(base: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] | None, archive: Path) -> str | None:
    """Which file that `base` names is a later part of a split archive, rather than its first part, which is what a
    base names; None when none is. The first part is named only when it is beside that part, of the same set, and the
    base that `archive` records: anything else would name a file that may not be the base."""
    items = [base] if isinstance(base, (str, os.PathLike)) else list(base or [])
    for p in map(Path, items):
        if p.is_dir():
            continue
        try:
            part = _parts._read_part(p)  # noqa: SLF001 - package-internal: the header says which part a file is
        except (OSError, ArchiveFormatError):
            continue
        if part.number != 1:
            first = _first_part_beside(p, part, archive)
            which = f"{first} beside it, the base this archive was written against" if first else "the .jbr file"
            return f"{p} is part {part.number} of {part.count} of a split archive, and a split base is given by its first part, {which}"
    return None


def _first_part_beside(p: Path, part: _parts._Part, archive: Path) -> str | None:
    """The name of the first part of the set that `p`, its later part `part`, belongs to, when that first part is
    beside it under the name the parts take (`parts.part_path`) and `archive` records it as a base; None otherwise."""
    first = p.with_suffix("")
    try:
        head = _parts._read_part(first)  # noqa: SLF001 - package-internal: the header says which part a file is
        recorded = {r.index_crc for r in _index_of(archive).refs}
    except (OSError, JabaraError):
        return None
    same = (head.number, head.count, head.index_crc) == (1, part.count, part.index_crc)
    ours = same and head.index_crc in recorded and _parts.part_path(first, part.number) == p
    return first.name if ours else None


def _first_damage(archives: Iterable[Archive]) -> str | None:
    """The error of the first of `archives` that fails its own `verify`, in one line; None when none does."""
    for b in archives:
        try:
            b.verify()
        except (JabaraError, OSError, ValueError) as e:
            return _one_line(e)
    return None


def _not_an_archive(base: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] | None) -> bool:
    """Whether a file that `base` names, or a `*.jbr` file of a directory it names, does not start with the magic of
    an archive or of the first part of a split one."""
    items = [base] if isinstance(base, (str, os.PathLike)) else list(base or [])
    for item in map(Path, items):
        for p in _archive_files(item) if item.is_dir() else [item]:
            try:
                with p.open("rb") as f:
                    head = f.read(max(len(MAGIC), len(_parts.PART_MAGIC)))
            except OSError:
                continue
            if not head.startswith((MAGIC, _parts.PART_MAGIC)):
                return True
    return False


def _format_of(archive: Archive) -> tuple[CheckpointFormat, _Source]:
    source = _read_source(archive.index.source)
    fmt = format_of_kind(source.kind)
    if fmt is None:
        raise ArchiveFormatError(f"{archive.path}: not an archive of a file in a registered format")
    return fmt, source


def _exact(archive: Archive) -> bool:
    return all(t.max_abs_err is None for t in archive.index.tensors)


def _join(
    fmt: CheckpointFormat,
    source: dict[str, JsonValue],
    remainder: bytes,
    tensors: Iterable[bytes],
    out: BinaryIO,
    *,
    exact: bool,
    name: Path,
) -> None:
    try:
        fmt.join(source, remainder, tensors, out, exact=exact)
    except ArchiveFormatError as e:
        raise ArchiveFormatError(f"{name}: {e}") from e


def _rebuild(archive: Archive, out: BinaryIO, *, name: Path, threads: int | None) -> None:
    """Write the file that `archive` was made from to `out`, an empty file open for writing (`CheckpointFormat.join`).
    `name` is the file that errors of the format name."""
    fmt, source = _format_of(archive)
    names = [n for n in archive.names() if n != source.remainder]
    remainder = b""
    if source.remainder is not None:
        with closing(archive._read_many([source.remainder], threads=threads)) as decoded:  # noqa: SLF001 - package-internal: Archive keeps its batched read out of the public API
            remainder = b"".join(next(decoded)[1])
    with closing(archive._read_many(names, threads=threads)) as decoded:  # noqa: SLF001 - package-internal: Archive keeps its batched read out of the public API
        tensors = (b"".join(parts) for _, parts in decoded)
        _join(fmt, source.fields, remainder, tensors, out, exact=_exact(archive), name=name)


def restore(archive: Archive, out: Path, *, threads: int | None = None) -> None:
    """Write the file that `archive`, an open archive of a file in a registered format, was made from, at `out`.
    Raises `ArchiveFormatError` for an archive of no registered format."""
    with _durable.writing(out, like=archive.path) as tmp, tmp.open("w+b") as f:
        _rebuild(archive, f, name=out, threads=threads)


def decompress_file(
    path: str | os.PathLike[str],
    *,
    keep: bool = False,
    threads: int | None = None,
    base: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] | None = None,
) -> Path:
    """Restore the file an archive was made from. A delta archive needs `base`, the archive it was written against or
    a directory that holds the archives it was written against."""
    src = Path(path)
    if src.suffix != SUFFIX:
        raise ValueError(f"{src}: not a {SUFFIX} archive")
    if not keep:  # with keep the archive is only read, so another name of it loses nothing
        _refuse_linked_archive(src)
    out = src.with_suffix("")
    if out.exists():
        raise FileExistsError(
            f"{out}: already exists beside its archive, which may differ; nothing was changed; archive_differs tells "
            "which to keep"
        )
    with open_bases(base) as bases, Archive.open(src, base=bases) as archive:
        kind = _read_source(archive.index.source).kind
        if format_of_kind(kind) is not None:
            restore(archive, out, threads=threads)
        elif kind == "torch":  # an archive that 0.1.0 wrote from a torch file through save_state
            import torch

            with _durable.writing(out, like=src) as tmp:
                torch.save(load_state(src, threads=threads, base=bases), tmp)
        else:
            raise ArchiveFormatError(f"{src}: source kind {kind!r} has no file to restore; use export-weights")
    if not keep:
        _parts.remove(src)
    return out


def _linked(path: Path) -> str | None:
    """Why `compress` and `decompress` leave the file `path` alone, or None: another name reaches its data, so
    replacing it would free nothing and could break that name (DESIGN.md, "Linked files")."""
    if path.is_symlink():
        return "is a symbolic link"
    if (n := path.stat().st_nlink) > 1:
        return f"is one of {n} hard links to its data"
    return None


def is_linked(path: Path) -> bool:
    """Whether `compress` and `decompress` leave the file `path` alone (see `skip_links`)."""
    return _linked(path) is not None


def _refuse_linked(path: Path, commands: str = "compress and decompress") -> None:
    if reason := _linked(path):
        raise ValueError(f"{path}: {reason}; {commands} leave such a file alone")


def _linked_part(archive: Path) -> Path | None:
    """The first file of the archive at `archive`, its first part or a later one, that is linked (`_linked`); None when
    none is, or there is no archive. Replacing or deleting the archive deletes every part, so one linked part makes it
    a linked archive."""
    if not (archive.exists() or archive.is_symlink()):
        return None
    return next((p for p in (archive, *_parts.continuation_paths(archive)) if _linked(p)), None)


def _refuse_linked_archive(archive: Path) -> None:
    if (part := _linked_part(archive)) is not None:
        _refuse_linked(part)


def _skip_linked_archives(archives: Iterable[Path]) -> list[Path]:
    """`archives` without the linked ones (`_linked_part`), each named by its first linked part, as `skip_links`
    names a linked file."""
    kept = []
    for a in archives:
        if (part := _linked_part(a)) is None:
            kept.append(a)
        else:
            skip_links([part])  # its one line
    return kept


def skip_links(paths: Iterable[Path]) -> list[Path]:
    """`paths` without the linked files, which `compress_dir` and `decompress_dir` leave alone: a symbolic link, or a
    file with more than one hard link. Each one left out is named in a `LinkLeftAloneWarning`."""
    kept = []
    for p in paths:
        if reason := _linked(p):
            warnings.warn(LinkLeftAloneWarning(f"{p}: {reason}; left alone"), stacklevel=2)
        else:
            kept.append(p)
    return kept


def checkpoint_files(path: str | os.PathLike[str], *, links: bool = False) -> list[Path]:
    """The files `compress_dir` takes from the directory `path`, in name order: the regular files whose names a
    format takes in a directory (`jabara.formats`), except a file that already is a Jabara archive, such as a `.ckpt`
    that the Lightning plugin writes, and a linked file (a symbolic link, or a file with more than one hard link),
    which `compress_dir` leaves alone. With `links`, the linked ones too: for reading, and for asking whether every
    checkpoint file of a directory has its archive."""
    found = []
    for p in sorted(Path(path).iterdir()):
        if p.is_file() and format_in_directory(p) is not None and (links or not _linked(p)):
            with p.open("rb") as f:
                if f.read(len(MAGIC)) != MAGIC:
                    found.append(p)
    return found


def _natural_key(name: str) -> tuple[list[int | str], str]:
    """Digit runs compare as numbers, so `checkpoint-200` comes before `checkpoint-1000`. The name itself breaks ties
    (`a1` and `a01`)."""
    return [int(t) if i % 2 else t for i, t in enumerate(re.split(r"([0-9]+)", name))], name


def _is_checkpoint_dir(directory: Path, *, links: bool) -> bool:
    return any(checkpoint_files(directory, links=links)) or bool(_archive_files(directory))


def checkpoint_dirs(path: str | os.PathLike[str], *, links: bool = False) -> list[Path]:
    """The checkpoint directories of the parent `path`: its immediate subdirectories that hold a file `compress_dir`
    takes or a `*.jbr` archive, in natural order of name, then `path` itself last if it holds such a file. A Hugging
    Face `output_dir` keeps the final model beside its `checkpoint-*` directories, hence the last place.

    One level only: a PEFT checkpoint keeps adapter subdirectories that its loader reads by name, so nothing deeper
    is a checkpoint. A hidden directory (name starts with `.`) and a symbolic link to a directory are skipped, so the
    walk never leaves the tree. Raises `FileNotFoundError` or `NotADirectoryError` for a `path` that is no directory.
    With `links`, a directory whose checkpoint files are all linked counts too (see `checkpoint_files`).
    """
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"{root}: no such file or directory")
    if not root.is_dir():
        raise NotADirectoryError(f"{root}: not a directory")
    kids = [d for d in root.iterdir() if not d.name.startswith(".") and not d.is_symlink() and d.is_dir()]
    found = [d for d in sorted(kids, key=lambda d: _natural_key(d.name)) if _is_checkpoint_dir(d, links=links)]
    return [*found, root] if _is_checkpoint_dir(root, links=links) else found


class _Index(NamedTuple):
    crc: int
    refs: list[BaseRef]
    raw: int
    stored: int


def _index_of(archive: Path) -> _Index:
    with Archive.open(archive) as a:
        chunks = [c for t in a.index.tensors for c in t.chunks]
        return _Index(
            a.index_crc, a.index.base_refs(), sum(c.raw_length for c in chunks), sum(c.length for c in chunks)
        )


def _recorded_crc(archive: Path) -> int | None:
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


def _names(paths: Sequence[Path], like: Path) -> str:
    # The scan reads absolute paths; a path the caller gave relative stays relative in the message.
    shown = ", ".join(str(p if like.is_absolute() else os.path.relpath(p)) for p in paths[:3])
    return shown if len(paths) <= 3 else f"{shown} and {len(paths) - 3} more"  # noqa: PLR2004 - how many to name


def _scanned_archives(directory: Path) -> list[Path]:
    """The archives of `directory`, of the other subdirectories of its parent, and of the parent itself. Skips hidden
    and linked subdirectories, and what it may not read: the parent can be any directory. A `directory` reached
    through a link has two parents, the one its path names and the one it is in, and both are read."""
    seen = {_file_id(directory)}
    dirs = [directory]
    # abspath normalises `..` without resolving links; resolve() finds where the directory really is.
    for parent in [Path(os.path.abspath(directory)).parent, directory.resolve().parent]:
        try:
            beside = sorted(
                d for d in parent.iterdir() if not d.name.startswith(".") and not d.is_symlink() and d.is_dir()
            )
        except OSError:
            beside = []
        for d in [*beside, parent]:
            if (key := _file_id(d)) not in seen:
                seen.add(key)
                dirs.append(d)
    found = []
    for d in dirs:
        try:
            found += _archive_files(d)
        except OSError:
            continue
    return found


def dependants(directory: Path, archives: Sequence[Path]) -> list[Path]:
    """The delta archives that cannot be read once `archives`, which are in `directory`, are gone: those written
    against one of them, among the archives of `directory`, of the other subdirectories of its parent, and of the
    parent. Bases match by index CRC-32 alone, as `Archive.open` matches (a renamed base still decodes), so an
    archive with the same index CRC-32 that stays among them is a copy that serves, and no archive depends on that
    CRC. An archive that cannot be read names no base and is nobody's."""
    doomed = set()
    for a in archives:
        try:
            doomed.add(_index_of(a).crc)
        except (JabaraError, OSError):
            continue
    if not doomed:
        return []
    gone = {_file_id(a) for a in archives}
    staying: list[tuple[Path, _Index]] = []
    for a in _scanned_archives(directory):
        if _file_id(a) in gone:
            continue
        try:
            staying.append((a, _index_of(a)))
        except (JabaraError, OSError):
            continue
    lost = doomed - {index.crc for _, index in staying}
    return [a for a, index in staying if any(r.index_crc in lost for r in index.refs)]


def refuse_to_orphan(directory: Path, archives: Sequence[Path]) -> None:
    """Raise `ValueError` when deleting `archives`, which `decompress` does unless told to keep them, would leave a
    delta archive of a sibling checkpoint directory without its base. Decompress those first, or keep the archives."""
    if found := dependants(directory, archives):
        raise ValueError(
            f"{directory}: {_names(found, directory)} are delta archives written against archives that this would delete; "
            "decompress those first, or pass --keep"
        )


class ParentScan:
    """The indexes of the archives in the checkpoint directories `dirs` of one parent, read once and closed: which
    archive each delta archive is written against, and so in which order the directories can be restored.

    A base is found by the file name and index CRC-32 that the delta archive records, among the archives of the
    other directories. An archive whose index cannot be read names no base and is nobody's; reading it fails where
    it is used. Such an archive still records the index CRC-32 of its index, so `damaged_bases` can tell that a base
    is there but damaged.
    """

    def __init__(self, dirs: Sequence[Path]) -> None:
        self.dirs = list(dirs)
        self._archives = {d: _archive_files(d) for d in self.dirs}
        self._index: dict[Path, _Index] = {}
        self._by_key: dict[tuple[str, int], list[Path]] = {}
        self._unreadable: dict[tuple[str, int], list[Path]] = {}
        for a in (a for found in self._archives.values() for a in found):
            try:
                index = _index_of(a)
            except (JabaraError, OSError):
                if (crc := _recorded_crc(a)) is not None:
                    self._unreadable.setdefault((a.name, crc), []).append(a)
                continue
            self._index[a] = index
            self._by_key.setdefault((a.name, index.crc), []).append(a)

    def archives(self, directory: Path) -> list[Path]:
        return self._archives[directory]

    def needing_deleted(self, kept: Collection[Path]) -> list[Path]:
        """The archives of `kept`, which a restore leaves in place, written against a base of which every copy among
        the directories is an archive the restore deletes (matched by index CRC-32, as `Archive.open` matches). An
        archive of `kept` that reaches one of those deleted (a symbolic link to it) is no copy of it."""
        crc = {a: i.crc for a, i in self._index.items()}
        doomed = [a for d in self.dirs for a in self._archives[d] if a not in kept and a in crc]
        gone = {_file_id(a) for a in doomed}
        deleted = {crc[a] for a in doomed}
        stays = {crc[a] for a in kept if a in crc and _file_id(a) not in gone}
        return [
            a for a in kept if a in self._index and any(r.index_crc in deleted - stays for r in self._index[a].refs)
        ]

    def sizes(self, archives: Iterable[Path]) -> tuple[int, int]:
        """The raw and the stored tensor bytes of the readable ones of `archives`, archives of the directories."""
        found = [self._index[a] for a in archives if a in self._index]
        return sum(i.raw for i in found), sum(i.stored for i in found)

    def resolve(self, archive: Path) -> tuple[list[Path], list[BaseRef]]:
        """The archives of the other directories that `archive` is written against, and the recorded bases that none
        holds."""
        found, missing = [], []
        index = self._index.get(archive)
        for ref in index.refs if index else []:
            hit = next(
                (b for b in self._by_key.get((ref.name, ref.index_crc), []) if b.parent != archive.parent), None
            )
            if hit is None:
                missing.append(ref)
            else:
                found.append(hit)
        return found, missing

    def damaged_bases(self, archive: Path) -> list[Path]:
        """The archives of the other directories, among those whose index cannot be read, that are the recorded bases
        `resolve` finds missing for `archive`: same file name, and the index CRC-32 that their trailer, or the header
        of their first part, records."""
        found = []
        for ref in self.resolve(archive)[1]:
            others = [b for b in self._unreadable.get((ref.name, ref.index_crc), []) if b.parent != archive.parent]
            found += others[:1]
        return found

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
        for a in self._archives[directory]:
            _, missing = self.chain(a)
            if missing:
                owner, ref = missing
                raise ValueError(f"{a}: {missing_base(ref)}" if owner == a else f"{a}: {owner}: {missing_base(ref)}")
            out += [b for b in self.resolve(a)[0] if b not in out]
        return out

    def restore_order(self) -> list[Path]:
        """The directories, dependants first: a directory is restored before any directory that holds an archive it
        needs, because restoring deletes its archives. Natural order otherwise. `ValueError` for a cycle."""
        needs = {d: {b.parent for a in self._archives[d] for b in self.resolve(a)[0]} for d in self.dirs}
        left, order = list(self.dirs), []
        while left:
            free = next((d for d in left if not any(d in needs[o] for o in left)), None)
            if free is None:
                raise ValueError(
                    f"{_names(left, left[0])}: their archives are each other's bases; cannot order the restore"
                )
            left.remove(free)
            order.append(free)
        return order


def missing_base(ref: BaseRef) -> str:
    return f"base {ref.name} (index crc {ref.index_crc}) is missing or changed"


def _file_id(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_dev, st.st_ino


def compress_dir(
    path: str | os.PathLike[str],
    *,
    keep: bool = False,
    threads: int | None = None,
    assign: Assigner | None = None,
    allow_lossy: bool = False,
    base: str | os.PathLike[str] | None = None,
    part_size: int | str | None = None,
    parts: int | None = None,
) -> list[ArchiveInfo]:
    """Compress each file in the directory that a format takes there (`*.safetensors`, `optimizer.pt`, and the others
    that `jabara.formats` lists), in name order, and return one
    `ArchiveInfo` per file. Other files stay. With `base`, the directory of an earlier compressed checkpoint (or one
    archive of it), each file is delta-coded as `compress_file` codes it: every tensor against the tensor of the same
    name in any archive of the base, so the two checkpoints may split their tensors over files differently.
    With `part_size` or `parts`, each archive is cut into parts, as `compress_file` does.

    All or nothing, so the directory stays loadable without Jabara when anything fails: every archive is
    written and verified next to its original first, and the originals are deleted (unless `keep`) only once
    all are. A failure deletes the archives this call put in place, an existing archive it replaced included,
    and re-raises; every original is still in place, and an archive this call did not replace stays.
    """
    return _compress_dir(
        path,
        keep=keep,
        threads=threads,
        assign=assign,
        allow_lossy=allow_lossy,
        base=base,
        part_size=part_size,
        parts=parts,
        leave=(),
    )


def _compress_dir(
    path: str | os.PathLike[str],
    *,
    keep: bool,
    threads: int | None,
    base: str | os.PathLike[str] | None,
    part_size: int | str | None,
    parts: int | None,
    leave: Collection[Path],
    assign: Assigner | None = None,
    allow_lossy: bool = False,
) -> list[ArchiveInfo]:
    """`compress_dir`, leaving the checkpoint files in `leave` and their archives as they are: the command passes
    those whose archives already give them back on a rerun with --keep."""
    if base is not None and Path(base).is_dir() and Path(base).samefile(path):
        raise ValueError(f"{base}: is the directory being compressed; a base must be an earlier checkpoint")
    _part_size(part_size, parts)  # before any file is touched
    sources = [p for p in skip_links(checkpoint_files(path, links=True)) if p not in leave]
    infos: list[ArchiveInfo] = []
    written: list[Path] = []
    try:
        with open_bases(base, to_write=True) as bases:
            # Checked for every file before the first is written, so that a refusal replaces no archive.
            for p in sources:
                _refuse_linked_archive(p.with_name(p.name + SUFFIX))
                _check_base_chain(p.with_name(p.name + SUFFIX), bases)
            for p in sources:
                out = p.with_name(p.name + SUFFIX)
                before = _file_id(out)
                try:
                    infos.append(
                        compress_file(
                            p,
                            keep=True,
                            threads=threads,
                            assign=assign,
                            allow_lossy=allow_lossy,
                            base=base,
                            part_size=part_size,
                            parts=parts,
                        )
                    )
                finally:
                    # Not from `infos`: compress_file can raise after the rename. A new inode means this call put the
                    # archive there, since its temporary file was created while any older archive still existed.
                    if _file_id(out) != before:
                        written.append(out)
    except BaseException:
        for out in written:
            _parts.remove(out)
        raise
    if not keep:
        for p in sources:
            p.unlink()
    return infos


def decompress_dir(
    path: str | os.PathLike[str],
    *,
    keep: bool = False,
    threads: int | None = None,
    base: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] | None = None,
    jobs: int = 1,
) -> list[Path]:
    """Restore every `*.jbr` file in the directory, in name order, and return the restored paths. Delta archives need
    `base`, as `decompress_file` does.

    With `jobs` above 1, that many archives are restored at the same time, each from its own open archive, so the
    memory in use grows with `jobs`. The results are the same as with `jobs=1`. `threads` stays the budget of the
    whole call: each archive gets `threads // jobs` of them (at least 1), with `jobs` capped at the number of archives,
    so about `threads` threads work in total, and `jobs` above `threads` adds one thread per extra archive. If an archive fails, the archives not yet started
    are skipped, and the error raised is the one of the first failing archive in name order, as with `jobs=1`.

    All or nothing, like `compress_dir`: every file is restored and checked first, and the archives are deleted (unless
    `keep`) only once all are. A failure deletes the files this call restored and re-raises; every archive stays.
    """
    if jobs < 1:
        raise ValueError(f"jobs must be at least 1, got {jobs}")
    every = _archive_files(Path(path))
    archives = every if keep else _skip_linked_archives(every)
    if left := [a for a in every if a not in archives]:
        _refuse_to_delete_bases(Path(path), left, archives)
    # decompress_file refuses an existing file, which is then not this call's to delete
    restored = [out for out in (p.with_suffix("") for p in archives) if not out.exists()]
    try:
        if jobs == 1 or not archives:
            for p in archives:
                decompress_file(p, keep=True, threads=threads, base=base)
        else:
            at_once = min(jobs, len(archives))  # a job without an archive would only take threads from the others
            _restore_together(archives, at_once, _thread_count(threads) // at_once or 1, base)
    except BaseException:
        for out in restored:
            out.unlink(missing_ok=True)
        raise
    if not keep:
        for p in archives:
            _parts.remove(p)
    return [p.with_suffix("") for p in archives]


def _refuse_to_delete_bases(directory: Path, left: Sequence[Path], deleted: Sequence[Path]) -> None:
    """Raise `ValueError` when a linked delta archive that `decompress_dir` leaves alone is written against one of the
    archives it would delete, before anything changes."""
    # By index CRC-32 alone, as Archive.open finds a base: a renamed base still serves, and so does a copy that stays,
    # but not a symbolic link to an archive that goes (a deleted archive has no other hard link: it is not linked).
    left_index = {a: _index_of(a) for a in left}
    gone = {_file_id(a) for a in deleted}
    copies = {i.crc for a, i in left_index.items() if _file_id(a) not in gone}
    targets = {_index_of(a).crc for a in deleted} - copies
    if needing := [a for a, i in left_index.items() if any(r.index_crc in targets for r in i.refs)]:
        raise ValueError(
            f"{directory}: {_names(needing, directory)} are linked delta archives, left alone, written against "
            "archives that this would delete; decompress them first, or pass keep"
        )


def _restore_together(
    archives: list[Path],
    jobs: int,
    threads: int,
    base: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] | None,
) -> None:
    """Restore `archives` on `jobs` threads and return when every one is done, or raise the error of the first that
    failed in the order given. Tasks start in that order, so every archive before the first failure has started and
    runs to the end; after a failure, the ones that have not started are skipped."""
    first_failure = len(archives)  # the lowest index that failed; only archives after it are skipped

    def one(i: int) -> None:
        nonlocal first_failure
        if first_failure < i:
            return
        try:
            decompress_file(archives[i], keep=True, threads=threads, base=base)
        except BaseException:
            first_failure = min(first_failure, i)
            raise

    # The pool's exit waits for every running restore, so no file is written once the caller deletes the outputs.
    with ThreadPoolExecutor(jobs) as pool:
        futures = [pool.submit(one, i) for i in range(len(archives))]
        try:
            for f in futures:
                f.result()
        except BaseException:
            first_failure = 0
            raise


def export_weights(archive_path: str | os.PathLike[str], out: str | os.PathLike[str]) -> None:
    """Write the tensors with the role `weight` as a safetensors file. An archive of a safetensors file gives that
    file back, restored as `decompress_file` restores it, so on POSIX it gets the permission bits of the archive. Any
    other archive gives a new file, which keeps the bits of a file at `out` that it replaces and otherwise gets the
    mode that `open` gives (DESIGN.md, "File modes")."""
    out = Path(out)
    with Archive.open(archive_path) as archive:
        if _read_source(archive.index.source).kind == "safetensors":
            restore(archive, out)
            return
        names = [n for n in archive.names() if archive.meta(n).role == "weight"]
        if not names:
            raise ArchiveFormatError(f"{archive_path}: no tensors with role 'weight'")
        header: dict[str, object] = {}
        offset = 0
        for name in names:
            meta = archive.meta(name)
            if meta.dtype not in _SAFETENSORS_DTYPES:
                raise UnsupportedDtypeError(f"tensor {name!r}: {meta.dtype} cannot be stored in safetensors")
            header[name] = {
                "dtype": _SAFETENSORS_DTYPES[meta.dtype],
                "shape": list(meta.shape),
                "data_offsets": [offset, offset + meta.nbytes],
            }
            offset += meta.nbytes
        blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
        with closing(archive._read_many(names, threads=None)) as decoded:  # noqa: SLF001 - package-internal: Archive keeps its batched read out of the public API
            write_safetensors(out, blob + b" " * (-len(blob) % 8), (b"".join(parts) for _, parts in decoded))


def _file_records(p: Path, threads: int | None) -> list[TensorRecord]:
    if p.suffix == SUFFIX:
        with Archive.open(p) as archive:
            skip = _read_source(archive.index.source).remainder
            names = [n for n in archive.names() if n != skip]
            with closing(archive._read_many(names, threads=threads)) as decoded:  # noqa: SLF001 - package-internal: Archive keeps its batched read out of the public API
                return [TensorRecord(archive.meta(n), b"".join(parts)) for n, parts in decoded]
    try:
        fmt = format_of_file(p)
    except ValueError:
        raise ValueError(
            f"{p}: not a checkpoint file Jabara recognizes (*{SUFFIX}, {', '.join(file_patterns())})"
        ) from None
    return fmt.split(p).records


def _pair_refusal(file: Path, base: str | os.PathLike[str] | None = None) -> ValueError:
    """The refusal of a checkpoint file beside its own archive. The file may be a later save and the archive may be
    damaged, so it names neither to remove; it names the command that runs `archive_differs` on the pair, which is
    installed with the library and changes nothing, with `base` when the caller was given one."""
    check = (
        f"--base {_shell_word(base)} {_shell_word(file)}"
        if base is not None
        else f"{_shell_word(file)}, with --base for a delta archive"
    )
    return ValueError(
        f"{file.parent}: holds both {file.name} and {file.name}{SUFFIX}, which may differ; nothing was changed; to see "
        f"which to keep, run jabara compress --dry-run --keep {check}"
    )


def _shell_word(path: str | os.PathLike[str]) -> str:
    """`path` as one word of a command to paste into a shell: as it is when it needs no quoting, else quoted for a
    POSIX shell, or on Windows in double quotes, which cmd and PowerShell both read and no Windows path can contain.
    A relative path that starts with "-" gets "./" (".\\" on Windows) in front."""
    text = os.fspath(path)
    if text.startswith("-"):
        text = os.curdir + os.sep + text
    if os.name != "nt":
        return shlex.quote(text)
    return text if re.fullmatch(r"[\w@%+=:,./\\-]+", text) else f'"{text}"'


def load_records(path: str | os.PathLike[str], *, threads: int | None = None) -> list[TensorRecord]:
    """The tensors of an archive, a safetensors file, a torch file, or a checkpoint directory, as raw records.

    A directory yields the files `compress` would take, the symbolic links to such files, and its archives, with each
    tensor name prefixed by the name of the checkpoint file and `/`; an archive counts under the name of the file it
    restores (`model.safetensors.jbr` as `model.safetensors`), so names match between a compressed and an
    uncompressed checkpoint directory. A directory that holds both a file and its archive raises `ValueError`;
    `archive_differs` tells which of the two to keep.
    """
    p = Path(path)
    if not p.is_dir():
        if not p.exists():
            raise FileNotFoundError(f"{p}: no such file or directory")
        return _file_records(p, threads)
    records = []
    seen: set[str] = set()
    for f in sorted([*checkpoint_files(p, links=True), *_archive_files(p)]):
        name = f.name.removesuffix(SUFFIX)
        if name in seen:
            raise _pair_refusal(f.with_name(name))
        seen.add(name)
        records += [
            TensorRecord(TensorMeta(**{**r.meta.model_dump(), "name": f"{name}/{r.meta.name}"}), r.data)
            for r in _file_records(f, threads)
        ]
    if not records:
        raise ValueError(f"{p}: no checkpoint files Jabara recognizes")
    return records
