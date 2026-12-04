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
import warnings
import zlib
from collections.abc import Collection, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Literal

from pydantic import BaseModel, JsonValue

from jabara import _bases, _durable
from jabara import container as _container
from jabara import parts as _parts
from jabara._bases import (
    archive_files,
    file_id,
    index_of,
    missing_base,
    why_linked,
)
from jabara._chunks import _Decoded
from jabara._pool import _thread_count
from jabara.assign import Assigner, CodecChoice, DefaultAssigner, UniformAssigner
from jabara.container import (
    MAGIC,
    Archive,
    ArchiveIndex,
    ArchiveInfo,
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
    format_of_file,
    format_of_kind,
)
from jabara.formats.base import TensorBytes
from jabara.formats.safetensors import _DTYPES, _write_file
from jabara.torch import load_state
from jabara.types import TensorMeta, TensorRecord, as_memoryview

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

#: The suffix an archive adds to the name of the file it restores.
SUFFIX = _bases.SUFFIX
#: The name of the tensor that holds the bytes of a file that are not tensor data (see `Split.remainder`).
REMAINDER = "(remainder)"
_SAFETENSORS_DTYPES = {name: code for code, name in _DTYPES.items()}
BASE_FALLBACK = CodecChoice(codec_id="bytegroup-zstd/1")
DELTA_CODEC = CodecChoice(codec_id="xor-delta/1", fallback=BASE_FALLBACK)
_READ = 1 << 24  # bytes read at a time to checksum a file
# Bytes of a file read at a time to compare with its restore: small enough to stay in the CPU cache meanwhile.
_COMPARE = 1 << 20


@contextmanager
def open_bases(
    base: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] | None, *, to_write: bool = False
) -> Iterator[list[Archive]]:
    """The base archives `base` names, open: none for None, the archive itself for a file, and every `*.jbr` file of a
    directory, in name order. A sequence of paths stands for each of them in turn. To write against a directory, it
    must hold an archive, and every checkpoint file in it must have its archive beside it, so that no tensor silently
    loses its reference.

    A base that is itself a delta archive (a chain, `--delta previous`) is opened with its own bases, found around it
    by index CRC-32 (`jabara._bases.Scan`). `BaseMismatchError` names one that is missing or damaged."""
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
            yield [_bases.Chain(stack, writing=to_write).open(b)]
        return
    dangling = [p.name for p in sorted(b.glob(f"*{SUFFIX}")) if p.is_symlink() and not p.exists()]
    if dangling:
        raise FileNotFoundError(f"{b}: base archive {', '.join(dangling)} is a symbolic link to nothing")
    paths = archive_files(b)
    if not paths:
        raise FileNotFoundError(f"{b}: no *{SUFFIX} archives in this base directory; compress it first")
    if to_write:
        _bases.refuse_incomplete_base(b)
    with ExitStack() as stack:
        chain = _bases.Chain(stack, writing=to_write)
        yield [chain.open(p) for p in paths]


#: The longest chain of bases that is read or written: at most this many archives behind one. Decoding recurses once
#: per link. The same number as `jabara.container.MAX_CHAIN`, which `write_archive` enforces.
MAX_CHAIN = _container.MAX_CHAIN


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
    with open_bases(base, to_write=True) as bases:
        if bases and assign is None:
            assign = UniformAssigner(DELTA_CODEC)
        # write_archive runs this walk on its temporary file, not on `out`.
        _check_base_chain(out, bases)
        _bases.refuse_to_replace(out)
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
        lossy = allow_lossy and not split.lossless_only
        # A lossy archive is checked against the tensors `split` read, which may be views of a map of the file.
        original = _size_and_crc(src) if lossy else None
        old = _parts.continuation_paths(out)  # of an archive that this one replaces
        with _durable.scratch(out) as tmp:
            try:
                info = write_archive(
                    tmp,
                    records,
                    source=source,
                    assign=assign,
                    threads=threads,
                    allow_lossy=lossy,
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
    """A file that keeps only the size and CRC-32 of the bytes written to it, in order: `archive_differs`, and
    `compress_file` for a lossy archive, restore into it to check an archive without writing the file again. It
    cannot seek or read."""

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


class _SameBytes(io.RawIOBase, BinaryIO):
    """A file that compares the bytes written to it, in order, with the next bytes of `original`, a file open for
    reading at its start, unbuffered so that each compare reads what the file holds then: `compress_file` restores
    into it to check an archive without writing the file again. It cannot seek or read. From the first difference
    on it keeps the CRC-32 of what was written, for the message; that of the bytes before it is read back from the
    file, which held them when they were compared."""

    def __init__(self, original: io.FileIO) -> None:
        super().__init__()
        self.original = original
        self.size = 0
        self.crc: int | None = None  # None while every byte written so far is the file's
        self._piece = bytearray(_COMPARE)

    def writable(self) -> bool:
        return True

    def write(self, data: ReadableBuffer, /) -> int:
        view = memoryview(data).cast("B")
        at = 0 if self.crc is not None else self._same_up_to(view)
        if at < len(view):
            if self.crc is None:  # what was written up to here is the file's
                self.crc = _prefix_crc(self.original, self.size + at)
            self.crc = zlib.crc32(view[at:], self.crc)
        self.size += len(view)
        return len(view)

    def _same_up_to(self, view: memoryview) -> int:
        """Where in `view` a piece that differs from the next bytes of the file starts; `len(view)` if none does."""
        piece = memoryview(self._piece)
        for at in range(0, len(view), _COMPARE):
            want = view[at : at + _COMPARE]
            n = 0
            while n < len(want) and (got := self.original.readinto(piece[n : len(want)])):
                n += got
            # A bytearray compares with memcmp; a slice of it is copied, which only a short last piece needs.
            if n != len(want) or (self._piece if n == _COMPARE else self._piece[:n]) != want:
                return at
        return len(view)

    def mismatch(self) -> tuple[int, int] | None:
        """None when the bytes written were the whole file, else their size and CRC-32. Call it after the last write."""
        if self.crc is None:
            if not self.original.read(1):
                return None
            self.crc = _prefix_crc(self.original, self.size)
        return self.size, self.crc


def _prefix_crc(f: io.FileIO, n: int) -> int:
    """The CRC-32 of the first `n` bytes of `f` (all of it if shorter)."""
    f.seek(0)
    crc = 0
    while n > 0 and (data := f.read(min(n, _READ))):
        crc = zlib.crc32(data, crc)
        n -= len(data)
    return crc


def _check_restore(
    archive: Archive, src: Path, split: Split, original: tuple[int, int] | None, *, threads: int | None
) -> None:
    """Raise unless restoring `archive`, written from `split` of the file `src`, gives that file back. A lossless
    archive is restored as `decompress_file` restores it, decoding and checking every chunk, and compared with the
    bytes `src` holds now. A lossy one cannot give the original back: every chunk is decoded and checked, and the
    format must rebuild, from the tensors that `split` read, the file of size and CRC-32 `original`, taken before
    the archive was written (`None` only when the archive cannot be lossy)."""
    if _exact(archive):
        with src.open("rb", buffering=0) as f:
            same = _SameBytes(f)
            _rebuild(archive, same, name=src, threads=threads)
            restored = same.mismatch()
        if restored is None:
            return
        original = _size_and_crc(src)
    else:
        assert original is not None
        archive.verify(threads=threads)
        fmt, source = _format_of(archive)
        tensors = (TensorBytes(r.data) for r in split.records)
        sink = _Crc32()
        _join(fmt, source.fields, split.remainder, tensors, sink, exact=True, name=src)
        restored = sink.size, sink.crc
        if restored == original:
            return
    raise ArchiveFormatError(
        f"{src}: its archive restores {restored[0]} bytes with CRC-32 {restored[1]:08x}, "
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
    """None when the archive at `archive` gives the file `src` back, else why not. Gives back means: the archive,
    opened with `base` as `decompress_file` opens it, is restored into a sink that keeps only the size and CRC-32,
    decoding and checking every chunk, and both equal those of `src` (`compress_file`, which deletes the original,
    compares the bytes themselves). A linked archive does not count, since `decompress` leaves it alone, and neither
    does one stored lossy, a damaged one, or a delta archive whose base `base` does not hold. When the archive gives
    no file back, `src` is taken apart by its format, as `compress_file` would, and compared with what the archive's
    index records, to tell whether it is what was compressed; that reads all of `src` once and only the index of the
    archive."""
    src, archive = Path(src), Path(archive)
    if (part := _linked_part(archive)) is not None:
        which = "the archive" if part == archive else f"its part {part}"
        return _no_file_back(src, archive, f"{which} {why_linked(part)}, which decompress leaves alone")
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
        recorded = {r.index_crc for r in index_of(archive).refs}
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
        for p in archive_files(item) if item.is_dir() else [item]:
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
    tensors: Iterable[TensorBytes],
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
    with closing(archive._read_chunks(names, threads=threads)) as decoded:  # noqa: SLF001 - package-internal: Archive keeps its batched read out of the public API
        _join(
            fmt,
            source.fields,
            remainder,
            _tensor_bytes(archive, names, decoded),
            out,
            exact=_exact(archive),
            name=name,
        )


def _tensor_bytes(archive: Archive, names: Sequence[str], decoded: Iterator[_Decoded | None]) -> Iterator[TensorBytes]:
    """The tensors `names` of `archive` as `join` takes them, from `decoded` (`Archive._read_chunks` of `names`): each
    tensor's chunks are decoded as `join` takes its buffers. When `join` takes the next tensor before every buffer of
    this one, the rest of this one is kept in memory for it."""
    for nbytes in [archive.index_by_name[n].nbytes for n in names]:
        chunks: Iterator[_Decoded] = iter(decoded.__next__, None)  # this tensor's, up to the None that ends it
        kept: list[_Decoded] = []
        yield TensorBytes._streamed(nbytes, chain(chunks, kept))  # noqa: SLF001 - package-internal: a restore makes the tensors that join takes
        kept.extend(chunks)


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
    a directory that holds the archives it was written against.

    Without `keep` the archive is deleted, so a delta archive that needs it would be left without its base: then
    `ValueError` is raised before anything changes, unless a copy of the archive that restores is where that delta
    finds its base (DESIGN.md, "Base archives"). That check reads the index of every archive in each directory whose
    neighbourhood holds this one, its sibling checkpoints included, once per call. Restoring the archives of a
    directory one by one reads them once per archive, where `decompress_dir` reads them once; restoring every
    checkpoint of a run one call at a time reads the whole run once per call, where the command
    `jabara decompress PARENT --recursive` reads it once. `keep=True` deletes nothing and does not look."""
    return _decompress_file(path, keep=keep, threads=threads, base=base, guard="keep=True")


def _decompress_file(
    path: str | os.PathLike[str],
    *,
    keep: bool,
    threads: int | None,
    base: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] | None,
    guard: str,
) -> Path:
    """`decompress_file`, whose refusal to delete a base spells keeping the archive as `guard`: the command passes
    `--keep`."""
    src = Path(path)
    if src.suffix != SUFFIX:
        raise ValueError(f"{src}: not a {SUFFIX} archive")
    if not keep:  # with keep the archive is only read, so another name of it loses nothing
        _bases.refuse_to_delete(src.parent, [src], _bases.Scan(), keep=guard)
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


def is_linked(path: Path) -> bool:
    """Whether `compress` and `decompress` leave the file `path` alone (see `skip_links`)."""
    return why_linked(path) is not None


def _refuse_linked(path: Path, commands: str = "compress and decompress") -> None:
    if reason := why_linked(path):
        raise ValueError(f"{path}: {reason}; {commands} leave such a file alone")


def _linked_part(archive: Path) -> Path | None:
    """The first file of the archive at `archive`, its first part or a later one, that is linked (`why_linked`); None when
    none is, or there is no archive. Replacing or deleting the archive deletes every part, so one linked part makes it
    a linked archive."""
    if not (archive.exists() or archive.is_symlink()):
        return None
    return next((p for p in (archive, *_parts.continuation_paths(archive)) if why_linked(p)), None)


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
        if reason := why_linked(p):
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
    return _bases.checkpoint_files(path, links=links)


def checkpoint_dirs(path: str | os.PathLike[str], *, links: bool = False) -> list[Path]:
    """The checkpoint directories of the parent `path`: its immediate subdirectories that hold a file `compress_dir`
    takes or a `*.jbr` archive, in natural order of name, then `path` itself last if it holds such a file. A Hugging
    Face `output_dir` keeps the final model beside its `checkpoint-*` directories, hence the last place.

    One level only: a PEFT checkpoint keeps adapter subdirectories that its loader reads by name, so nothing deeper
    is a checkpoint. A hidden directory (name starts with `.`) and a symbolic link to a directory are skipped, so the
    walk never leaves the tree. Raises `FileNotFoundError` or `NotADirectoryError` for a `path` that is no directory.
    With `links`, a directory whose checkpoint files are all linked counts too (see `checkpoint_files`).
    """
    return _bases.checkpoint_dirs(path, links=links)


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
                before = file_id(out)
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
                    if file_id(out) != before:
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
    `keep`) only once all are, each delta archive before the archives of the directory it is written against, so a
    stop between two deletes leaves no delta archive without its base. A failure deletes the files this call restored
    and re-raises; every archive stays.

    Without `keep`, `ValueError` is raised before anything changes when a delta archive that stays, in this directory
    or in any directory whose neighbourhood holds it, needs an archive this call would delete, as `decompress_file`
    raises it. Delta archives of this directory go with their bases. That check reads the indexes of the
    neighbourhood once per call, its sibling checkpoints included, so a loop over the checkpoints of a run reads the
    whole run once per checkpoint; `jabara decompress PARENT --recursive` reads it once.
    """
    if jobs < 1:
        raise ValueError(f"jobs must be at least 1, got {jobs}")
    return _decompress_dir(
        path, keep=keep, threads=threads, base=base, jobs=jobs, guard="keep=True", scan=_bases.Scan()
    )


def _decompress_dir(
    path: str | os.PathLike[str],
    *,
    keep: bool,
    threads: int | None,
    base: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] | None,
    jobs: int,
    guard: str | None,
    scan: _bases.Scan,
) -> list[Path]:
    """`decompress_dir`, whose refusal to delete a base spells keeping the archives as `guard`; with None it makes no
    such check, for `decompress --recursive`, which checked the whole parent with `scan` before it changed anything."""
    every = archive_files(Path(path))
    if guard is not None and not keep:
        here = Path(os.path.abspath(path))
        _bases.refuse_to_delete(
            Path(path),
            [a for a in every if _linked_part(a) is None],
            scan,
            linked=lambda a: a.parent == here and _linked_part(a) is not None,
            keep=guard,
        )
    archives = every if keep else _skip_linked_archives(every)
    if left := [a for a in every if a not in archives]:
        _bases.refuse_to_delete_bases(Path(path), left, archives)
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
        for p in _dependants_first(archives, scan):
            _parts.remove(p)
    return [p.with_suffix("") for p in archives]


def _dependants_first(archives: list[Path], scan: _bases.Scan) -> list[Path]:
    """`archives`, each after every one of them that records its index CRC-32 as a base, name order otherwise."""
    index = {a: i for a in archives if isinstance(i := scan.read(a), _bases.Indexed)}
    users: dict[int, list[Path]] = {}
    for a, i in index.items():
        for r in i.refs:
            users.setdefault(r.index_crc, []).append(a)
    rank: dict[Path, int] = {}

    def after(a: Path) -> int:
        """How many archives, one written against the next, stand above `a`."""
        if a not in rank:
            rank[a] = 0  # until known: an archive written against itself through others, which no CRC allows
            above = users.get(index[a].crc, []) if a in index else []
            rank[a] = max((after(u) + 1 for u in above if u != a), default=0)
        return rank[a]

    return sorted(archives, key=after)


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
        with closing(archive._read_chunks(names, threads=None)) as decoded:  # noqa: SLF001 - package-internal: Archive keeps its batched read out of the public API
            _write_file(out, blob + b" " * (-len(blob) % 8), _tensor_bytes(archive, names, decoded))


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
    for f in sorted([*checkpoint_files(p, links=True), *archive_files(p)]):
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
