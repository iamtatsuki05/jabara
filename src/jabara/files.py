"""Compress and restore checkpoint files and directories. See DESIGN.md."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

from pydantic import JsonValue

from jabara import _durable
from jabara.assign import Assigner, CodecChoice, UniformAssigner
from jabara.container import Archive, ArchiveInfo, write_archive
from jabara.errors import ArchiveFormatError, UnsupportedDtypeError
from jabara.formats.safetensors import _DTYPES, read_safetensors, write_safetensors
from jabara.torch import load_state, save_state, tensor_records
from jabara.types import TensorMeta, TensorRecord

#: The suffix an archive adds to the name of the file it restores.
SUFFIX = ".jbr"
_TORCH_SUFFIXES = {".pt", ".pth"}
_SAFETENSORS_DTYPES = {name: code for code, name in _DTYPES.items()}
BASE_FALLBACK = CodecChoice(codec_id="bytegroup-zstd/1")
DELTA_CODEC = CodecChoice(codec_id="xor-delta/1", fallback=BASE_FALLBACK)


def _archive_files(directory: Path) -> list[Path]:
    return [p for p in sorted(directory.glob(f"*{SUFFIX}")) if p.is_file()]


@contextmanager
def open_bases(base: str | os.PathLike[str] | None, *, to_write: bool = False) -> Iterator[list[Archive]]:
    """The base archives `base` names, open: none for None, the archive itself for a file, and every `*.jbr` file of a
    directory, in name order. To write against a directory, it must hold an archive, and every checkpoint file in it
    must have its archive beside it, so that no tensor silently loses its reference."""
    if base is None:
        yield []
        return
    b = Path(base)
    if not b.is_dir():
        with Archive.open(b) as archive:
            yield [archive]
        return
    dangling = [p.name for p in sorted(b.glob(f"*{SUFFIX}")) if p.is_symlink() and not p.exists()]
    if dangling:
        raise FileNotFoundError(f"{b}: base archive {', '.join(dangling)} is a symbolic link to nothing")
    paths = _archive_files(b)
    if not paths:
        raise FileNotFoundError(f"{b}: no *{SUFFIX} archives in this base directory; compress it first")
    if to_write:
        bare = [p.name for p in _checkpoint_files(b) if not p.with_name(p.name + SUFFIX).exists()]
        if bare:
            raise ValueError(f"{b}: base directory holds {', '.join(bare)} without an archive; compress it first")
    with ExitStack() as stack:
        yield [stack.enter_context(Archive.open(p)) for p in paths]


def _load_torch_file(path: Path) -> object:
    """`torch.load` with `weights_only=True`; any failure to parse the file is an `ArchiveFormatError`."""
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except OSError:
        raise
    except Exception as e:
        raise ArchiveFormatError(
            f"{path}: not a torch file that loads with weights_only=True ({type(e).__name__})"
        ) from e


def _kind(archive: Archive) -> object:
    source = archive.index.source
    return source.get("kind") if isinstance(source, dict) else None


def compress_file(
    path: str | os.PathLike[str],
    *,
    keep: bool = False,
    threads: int | None = None,
    assign: Assigner | None = None,
    allow_lossy: bool = False,
    base: str | os.PathLike[str] | None = None,
) -> ArchiveInfo:
    """Compress one file next to itself. With `base`, an archive of an earlier checkpoint or a directory of such
    archives, float tensors are stored as `xor-delta/1` against the tensor of the same name, dtype, and shape in
    them unless `assign` says otherwise; tensors without one are stored whole.

    The archive is written and verified under a temporary name and only then renamed to its own, so an archive
    under the final name has always been verified."""
    with open_bases(base, to_write=True) as bases:
        return _compress_file(Path(path), bases, keep=keep, threads=threads, assign=assign, allow_lossy=allow_lossy)


def _compress_file(
    src: Path, bases: list[Archive], *, keep: bool, threads: int | None, assign: Assigner | None, allow_lossy: bool
) -> ArchiveInfo:
    if not src.is_file():
        raise FileNotFoundError(f"{src}: no such file")
    if src.suffix != ".safetensors" and src.suffix not in _TORCH_SUFFIXES:
        raise ValueError(f"{src}: not a checkpoint file Jabara recognises (*.safetensors, *.pt, *.pth)")
    out = src.with_name(src.name + SUFFIX)
    if bases and assign is None:
        assign = UniformAssigner(DELTA_CODEC)
    _refuse_base_as_output(out, bases)
    with _durable.writing(out) as tmp:
        if src.suffix == ".safetensors":
            header, records = read_safetensors(src)
            source: JsonValue = {"kind": "safetensors", "header": header.decode("utf-8")}
            info = write_archive(
                tmp,
                records,
                source=source,
                assign=assign,
                threads=threads,
                allow_lossy=allow_lossy,
                base=bases,
            )
        else:
            state = _load_torch_file(src)
            info = save_state(state, tmp, assign=assign, threads=threads, allow_lossy=allow_lossy, base=bases)
        with Archive.open(tmp, base=bases) as archive:
            archive.verify(threads=threads)
    if not keep:
        src.unlink()
    return info.model_copy(update={"path": os.fspath(out)})


def _refuse_base_as_output(out: Path, bases: list[Archive]) -> None:
    # write_archive refuses to replace its base, but it writes to the temporary name; the check is on `out`.
    for b in bases:
        if out.exists() and out.samefile(b.path):
            raise ValueError(f"{out}: is the base archive {b.path}; the new archive would replace the base it needs")


def _restore_safetensors(archive: Archive, out: Path, threads: int | None) -> None:
    source = archive.index.source
    header = source.get("header") if isinstance(source, dict) else None
    if not isinstance(header, str):
        raise ArchiveFormatError(f"{archive.path}: safetensors source has no header text")
    try:
        with closing(archive._read_many(archive.names(), threads=threads)) as decoded:  # noqa: SLF001 - package-internal: Archive keeps its batched read out of the public API
            write_safetensors(out, header.encode("utf-8"), (b"".join(parts) for _, parts in decoded))
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as e:
        raise ArchiveFormatError(f"{archive.path}: stored safetensors header does not fit its tensors ({e})") from e


def decompress_file(
    path: str | os.PathLike[str],
    *,
    keep: bool = False,
    threads: int | None = None,
    base: str | os.PathLike[str] | None = None,
) -> Path:
    """Restore the file an archive was made from. A delta archive needs `base`, the archive it was written against or
    a directory that holds the archives it was written against."""
    with open_bases(base) as bases:
        return _decompress_file(Path(path), bases, keep=keep, threads=threads)


def _decompress_file(src: Path, bases: list[Archive], *, keep: bool, threads: int | None) -> Path:
    if src.suffix != SUFFIX:
        raise ValueError(f"{src}: not a {SUFFIX} archive")
    out = src.with_suffix("")
    if out.exists():
        raise FileExistsError(f"{out}: already exists")
    with Archive.open(src, base=bases) as archive:
        kind = _kind(archive)
        if kind == "safetensors":
            _restore_safetensors(archive, out, threads)
        elif kind == "torch":
            import torch

            with _durable.writing(out) as tmp:
                torch.save(load_state(src, threads=threads, base=bases), tmp)
        else:
            raise ArchiveFormatError(f"{src}: source kind {kind!r} has no file to restore; use export-weights")
    if not keep:
        src.unlink()
    return out


def _checkpoint_files(path: str | os.PathLike[str]) -> Iterator[Path]:
    for p in sorted(Path(path).iterdir()):
        if p.is_file() and (p.suffix == ".safetensors" or p.name == "optimizer.pt"):
            yield p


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
) -> list[ArchiveInfo]:
    """Compress each `*.safetensors` file and `optimizer.pt` in the directory, in name order, and return one
    `ArchiveInfo` per file. Other files stay. With `base`, the directory of an earlier compressed checkpoint (or one
    archive of it), each file is delta-coded as `compress_file` codes it: every tensor against the tensor of the same
    name in any archive of the base, so the two checkpoints may split their tensors over files differently.

    All or nothing, so the directory stays loadable without Jabara when anything fails: every archive is
    written and verified next to its original first, and the originals are deleted (unless `keep`) only once
    all are. A failure deletes the archives this call put in place, an existing archive it replaced included,
    and re-raises; every original is still in place, and an archive this call did not replace stays.
    """
    if base is not None and Path(base).is_dir() and Path(base).samefile(path):
        raise ValueError(f"{base}: is the directory being compressed; a base must be an earlier checkpoint")
    sources = list(_checkpoint_files(path))
    infos: list[ArchiveInfo] = []
    written: list[Path] = []
    try:
        with open_bases(base, to_write=True) as bases:
            # Checked for every file before the first is written, so that a refusal replaces no archive.
            for p in sources:
                _refuse_base_as_output(p.with_name(p.name + SUFFIX), bases)
            for p in sources:
                out = p.with_name(p.name + SUFFIX)
                before = _file_id(out)
                try:
                    infos.append(
                        _compress_file(p, bases, keep=True, threads=threads, assign=assign, allow_lossy=allow_lossy)
                    )
                finally:
                    # Not from `infos`: compress_file can raise after the rename. A new inode means this call put the
                    # archive there, since its temporary file was created while any older archive still existed.
                    if _file_id(out) != before:
                        written.append(out)
    except BaseException:
        for out in written:
            out.unlink(missing_ok=True)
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
    base: str | os.PathLike[str] | None = None,
) -> list[Path]:
    """Restore every `*.jbr` file in the directory, in name order, and return the restored paths. Delta archives need
    `base`, as `decompress_file` does.

    All or nothing, as `compress_dir`: every file is restored and checked first, and the archives are deleted (unless
    `keep`) only once all are. A failure deletes the files this call restored and re-raises; every archive stays.
    """
    archives = _archive_files(Path(path))
    restored: list[Path] = []
    try:
        with open_bases(base) as bases:
            for p in archives:
                out = p.with_suffix("")
                if not out.exists():  # _decompress_file refuses an existing file, which is then not ours to delete
                    restored.append(out)
                _decompress_file(p, bases, keep=True, threads=threads)
    except BaseException:
        for out in restored:
            out.unlink(missing_ok=True)
        raise
    if not keep:
        for p in archives:
            p.unlink()
    return [p.with_suffix("") for p in archives]


def export_weights(archive_path: str | os.PathLike[str], out: str | os.PathLike[str]) -> None:
    """Write the tensors with role "weight" as a safetensors file."""
    out = Path(out)
    with Archive.open(archive_path) as archive:
        if _kind(archive) == "safetensors":
            _restore_safetensors(archive, out, None)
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
        with Archive.open(p) as archive, closing(archive._read_many(archive.names(), threads=threads)) as decoded:  # noqa: SLF001 - package-internal: Archive keeps its batched read out of the public API
            return [TensorRecord(archive.meta(n), b"".join(parts)) for n, parts in decoded]
    if p.suffix == ".safetensors":
        return read_safetensors(p)[1]
    if p.suffix in _TORCH_SUFFIXES:
        return tensor_records(_load_torch_file(p))
    raise ValueError(f"{p}: not a checkpoint file Jabara recognises (*{SUFFIX}, *.safetensors, *.pt, *.pth)")


def load_records(path: str | os.PathLike[str], *, threads: int | None = None) -> list[TensorRecord]:
    """The tensors of an archive, a safetensors file, a torch file, or a checkpoint directory, as raw records.

    A directory yields the files `compress` would take plus its archives, with each tensor name prefixed
    by the name of the checkpoint file and `/`; an archive counts under the name of the file it restores
    (`model.safetensors.jbr` as `model.safetensors`), so names match between a compressed and an uncompressed
    checkpoint directory. A directory that holds both a file and its archive raises `ValueError`.
    """
    p = Path(path)
    if not p.is_dir():
        if not p.exists():
            raise FileNotFoundError(f"{p}: no such file or directory")
        return _file_records(p, threads)
    records = []
    seen: set[str] = set()
    for f in sorted(p.iterdir()):
        name = f.name.removesuffix(SUFFIX)
        if f.is_file() and (f.suffix in (SUFFIX, ".safetensors") or f.name == "optimizer.pt"):
            if name in seen:
                raise ValueError(f"{p}: holds both {name} and {name}{SUFFIX}; remove one")
            seen.add(name)
            records += [
                TensorRecord(TensorMeta(**{**r.meta.model_dump(), "name": f"{name}/{r.meta.name}"}), r.data)
                for r in _file_records(f, threads)
            ]
    if not records:
        raise ValueError(f"{p}: no checkpoint files Jabara recognises")
    return records
