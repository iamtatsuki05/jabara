"""Command-line interface built with fire. See DESIGN.md, "CLI"."""

from __future__ import annotations

import functools
import inspect
import os
import sys
from collections.abc import Callable
from pathlib import Path

import fire
from pydantic import BaseModel, TypeAdapter

from jabara.bench import BenchReport, BenchRow, candidates_for, compare
from jabara.codecs import codec_ids
from jabara.container import Archive, ArchiveInfo, TensorStats
from jabara.errors import JabaraError
from jabara.files import (
    SUFFIX,
    compress_dir,
    compress_file,
    decompress_dir,
    decompress_file,
    export_weights,
    load_records,
)


class Listing(BaseModel, frozen=True, extra="forbid"):
    """One archive and the stats of its tensors. `jabara ls --json` prints a list of these."""

    path: str
    tensors: list[TensorStats]


def _one_line(message: object) -> str:
    return " ".join(str(message).split())


def _guard(fn: Callable[..., None]) -> Callable[..., None]:
    @functools.wraps(fn)
    def run(*args: object, **kwargs: object) -> None:
        try:
            fn(*args, **kwargs)
        except (JabaraError, OSError, ValueError) as e:
            print(f"jabara: {_one_line(e)}", file=sys.stderr)
            raise SystemExit(1) from None

    return run


def _count(flag: str, value: object, *, optional: bool = False) -> int | None:
    """A positive integer flag; fire hands over whatever it could parse, so anything else is a usage error."""
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        print(f"jabara: --{flag} must be a positive integer, got {value!r}", file=sys.stderr)
        raise SystemExit(2)
    return value


def _archives(path: str | os.PathLike[str]) -> list[Path]:
    p = Path(path)
    if p.is_dir():
        found = sorted(f for f in p.glob(f"*{SUFFIX}") if f.is_file())
        if not found:
            raise FileNotFoundError(f"{p}: no *{SUFFIX} archives in this directory")
        return found
    if not p.exists():
        raise FileNotFoundError(f"{p}: no such file or directory")
    return [p]


def _sizes(raw: int, stored: int) -> str:
    """`<raw> -> <stored> bytes (<stored/raw as a percentage> of original)`, the measure the paper reports."""
    share = f"{100 * stored / raw:.1f}% of original" if raw else "empty"
    return f"{raw} -> {stored} bytes ({share})"


def _report(info: ArchiveInfo) -> None:
    print(f"{info.path}: {_sizes(info.raw_bytes, info.stored_bytes)}")


def _no_base_for_dir(path: str, base: str | None) -> None:
    if base is not None and Path(path).is_dir():
        raise ValueError(f"{path}: --base works on a single file, not a directory")


def _refuse_pairs(pairs: list[tuple[Path, Path]]) -> None:
    """Each pair is (checkpoint file, its archive). A file next to its archive is ambiguous: `compress` would
    overwrite the archive and `decompress` would overwrite the file, so name it before changing anything."""
    for original, archive in pairs:
        if original.exists() and archive.exists():
            raise ValueError(f"{original.parent}: holds both {original.name} and {archive.name}; remove one")


def _compress_targets(path: Path) -> list[Path]:
    if path.is_dir():
        return [p for p in path.iterdir() if p.is_file() and (p.suffix == ".safetensors" or p.name == "optimizer.pt")]
    return [path]


@_guard
def compress(path: str, keep: bool = False, threads: int | None = None, base: str | None = None) -> None:
    """Compress a checkpoint file, or the files it recognises in a checkpoint directory.

    With --base ARCHIVE (an archive of an earlier checkpoint), float tensors are stored as differences from it.
    """
    n = _count("threads", threads, optional=True)
    _no_base_for_dir(path, base)
    p = Path(path)
    targets = _compress_targets(p)
    if p.is_dir() and not targets:
        raise ValueError(f"{p}: no *.safetensors files or optimizer.pt to compress")
    _refuse_pairs([(t, t.with_name(t.name + SUFFIX)) for t in targets])
    infos = (
        compress_dir(p, keep=keep, threads=n) if p.is_dir() else [compress_file(p, keep=keep, threads=n, base=base)]
    )
    for info in infos:
        _report(info)


@_guard
def decompress(path: str, keep: bool = False, threads: int | None = None, base: str | None = None) -> None:
    """Restore the original file from an archive, or every archive in a directory.

    An archive written with --base needs the same --base ARCHIVE here.
    """
    n = _count("threads", threads, optional=True)
    _no_base_for_dir(path, base)
    p = Path(path)
    if p.is_dir():
        archives = _archives(p)
        _refuse_pairs([(a.with_suffix(""), a) for a in archives])
        outs = decompress_dir(p, keep=keep, threads=n)
    else:
        outs = [decompress_file(p, keep=keep, threads=n, base=base)]
    for out in outs:
        print(out)


@_guard
def ls(path: str, json: bool = False) -> None:
    """List the tensors of an archive, or of every archive in a directory. A directory without one is an error."""
    listings = []
    for p in _archives(path):
        with Archive.open(p) as archive:
            listings.append(Listing(path=str(p), tensors=archive.stats()))
    if json:
        print(TypeAdapter(list[Listing]).dump_json(listings, indent=2).decode())
        return
    for item in listings:
        raw = sum(t.raw_bytes for t in item.tensors)
        stored = sum(t.stored_bytes for t in item.tensors)
        print(f"{item.path}: {len(item.tensors)} tensors, {_sizes(raw, stored)}")
        for t in item.tensors:
            print(
                f"  {t.meta.name} {t.meta.dtype} {list(t.meta.shape)} {t.meta.role} {t.codec} "
                f"{_sizes(t.raw_bytes, t.stored_bytes)}"
            )


@_guard
def verify(path: str, threads: int | None = None, base: str | None = None) -> None:
    """Decode every chunk of an archive, or of every archive in a directory, and check its checksum.

    A directory without an archive is an error. A delta archive needs --base ARCHIVE, for a single file only.
    """
    n = _count("threads", threads, optional=True)
    _no_base_for_dir(path, base)
    for p in _archives(path):
        if base is None:
            with Archive.open(p) as archive:
                archive.verify(threads=n)
        else:
            with Archive.open(base) as base_archive, Archive.open(p, base=base_archive) as archive:
                archive.verify(threads=n)
        print(f"ok {p}")


@_guard
def export_weights_command(archive: str, out: str) -> None:
    """Write the weight tensors of ARCHIVE as a safetensors file."""
    if Path(out).exists() and Path(archive).exists() and os.path.samefile(archive, out):
        raise ValueError(f"{out}: is the archive itself")
    export_weights(archive, out)


def _names(candidates: str | list[str] | tuple[str, ...] | None) -> list[str] | None:
    if candidates is None:
        return None
    return candidates.split(",") if isinstance(candidates, str) else [str(c) for c in candidates]


@_guard
def bench(
    path: str,
    json: bool = False,
    base: str | None = None,
    repeats: int = 3,
    threads: int | None = None,
    candidates: str | list[str] | tuple[str, ...] | None = None,
) -> None:
    """Compare codecs in memory on the tensors of PATH: an archive, a safetensors or torch file, or a directory.

    Default candidates are the lossless codecs that need no base; with --base (a path of the same kinds) the
    delta codecs join them. --candidates a,b,c names codecs instead, lossy ones included.
    """
    n_repeats = _count("repeats", repeats)
    n = _count("threads", threads, optional=True)
    report = compare(
        load_records(path, threads=n),
        candidates_for(_names(candidates), with_base=base is not None),
        base=load_records(base, threads=n) if base is not None else None,
        threads=n,
        repeats=n_repeats or 1,
    )
    if json:
        print(report.model_dump_json())
        return
    _print_bench(report)


def _row_line(r: BenchRow) -> str:
    enc = f"{r.raw_bytes / r.encode_seconds / 1e6:.0f} MB/s" if r.encode_seconds else "encode time 0"
    if r.decode_error is not None:
        dec = f"decode failed ({_one_line(r.decode_error)})"
    elif r.decode_seconds:
        dec = f"decode {r.raw_bytes / r.decode_seconds / 1e6:.0f} MB/s"
    else:
        dec = "decode time 0"
    err = "" if r.max_abs_err is None or r.lossless else f" max_abs_err={r.max_abs_err:g}"
    n = r.fallback_tensors
    fallback = f", {n} tensor{'' if n == 1 else 's'} used the fallback" if n else ""
    return (
        f"{r.candidate} {r.role}: {_sizes(r.raw_bytes, r.stored_bytes)}, encode {enc}, {dec}, "
        f"{'exact' if r.bit_exact else 'NOT EXACT'}{err}{fallback}"
    )


def _print_bench(report: BenchReport) -> None:
    env = report.environment
    print(f"{env.threads} threads, best of {env.repeats}, {env.warmup_passes} warm-up, chunk {env.chunk_size} bytes")
    for r in report.rows:
        print(_row_line(r))


@_guard
def codecs() -> None:
    """List the registered codec ids."""
    print("\n".join(codec_ids()))


COMMANDS = {
    "compress": compress,
    "decompress": decompress,
    "ls": ls,
    "verify": verify,
    "export-weights": export_weights_command,
    "bench": bench,
    "codecs": codecs,
}


_BOOLS = ("true", "false")


def _check_usage(argv: list[str]) -> None:
    """Reject an unknown flag or a surplus argument before running anything. fire runs the command first and
    reports leftovers afterwards, so a mistyped `--keep` would already have deleted the input."""
    if not argv or argv[0] not in COMMANDS or "--" in argv:
        return  # fire reports an unknown command itself, before it runs anything
    params = inspect.signature(COMMANDS[argv[0]]).parameters
    positional = [n for n, p in params.items() if p.default is inspect.Parameter.empty]
    given, i = 0, 1
    while i < len(argv):
        token, i = argv[i], i + 1
        if not token.startswith("--"):
            given += 1
            continue
        name, has_value, _ = token[2:].partition("=")
        name = name.replace("-", "_")
        flag = name[2:] if name.startswith("no") and name[2:] in params else name
        if flag not in params:
            print(f"jabara {argv[0]}: unknown flag {token!r}", file=sys.stderr)
            raise SystemExit(2)
        takes_value = not isinstance(params[flag].default, bool) or (i < len(argv) and argv[i].lower() in _BOOLS)
        if not has_value and takes_value:
            i += 1
    if given > len(positional):
        print(f"jabara {argv[0]}: too many arguments", file=sys.stderr)
        raise SystemExit(2)


def main(argv: list[str] | None = None) -> None:
    """Run the `jabara` command with `argv`, or with `sys.argv` when `argv` is None. A `JabaraError`, `OSError`, or
    `ValueError` prints one line to standard error and exits with status 1.
    """
    argv = sys.argv[1:] if argv is None else argv
    _check_usage(argv)
    fire.Fire(COMMANDS, command=argv, name="jabara")
