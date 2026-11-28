"""Command-line interface built with argparse. See DESIGN.md, "CLI"."""

from __future__ import annotations

import argparse
import functools
import inspect
import os
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, TypeAdapter

from jabara.assign import Assigner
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

    #: The path of the archive.
    path: str
    #: The stats of each tensor.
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
    _no_base_for_dir(path, base)
    p = Path(path)
    targets = _compress_targets(p)
    if p.is_dir() and not targets:
        raise ValueError(f"{p}: no *.safetensors files or optimizer.pt to compress")
    _refuse_pairs([(t, t.with_name(t.name + SUFFIX)) for t in targets])
    infos = (
        compress_dir(p, keep=keep, threads=threads)
        if p.is_dir()
        else [compress_file(p, keep=keep, threads=threads, base=base)]
    )
    for info in infos:
        _report(info)


@_guard
def decompress(path: str, keep: bool = False, threads: int | None = None, base: str | None = None) -> None:
    """Restore the original file from an archive, or every archive in a directory.

    An archive written with --base needs the same --base ARCHIVE here.
    """
    _no_base_for_dir(path, base)
    p = Path(path)
    if p.is_dir():
        archives = _archives(p)
        _refuse_pairs([(a.with_suffix(""), a) for a in archives])
        outs = decompress_dir(p, keep=keep, threads=threads)
    else:
        outs = [decompress_file(p, keep=keep, threads=threads, base=base)]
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
    _no_base_for_dir(path, base)
    for p in _archives(path):
        if base is None:
            with Archive.open(p) as archive:
                archive.verify(threads=threads)
        else:
            with Archive.open(base) as base_archive, Archive.open(p, base=base_archive) as archive:
                archive.verify(threads=threads)
        print(f"ok {p}")


@_guard
def export_weights_command(archive: str, out: str) -> None:
    """Write the weight tensors of ARCHIVE as a safetensors file."""
    if Path(out).exists():
        if Path(archive).exists() and os.path.samefile(archive, out):
            raise ValueError(f"{out}: is the archive itself")
        raise FileExistsError(f"{out}: already exists")
    export_weights(archive, out)


def _candidates(names: list[str] | None, *, with_base: bool) -> dict[str, Assigner]:
    """`candidates_for`, with each skipped-codec warning printed as a `jabara:` line on stderr."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = candidates_for(names, with_base=with_base)
    for w in caught:
        if issubclass(w.category, UserWarning) and str(w.message).startswith("candidates_for skipped "):
            print(f"jabara: {_one_line(w.message).removeprefix('candidates_for ')}", file=sys.stderr)
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return found


@_guard
def bench(
    path: str,
    json: bool = False,
    base: str | None = None,
    repeats: int = 3,
    threads: int | None = None,
    candidates: list[str] | None = None,
) -> None:
    """Compare codecs in memory on the tensors of PATH: an archive, a safetensors or torch file, or a directory.

    Default candidates are the lossless codecs that need no base; with --base (a path of the same kinds) the
    delta codecs join them. --candidates a,b,c names codecs instead, lossy ones included.
    """
    report = compare(
        load_records(path, threads=threads),
        _candidates(candidates, with_base=base is not None),
        base=load_records(base, threads=threads) if base is not None else None,
        threads=threads,
        repeats=repeats,
    )
    if json:
        print(report.model_dump_json())
        return
    _print_bench(report)


def _rate(nbytes: int, seconds: float) -> str:
    mb_s = nbytes / seconds / 1e6
    return f"{mb_s:.0f} MB/s" if mb_s >= 10 else f"{mb_s:.2g} MB/s"


def _row_line(r: BenchRow) -> str:
    enc = _rate(r.raw_bytes, r.encode_seconds) if r.encode_seconds else "encode time 0"
    if r.decode_error is not None:
        dec = f"decode failed ({_one_line(r.decode_error)})"
    elif r.decode_seconds:
        dec = f"decode {_rate(r.raw_bytes, r.decode_seconds)}"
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


def _positive_int(text: str) -> int:
    if not (text.isascii() and text.isdigit()) or int(text) < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text!r}")
    return int(text)


# argparse decides by Python version whether a token like -1e3 is a value or a flag; refusing a leading "-" in every
# value makes such a token a usage error on every version.
def _path(text: str) -> str:
    if not text:
        raise argparse.ArgumentTypeError("an empty path is not accepted")
    if text.startswith("-"):
        raise argparse.ArgumentTypeError(f"{text!r} starts with '-'; write the path as ./{text}")
    return text


def _codec_list(text: str) -> list[str]:
    if text.startswith("-"):
        raise argparse.ArgumentTypeError(f"{text!r} starts with '-'")
    return text.split(",")


class _HelpSpelling(argparse.Action):
    """`main` answers -h and --help before parsing, so argparse reaches this only for another spelling (-hx, -hh,
    --help=x), which argparse would otherwise treat differently across Python versions."""

    def __init__(self, option_strings: list[str], dest: str, **kwargs: Any) -> None:
        super().__init__(option_strings, dest=argparse.SUPPRESS, default=argparse.SUPPRESS, nargs=0, **kwargs)

    def __call__(self, parser: argparse.ArgumentParser, *_: object) -> None:
        parser.error("write -h or --help on its own")


def _help(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("-h", "--help", action=_HelpSpelling, help="show this help and exit")
    return parser


def _add_switch(parser: argparse.ArgumentParser, name: str, help: str) -> None:
    parser.add_argument(f"--{name}", action="store_true", help=f"{help} (also --{name}=true or --{name}=false)")
    # argparse matches a whole token against the option strings before it splits at "=", so these two spellings are
    # the only values the switch takes; any other --name=VALUE is "ignored explicit argument", exit 2.
    parser.add_argument(f"--{name}=true", dest=name, action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(f"--{name}=false", dest=name, action="store_false", default=False, help=argparse.SUPPRESS)


def _parsers() -> tuple[argparse.ArgumentParser, dict[str, argparse.ArgumentParser]]:
    top = _help(
        argparse.ArgumentParser(
            prog="jabara", description="Compress and restore training checkpoints.", allow_abbrev=False, add_help=False
        )
    )
    sub = top.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands: dict[str, argparse.ArgumentParser] = {}

    def command(name: str, fn: Callable[..., None]) -> argparse.ArgumentParser:
        doc = inspect.getdoc(fn) or ""
        p = _help(sub.add_parser(name, help=doc.splitlines()[0], description=doc, allow_abbrev=False, add_help=False))
        p.set_defaults(run=fn)
        commands[name] = p
        return p

    def threads(p: argparse.ArgumentParser) -> None:
        p.add_argument("--threads", type=_positive_int, metavar="N", help="worker threads (default: up to 8)")

    for name, fn in (("compress", compress), ("decompress", decompress)):
        p = command(name, fn)
        p.add_argument("path", type=_path, metavar="PATH", help="a file or a checkpoint directory")
        _add_switch(p, "keep", "keep the input files")
        threads(p)
        p.add_argument(
            "--base", type=_path, metavar="ARCHIVE", help="the archive of an earlier checkpoint (a single file only)"
        )

    p = command("ls", ls)
    p.add_argument("path", type=_path, metavar="PATH", help="an archive or a directory")
    _add_switch(p, "json", "print JSON")

    p = command("verify", verify)
    p.add_argument("path", type=_path, metavar="PATH", help="an archive or a directory")
    threads(p)
    p.add_argument(
        "--base", type=_path, metavar="ARCHIVE", help="the base archive of a delta archive (a single file only)"
    )

    p = command("export-weights", export_weights_command)
    p.add_argument("archive", type=_path, metavar="ARCHIVE")
    p.add_argument("out", type=_path, metavar="OUT", help="the safetensors file to write; must not exist")

    p = command("bench", bench)
    p.add_argument("path", type=_path, metavar="PATH", help="an archive, a safetensors or torch file, or a directory")
    _add_switch(p, "json", "print the report as JSON")
    p.add_argument("--base", type=_path, metavar="BASE", help="the base tensors, a path of the same kinds")
    p.add_argument("--repeats", type=_positive_int, default=3, metavar="N", help="timed runs per codec (default: 3)")
    threads(p)
    p.add_argument("--candidates", type=_codec_list, metavar="a,b,c", help="codec ids, comma-separated")

    command("codecs", codecs)
    return top, commands


def main(argv: list[str] | None = None) -> None:
    """Run the `jabara` command with `argv`, or with `sys.argv` when `argv` is None.

    The whole argument list is parsed and checked before a command runs, so a usage error (exit 2) or a help
    request (exit 0) changes nothing. A `JabaraError`, `OSError`, or `ValueError` from a command prints one line to
    standard error and exits with status 1.
    """
    argv = sys.argv[1:] if argv is None else argv
    top, commands = _parsers()
    parser = commands.get(argv[0]) if argv else None
    # Looked for before parsing: argparse would report an error in an earlier argument instead of the help.
    if "-h" in argv or "--help" in argv:
        (parser or top).print_help()
        raise SystemExit(0)
    # argparse reads "--" differently across Python versions and positions (on 3.10 `export-weights a -- --` binds
    # OUT to an empty list; `-- compress ckpt` runs on 3.13 and is refused on 3.10), so no "--" reaches it.
    if "--" in argv:
        (parser or top).error("'--' is not accepted; write a path that starts with '-' as ./-name")
    args = vars(top.parse_args(argv))
    del args["command"]
    args.pop("run")(**args)
