"""Command-line interface built with typed-argument-parser. See DESIGN.md, "CLI"."""

from __future__ import annotations

import functools
import inspect
import json
import os
import sys
import warnings
from argparse import SUPPRESS, Action, ArgumentParser, ArgumentTypeError
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, TypedDict

from pydantic import BaseModel, TypeAdapter
from tap import Positional, Tap

from jabara import _config, _help, _man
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
    open_bases,
)

if TYPE_CHECKING:
    from typing_extensions import Self, Unpack

    class _HelpOptions(TypedDict):
        """What `add_argument` hands `_HelpSpelling` besides the option strings and dest."""

        help: str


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


class PathArg(str):
    """A path on the command line. An empty one is refused, and so is one that starts with "-"; argparse decides by
    Python version whether a token like -1e3 is a value or a flag, so refusing a leading "-" in every value makes
    such a token a usage error on every version."""

    #: How the help names the values it takes.
    label = "path"

    def __new__(cls, text: str) -> Self:
        if not text:
            raise ArgumentTypeError("an empty path is not accepted")
        if text.startswith("-"):
            raise ArgumentTypeError(f"{text!r} starts with '-'; write the path as ./{text}")
        return super().__new__(cls, text)


class PositiveInt(int):
    """A positive integer, written in ASCII digits on the command line. It also takes an `int`, which is how a default
    of this type is built and how `copy.deepcopy` (which Tap applies to each default) rebuilds it."""

    label = "positive integer"

    def __new__(cls, value: str | int) -> Self:
        text = str(value)
        if not (text.isascii() and text.isdigit()) or int(text) < 1:
            raise ArgumentTypeError(f"must be a positive integer, got {text!r}")
        return super().__new__(cls, text)


class CodecList(list[str]):
    """Codec ids, comma-separated."""

    label = "codec ids, comma-separated"

    def __init__(self, text: str) -> None:
        if text.startswith("-"):
            raise ArgumentTypeError(f"{text!r} starts with '-'")
        super().__init__(text.split(","))


class _HelpSpelling(Action):
    """`main` answers -h, -H and --help before parsing, so argparse reaches this only for another spelling (-hx, -hh,
    -Hh, --help=x), which argparse would otherwise treat differently across Python versions."""

    def __init__(
        self,
        option_strings: list[str],
        dest: str,  # noqa: ARG002 - argparse.Action's signature
        **kwargs: Unpack[_HelpOptions],
    ) -> None:
        super().__init__(option_strings, dest=SUPPRESS, default=SUPPRESS, nargs=0, **kwargs)

    def __call__(self, parser: ArgumentParser, *_: object) -> NoReturn:
        parser.error("write -h, -H or --help on its own")


class _Parser(Tap):
    """The parser settings every command shares. The help text of each argument is written in `arguments`, not as a
    comment on the attribute: Tap reads those comments from the class's source, and without the source (a .pyc-only
    install) it would drop them without a word.

    No Tap feature that reads on its own is reachable: there are no `config_files`, `fromfile_prefix_chars` stays
    unset, and `main` always hands `parse_args` a list, so `sys.argv` is never read.
    """

    # Tap builds its subparsers from this class with Tap.__init__'s own keyword arguments, so every one passes through.
    def __init__(self, **kwargs: Any) -> None:  # noqa: ANN401 - forwarded to Tap.__init__, which types them
        super().__init__(allow_abbrev=False, add_help=False, **kwargs)

    def configure(self) -> None:
        ArgumentParser.add_argument(
            self, "-h", "-H", "--help", action=_HelpSpelling, help="print the short (-h) or the full help and exit"
        )
        self.arguments()

    def arguments(self) -> None:
        """Describe the arguments declared as attributes: their help text and metavar."""

    def switch(self, name: str, text: str) -> None:
        """`--name`, `--name=true` and `--name=false` for the bool attribute `name`."""
        self.add_argument(f"--{name}", help=f"{text} (also --{name}=true or --{name}=false)")
        # argparse matches a whole token against the option strings before it splits at "=", so these two spellings
        # are the only values the switch takes; any other --name=VALUE is "ignored explicit argument", exit 2.
        ArgumentParser.add_argument(self, f"--{name}=true", dest=name, action="store_true", help=SUPPRESS)
        ArgumentParser.add_argument(
            self, f"--{name}=false", dest=name, action="store_false", default=False, help=SUPPRESS
        )


class _Command(_Parser):
    def run(self) -> None:
        raise NotImplementedError


#: The destinations of `_Configured` that are not keys of a configuration file.
_NOT_KEYS = frozenset({"config", "show_config"})


class _Configured(_Command):
    """A command whose options can also come from a file (see `_config`)."""

    # Declared for the type checker only. Tap orders the attributes of a class by reading its source, which a .pyc-only
    # install lacks, and then lists those of a base class first; `configure` adds both after the others instead.
    if TYPE_CHECKING:
        config: PathArg | None
        show_config: bool

    def configure(self) -> None:
        super().configure()
        self.add_argument(
            "--config",
            type=PathArg,
            metavar="FILE",
            default=None,
            help="read options from a .json, .yaml, .yml, or .toml file",
        )
        text = "print the settings that would be used, as JSON, and exit"
        self.add_argument(
            "--show-config", action="store_true", default=False, help=f"{text} (also --show-config=true)"
        )
        ArgumentParser.add_argument(self, "--show-config=true", dest="show_config", action="store_true", help=SUPPRESS)
        ArgumentParser.add_argument(
            self, "--show-config=false", dest="show_config", action="store_false", default=False, help=SUPPRESS
        )


class Compress(_Configured):
    """Compress a checkpoint file, or the files it recognises in a checkpoint directory.

    With --base BASE (an archive of an earlier checkpoint, or the directory of one), float tensors are stored as
    differences from the tensors of the same name in it.
    """

    path: Positional[PathArg]
    keep: bool = False
    threads: PositiveInt | None = None
    base: PathArg | None = None

    def arguments(self) -> None:
        self.add_argument("path", metavar="PATH", help="a file or a checkpoint directory")
        self.switch("keep", "keep the input files")
        self.add_argument("--threads", metavar="N", help="worker threads (default: up to 8)")
        self.add_argument("--base", metavar="BASE", help="an archive of an earlier checkpoint, or its directory")

    @_guard
    def run(self) -> None:
        p = Path(self.path)
        targets = _compress_targets(p)
        if p.is_dir() and not targets:
            raise ValueError(f"{p}: no *.safetensors files or optimizer.pt to compress")
        _refuse_pairs([(t, t.with_name(t.name + SUFFIX)) for t in targets])
        infos = (
            compress_dir(p, keep=self.keep, threads=self.threads, base=self.base)
            if p.is_dir()
            else [compress_file(p, keep=self.keep, threads=self.threads, base=self.base)]
        )
        for info in infos:
            _report(info)


class Decompress(Compress):
    """Restore the original file from an archive, or every archive in a directory.

    An archive written with --base needs the same --base BASE here.
    """

    @_guard
    def run(self) -> None:
        p = Path(self.path)
        if p.is_dir():
            archives = _archives(p)
            _refuse_pairs([(a.with_suffix(""), a) for a in archives])
            outs = decompress_dir(p, keep=self.keep, threads=self.threads, base=self.base)
        else:
            outs = [decompress_file(p, keep=self.keep, threads=self.threads, base=self.base)]
        for out in outs:
            print(out)


class Ls(_Configured):
    """List the tensors of an archive, or of every archive in a directory. A directory without one is an error."""

    path: Positional[PathArg]
    json: bool = False

    def arguments(self) -> None:
        self.add_argument("path", metavar="PATH", help="an archive or a directory")
        self.switch("json", "print JSON")

    @_guard
    def run(self) -> None:
        listings = []
        for p in _archives(self.path):
            with Archive.open(p) as archive:
                listings.append(Listing(path=str(p), tensors=archive.stats()))
        if self.json:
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


class Verify(_Configured):
    """Decode every chunk of an archive, or of every archive in a directory, and check its checksum.

    A directory without an archive is an error. A delta archive needs --base BASE, as for decompress.
    """

    path: Positional[PathArg]
    threads: PositiveInt | None = None
    base: PathArg | None = None

    def arguments(self) -> None:
        self.add_argument("path", metavar="PATH", help="an archive or a directory")
        self.add_argument("--threads", metavar="N", help="worker threads (default: up to 8)")
        self.add_argument("--base", metavar="BASE", help="the base archive of a delta archive, or its directory")

    @_guard
    def run(self) -> None:
        archives = _archives(self.path)
        with open_bases(self.base) as bases:
            for p in archives:
                with Archive.open(p, base=bases) as archive:
                    archive.verify(threads=self.threads)
                print(f"ok {p}")


class ExportWeights(_Configured):
    """Write the weight tensors of ARCHIVE as a safetensors file."""

    archive: Positional[PathArg]
    out: Positional[PathArg]

    def arguments(self) -> None:
        self.add_argument("archive", metavar="ARCHIVE", help="")
        self.add_argument("out", metavar="OUT", help="the safetensors file to write; must not exist")

    @_guard
    def run(self) -> None:
        if Path(self.out).exists():
            if Path(self.archive).exists() and Path(self.archive).samefile(self.out):
                raise ValueError(f"{self.out}: is the archive itself")
            raise FileExistsError(f"{self.out}: already exists")
        export_weights(self.archive, self.out)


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


class Bench(_Configured):
    """Compare codecs in memory on the tensors of PATH: an archive, a safetensors or torch file, or a directory.

    Default candidates are the lossless codecs that need no base; with --base (a path of the same kinds) the
    delta codecs join them. --candidates a,b,c names codecs instead, lossy ones included.
    """

    path: Positional[PathArg]
    json: bool = False
    base: PathArg | None = None
    repeats: PositiveInt = PositiveInt(3)
    threads: PositiveInt | None = None
    candidates: CodecList | None = None

    def arguments(self) -> None:
        self.add_argument("path", metavar="PATH", help="an archive, a safetensors or torch file, or a directory")
        self.switch("json", "print the report as JSON")
        self.add_argument("--base", metavar="BASE", help="the base tensors, a path of the same kinds")
        self.add_argument("--repeats", metavar="N", help="timed runs per codec")
        self.add_argument("--threads", metavar="N", help="worker threads (default: up to 8)")
        self.add_argument("--candidates", metavar="a,b,c", help="the codecs to compare instead of the default ones")

    @_guard
    def run(self) -> None:
        report = compare(
            load_records(self.path, threads=self.threads),
            _candidates(self.candidates, with_base=self.base is not None),
            base=load_records(self.base, threads=self.threads) if self.base is not None else None,
            threads=self.threads,
            repeats=self.repeats,
        )
        if self.json:
            print(report.model_dump_json())
            return
        _print_bench(report)


# From this rate up, whole MB/s; below it, two significant digits.
_WHOLE_MB_S = 10


def _rate(nbytes: int, seconds: float) -> str:
    mb_s = nbytes / seconds / 1e6
    return f"{mb_s:.0f} MB/s" if mb_s >= _WHOLE_MB_S else f"{mb_s:.2g} MB/s"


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


class Codecs(_Command):
    """List the registered codec ids."""

    @_guard
    def run(self) -> None:
        print("\n".join(codec_ids()))


class _CommandName(str):
    """A command of `jabara`, the argument of `help` and `man`."""

    label = "command name"

    def __new__(cls, text: str) -> Self:
        if text not in COMMANDS:
            raise ArgumentTypeError(f"no command {text!r}; the commands are {', '.join(COMMANDS)}")
        return super().__new__(cls, text)


class Help(_Command):
    """Print the full help of jabara or of a command."""

    command: Positional[_CommandName | None] = None

    def arguments(self) -> None:
        self.add_argument("command", metavar="COMMAND", nargs="?", help="a command; jabara itself without it")

    def run(self) -> None:
        _help.emit(_help.full_text(_page(self.command)))


class Man(Help):
    """Show the manual page of jabara or of a command."""

    @_guard
    def run(self) -> None:
        _man.show(_page(self.command))


COMMANDS: dict[str, type[_Command]] = {
    "compress": Compress,
    "decompress": Decompress,
    "ls": Ls,
    "verify": Verify,
    "export-weights": ExportWeights,
    "bench": Bench,
    "codecs": Codecs,
    "help": Help,
    "man": Man,
}


class Overview(_Parser):
    """Compress and restore training checkpoints."""

    # Only its help and its refusal of a first argument that is no command are used: Tap's subparsers fill one
    # namespace with the arguments of every command, so `main` parses with the command's own class instead.

    def arguments(self) -> None:
        self.add_subparsers(dest="command", required=True, metavar="COMMAND")
        for name, command in COMMANDS.items():
            self.add_subparser(name, command, help=(inspect.getdoc(command) or "").split("\n")[0])


def _parsers() -> tuple[Overview, dict[str, _Command]]:
    return Overview(prog="jabara"), {name: command(prog=f"jabara {name}") for name, command in COMMANDS.items()}


def _page(name: str | None, parser: _Parser | None = None) -> _help.Page:
    """The help page of the command `name`, or of `jabara` for None, from `parser` if it is already built."""
    if name is None:
        docs = {n: inspect.getdoc(c) or "" for n, c in COMMANDS.items()}
        return _help.overview_page(parser or Overview(prog="jabara"), docs)
    return _help.command_page(name, parser or COMMANDS[name](prog=f"jabara {name}"))


def main(argv: list[str] | None = None) -> None:
    """Run the `jabara` command with `argv`, or with `sys.argv` when `argv` is None.

    The whole argument list is parsed and checked before a command runs, so a usage error (exit 2) or a help
    request (exit 0) changes nothing. A `JabaraError`, `OSError`, or `ValueError` from a command prints one line to
    standard error and exits with status 1.
    """
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        # A usage error (status 2): the short help goes to stderr, where usage errors go.
        print(_help.short_text(_page(None)), end="", file=sys.stderr)
        raise SystemExit(2)
    command = COMMANDS.get(argv[0])
    parser: _Parser = Overview(prog="jabara") if command is None else command(prog=f"jabara {argv[0]}")
    # Looked for before parsing: argparse would report an error in an earlier argument instead of the help.
    if "-H" in argv or "--help" in argv or "-h" in argv:
        page = _page(argv[0] if command is not None else None, parser)
        full = "-H" in argv or "--help" in argv
        _help.emit(_help.full_text(page) if full else _help.short_text(page))
        raise SystemExit(0)
    # argparse reads "--" differently across Python versions and positions (on 3.10 `export-weights a -- --` binds
    # OUT to an empty list; `-- compress ckpt` runs on 3.13 and is refused on 3.10), so no "--" reaches it.
    if "--" in argv:
        parser.error("'--' is not accepted; write a path that starts with '-' as ./-name")
    if not isinstance(parser, _Command):
        parser.parse_args(argv)  # exits with status 2: the first argument is no command
        raise SystemExit(2)
    args = argv[1:]
    if isinstance(parser, _Configured):
        try:
            args = _config.merge(parser, args, option="config", skip=_NOT_KEYS)
        except _config.ConfigError as e:
            print(f"jabara: {_one_line(e)}", file=sys.stderr)
            raise SystemExit(2) from None
        except (JabaraError, OSError) as e:
            print(f"jabara: {_one_line(e)}", file=sys.stderr)
            raise SystemExit(1) from None
    parsed = parser.parse_args(args)
    if isinstance(parsed, _Configured) and parsed.show_config:
        settings = {d: getattr(parsed, d) for d in _config.keys(parsed, _NOT_KEYS)}
        print(json.dumps({"command": argv[0], "config": parsed.config, "settings": settings}, indent=2))
        return
    parsed.run()
