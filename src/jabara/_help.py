"""The help pages of the `jabara` command.

A `Page` is built from a command's parser, so an option a command declares shows up in the short help (`-h`), the
full help (`--help`, `-H`, `jabara help`), the manual pages (`jabara._man`) and the command reference
(docs/_ext/jabara_reference.py) without an edit here. This module adds what a parser does not hold: what each command
reads, writes and prints, examples, and related commands. tests/jabara/test_help.py checks that every example is a
command, with its output, that a documentation page runs.
"""

from __future__ import annotations

import argparse
import inspect
import re
import shutil
import sys
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass

from jabara.formats import directory_patterns, file_patterns

DOCS_URL = "https://jabara.iamtatsuki05.com/docs/"
CLI_URL = f"{DOCS_URL}reference/cli.html"


@dataclass(frozen=True)
class Example:
    """A command line and what it prints, where `...` stands for text that varies."""

    command: str
    output: tuple[str, ...] = ()


@dataclass(frozen=True)
class Option:
    """One argument or option as a page shows it."""

    #: `PATH`, `--threads N`, or `-h, -H, --help`.
    names: str
    help: str
    #: The values it takes, from the `label` of the argument's type: "positive integer", "path".
    takes: str | None
    #: The default, when the parser has one that is not "unset".
    default: str | None
    positional: bool


@dataclass(frozen=True)
class Page:
    """Everything a help page, a manual page and the reference say about `jabara` or one of its commands."""

    #: The command name (`compress`), or "" for `jabara` itself.
    name: str
    summary: str
    #: The usage line without "usage: ".
    usage: str
    #: Paragraphs.
    description: tuple[str, ...]
    #: (name, summary) of every command; only `jabara` itself has them.
    commands: tuple[tuple[str, str], ...]
    options: tuple[Option, ...]
    examples: tuple[Example, ...]
    #: Names of related commands.
    see_also: tuple[str, ...]

    @property
    def prog(self) -> str:
        return f"jabara {self.name}" if self.name else "jabara"

    @property
    def url(self) -> str:
        return f"{CLI_URL}#jabara-{self.name}" if self.name else DOCS_URL


def _paragraphs(text: str) -> tuple[str, ...]:
    """The paragraphs of `text`, separated by blank lines, each joined into one line."""
    return tuple(" ".join(p.split()) for p in inspect.cleandoc(text).split("\n\n") if p.strip())


def _first_sentence(text: str) -> str:
    first = _paragraphs(text)[0]
    return first.split(". ")[0].rstrip(".") + "."


def _examples(text: str) -> tuple[Example, ...]:
    """Examples written as a console block: a `$ ` line is a command, the lines up to the next one its output."""
    found: list[Example] = []
    for line in inspect.cleandoc(text).splitlines():
        if line.startswith("$ "):
            found.append(Example(line[2:]))
        else:
            found[-1] = Example(found[-1].command, (*found[-1].output, line))
    return tuple(found)


@dataclass(frozen=True)
class _Text:
    """What a parser does not hold about a command: paragraphs, examples as a console block, and related commands."""

    description: str
    examples: str
    see_also: tuple[str, ...]


_SIZES = """Sizes count tensor bytes, not file bytes: RAW is the bytes of the tensors and STORED the bytes of their
    encoded chunks, and P is 100 * STORED / RAW with one decimal ('empty' when RAW is 0). The bytes of a torch file
    around its tensors count as one more tensor, '(remainder)', so its RAW is the file's size."""
_FILES = ", ".join(file_patterns())
_IN_DIRECTORY = ", ".join(directory_patterns())

# The examples are commands of the documentation pages with the output those pages show, which
# tests/docs/test_pages.py runs; tests/jabara/test_help.py checks that each one is there.
TEXTS: dict[str, _Text] = {
    "": _Text(
        description="""
            Jabara stores the weights and the optimizer state of a training checkpoint as .jbr archives. By default
            every tensor comes back bit for bit, and every read checks a CRC-32 per chunk.

            PATH is a checkpoint file or a checkpoint directory, such as one that a Hugging Face Trainer writes;
            'jabara help compress' names the files it takes. 'jabara COMMAND -h' lists the options of a command,
            'jabara help COMMAND' prints its full help, and 'jabara codecs' lists the codecs. Every command with options also reads them from a JSON,
            YAML, or TOML file: 'jabara COMMAND --config FILE'.
        """,
        examples="""
            $ jabara compress checkpoint-1000
            checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
            checkpoint-1000/optimizer.pt.jbr: ... -> ... bytes (...% of original)
            $ jabara verify checkpoint-1000
            ok checkpoint-1000/model.safetensors.jbr
            ok checkpoint-1000/optimizer.pt.jbr
            $ jabara decompress checkpoint-1000
            checkpoint-1000/model.safetensors
            checkpoint-1000/optimizer.pt
        """,
        see_also=("compress", "decompress", "verify", "ls", "codecs", "man"),
    ),
    "compress": _Text(
        description=f"""
            On a file ({_FILES}) it writes FILE.jbr next to it. On a directory it takes the regular files named
            {_IN_DIRECTORY}, not recursively, and leaves every other file alone. A linked file, a symbolic link or a
            file with more than one hard link, is left alone with one 'jabara: PATH: ...; left alone' line on
            standard error, and refused when named on its own. It writes
            and verifies every archive first, then deletes the inputs unless --keep is given. On a directory, if one
            file fails, it deletes the archives it wrote and every input stays. Before it changes anything, it refuses
            a file that sits next to its own archive. With --keep it leaves both, so a rerun with --keep refuses
            only a file whose archive does not give it back: it restores each such archive in memory, as verify
            decodes it, and compares it with the file. A file whose archive gives it back is left as it is, and a
            file or directory with nothing left to do prints 'PATH: skipped, already compressed' and exits 0. A torch file is taken apart from the pickle's opcodes without
            running it; tensor names come from PyTorch's restricted unpickler, torch.load(weights_only=True). When
            that does not read the file, or torch is older than 2.10, it prints one 'jabara:' line on standard error and stores
            its tensors with the role 'other', and the file still comes back byte for byte.

            With --part-size SIZE or --parts N, each archive is written as several files, as 'jabara split' cuts
            one; an archive that fits SIZE stays one file. The parts are chosen after the tensors are coded, so
            --dry-run does not show them.

            --dry-run prints the files a real run would take and their size on disk, and changes nothing. It checks
            names, links, a file beside its archive, and the --base archives, but reads no tensor and does not take
            a file apart, so a file that the real run cannot read is listed too (such as an np.savez_compressed
            file or a torch.save file in the legacy format), and the real run then refuses it. With --keep, it
            also restores each archive that sits beside its file and compares the two, as the real run does.

            It prints one line per archive: 'PATH: RAW -> STORED bytes (P% of original)'. {_SIZES}
        """,
        examples="""
            $ jabara compress checkpoint-1000
            checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
            checkpoint-1000/optimizer.pt.jbr: ... -> ... bytes (...% of original)
            $ jabara compress checkpoint-1100/model.safetensors --base checkpoint-1000/model.safetensors.jbr
            checkpoint-1100/model.safetensors.jbr: ... -> ... bytes (...% of original)
        """,
        see_also=("decompress", "verify", "ls", "split", "bench"),
    ),
    "decompress": _Text(
        description="""
            On a file it reads ARCHIVE.jbr and writes the file without the .jbr suffix; it refuses to write over a
            file that exists. On a directory it restores every *.jbr file in it, all or nothing. Without --keep, a
            linked archive, a symbolic link or a file with more than one hard link, is left alone with one
            'jabara: PATH: ...; left alone' line on standard error, and refused when named on its own; --keep only
            reads, so it restores through a link as through any other archive. It deletes each
            archive, every part of a split one, unless --keep is given.

            --jobs N restores N archives of a directory at the same time, which is faster for many files and uses
            more memory, about N files' worth. --threads stays the total: each archive gets THREADS / N of them
            (at least one, and N is at most the number of archives). If a file fails, the error is the one the first failing archive in name order gives, as
            with --jobs 1.

            It prints the path of each restored file.
        """,
        examples="""
            $ jabara decompress checkpoint-1000
            checkpoint-1000/model.safetensors
            checkpoint-1000/optimizer.pt
            $ jabara decompress checkpoint-1100/model.safetensors.jbr --base checkpoint-1000/model.safetensors.jbr
            checkpoint-1100/model.safetensors
        """,
        see_also=("compress", "verify"),
    ),
    "ls": _Text(
        description=f"""
            It reads the archive, or the *.jbr files of the directory, and changes no file.

            It prints one line per archive, 'PATH: N tensors, RAW -> STORED bytes (P% of original)', then one
            indented line per tensor with its name, dtype, shape, role, codec and sizes. With --json it prints a JSON
            list of objects with the keys 'path' and 'tensors'. {_SIZES}
        """,
        examples="""
            $ jabara ls checkpoint-1000
            checkpoint-1000/model.safetensors.jbr: 4 tensors, ... -> ... bytes (...% of original)
              0.bias float32 [256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
              0.weight float32 [256, 256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
              2.bias float32 [256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
              2.weight float32 [256, 256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
            checkpoint-1000/optimizer.pt.jbr: 13 tensors, ... -> ... bytes (...% of original)
              state/0/step float32 [] step bytegroup-zstd/1 ... -> ... bytes (...% of original)
              state/0/exp_avg float32 [256, 256] adam_m bytegroup-zstd/1 ... -> ... bytes (...% of original)
              state/0/exp_avg_sq float32 [256, 256] adam_v bytegroup-zstd/1 ... -> ... bytes (...% of original)
              state/1/step float32 [] step bytegroup-zstd/1 ... -> ... bytes (...% of original)
              state/1/exp_avg float32 [256] adam_m bytegroup-zstd/1 ... -> ... bytes (...% of original)
              state/1/exp_avg_sq float32 [256] adam_v bytegroup-zstd/1 ... -> ... bytes (...% of original)
              state/2/step float32 [] step bytegroup-zstd/1 ... -> ... bytes (...% of original)
              state/2/exp_avg float32 [256, 256] adam_m bytegroup-zstd/1 ... -> ... bytes (...% of original)
              state/2/exp_avg_sq float32 [256, 256] adam_v bytegroup-zstd/1 ... -> ... bytes (...% of original)
              state/3/step float32 [] step bytegroup-zstd/1 ... -> ... bytes (...% of original)
              state/3/exp_avg float32 [256] adam_m bytegroup-zstd/1 ... -> ... bytes (...% of original)
              state/3/exp_avg_sq float32 [256] adam_v bytegroup-zstd/1 ... -> ... bytes (...% of original)
              (remainder) uint8 [...] other bytegroup-zstd/1 ... -> ... bytes (...% of original)
        """,
        see_also=("verify", "codecs"),
    ),
    "verify": _Text(
        description="""
            It decodes every chunk of the archive, or of every *.jbr file of the directory, and checks its CRC-32. It
            changes no file.

            It prints 'ok PATH' for each archive. A damaged archive makes it print 'jabara: MESSAGE' on standard error
            and exit with status 1.
        """,
        examples="""
            $ jabara verify checkpoint-1000
            ok checkpoint-1000/model.safetensors.jbr
            ok checkpoint-1000/optimizer.pt.jbr
        """,
        see_also=("compress", "decompress", "ls"),
    ),
    "split": _Text(
        description="""
            It cuts the archive, or every *.jbr file of the directory that is not split yet, into several files and
            does not encode anything again. SIZE is a whole number and a unit: KB, MB, GB, TB count 1000s, KiB, MiB,
            GiB, TiB count 1024s, and no unit or B counts bytes, in any case. With --part-size every part,
            its 52-byte header included, is at most SIZE bytes; an archive that fits stays as it is. With --parts every
            archive gets N parts of about the same size. A cut falls between chunks, so a chunk is never split; it
            refuses a SIZE below one chunk and an N above the number of places it can cut. The first part keeps the
            path of the archive and the others are beside it, named PATH.002, PATH.003 and so on. Every other
            command takes the first part, or the directory, as the whole archive.

            It prints 'PATH: N parts' for each archive. On a directory it prints 'PATH: skipped, already split' for
            an archive that is split. A linked archive that is not split yet, a symbolic link or a file with more
            than one hard link, is left alone with one 'jabara: PATH: ...; left alone' line on standard error, and
            refused when named on its own; a directory that holds only such archives is an error. It writes every part under a temporary name and renames the first part last,
            so an archive is never left half cut; on a directory a failure stops there, and the archives before it
            stay split.
        """,
        examples="""
            $ jabara split checkpoint-1000/model.safetensors.jbr --part-size 300KB
            checkpoint-1000/model.safetensors.jbr: 2 parts
        """,
        see_also=("join", "compress", "verify"),
    ),
    "join": _Text(
        description="""
            It writes the parts of the split archive whose first part is PATH, or of every split *.jbr file of the
            directory, back as one archive, byte for byte as it was before it was cut, and deletes the other
            parts. It checks the parts first, and a part that is missing, out of order, truncated, changed or cut from
            another archive stops it with status 1 before it changes a file.

            It prints 'PATH: joined N parts' for each archive. On a directory it prints 'PATH: skipped, not split'
            for an archive that is one file. A split archive with a linked part, a symbolic link or a file with more
            than one hard link, is left alone with one 'jabara: PART: ...; left alone' line on standard error that
            names its first linked part, and refused when named on its own; a directory that holds only such archives
            is an error.
        """,
        examples="""
            $ jabara join checkpoint-1000/model.safetensors.jbr
            checkpoint-1000/model.safetensors.jbr: joined 2 parts
        """,
        see_also=("split", "verify"),
    ),
    "export-weights": _Text(
        description="""
            It writes the tensors of ARCHIVE that have the role 'weight' to OUT, a safetensors file, and keeps the
            archive. For an archive of a safetensors file, OUT is the original file byte for byte. It refuses an OUT
            that exists, an archive with no tensor of that role (such as one of optimizer.pt), and a delta archive.

            It prints nothing.
        """,
        examples="""
            $ jabara export-weights checkpoint-1000/model.safetensors.jbr exported.safetensors
        """,
        see_also=("compress", "ls"),
    ),
    "bench": _Text(
        description="""
            It runs each candidate codec in memory on the same tensors and writes no file. Without --candidates it
            runs every lossless codec that needs no base, plus the delta codecs when --base is given. It skips a
            codec whose optional package is missing and says so in a 'jabara: skipped ID: REASON' line on standard
            error. A candidate whose codec does not take the dtype of a tensor has no row for that tensor's role, and
            a 'jabara: skipped CANDIDATE on role ROLE: REASON' line says so; when no candidate takes any tensor, it
            exits with status 1.

            It prints a header line, 'N threads, best of REPEATS, W warm-up, chunk SIZE bytes', then one line per
            candidate and role: sizes, encode and decode throughput in MB/s (10^6 bytes per second), and 'exact' or
            'NOT EXACT'. A row that is NOT EXACT still exits with status 0. With --json it prints the report as one
            line of JSON.
        """,
        examples="""
            $ jabara bench checkpoint-1000/model.safetensors --candidates raw/1,zstd/1,bytegroup-zstd/1 --repeats 3
            ... threads, best of 3, 1 warm-up, chunk ... bytes
            raw/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
            zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
            bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
        """,
        see_also=("codecs", "compress"),
    ),
    "codecs": _Text(
        description="""
            Without an argument it prints the id of every registered codec, one per line, in name order.

            With --long it prints a block per codec: what it does, its type (lossless or lossy), whether it needs a
            base, the dtypes it encodes, its parameters and their defaults, the jabara extra it needs and whether
            that is installed here, and the works it builds on. With ID it prints all of that for one codec, with the
            codec's full description. --json prints the same as JSON.

            Each work is marked with how the codec relates to it. 'wraps': the codec calls this library.
            'describes': the work describes the method or the format of a library the codec wraps. 'related': the
            work has the same idea; the codec is this project's own and does not reproduce its method.
        """,
        examples="""
            $ jabara codecs
            bytegroup-zstd/1
            quant8-linear/1
            quant8-log/1
            raw/1
            sub-delta/1
            xor-delta/1
            zipnn/1
            zstd/1
            $ jabara codecs raw/1
            raw/1: Stores the bytes unchanged.

            type: lossless; needs no base; dtypes: every dtype; parameters: none
        """,
        see_also=("bench",),
    ),
    "help": _Text(
        description="""
            It prints the same text as 'jabara COMMAND --help', or as 'jabara --help' without COMMAND.
        """,
        examples="",
        see_also=("man",),
    ),
    "man": _Text(
        description="""
            On a terminal it opens the manual page of COMMAND, or of jabara without COMMAND, with the man program.
            Anywhere else it prints the page's roff source. It shows the page that 'man jabara-COMMAND' shows when the
            installed pages are on the man path, and works where they are not.
        """,
        examples="",
        see_also=("help",),
    ),
}

EXIT_STATUS = (
    ("0", "The command succeeded, or help or the version was printed."),
    ("1", "The command failed. It prints one line, 'jabara: MESSAGE', on standard error."),
    ("2", "Usage error. It prints the usage and an error line on standard error, and runs nothing."),
    (
        "141",
        "Standard output was closed, as by 'head', before the command was done. It stops and prints nothing. A failure exits 1 or 2 instead.",
    ),
)


def _actions(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    # argparse lists a parser's arguments only in _actions.
    return [a for a in parser._actions if a.help != argparse.SUPPRESS]  # noqa: SLF001


def _option(action: argparse.Action) -> Option:
    names = ", ".join(action.option_strings) or str(action.metavar or action.dest)
    if action.option_strings and action.nargs != 0:
        names += f" {action.metavar or action.dest.upper()}"
    takes = getattr(action.type, "label", None)
    unset = action.default in (None, False, argparse.SUPPRESS) or action.nargs == 0
    return Option(
        names=names,
        help=action.help or "",
        takes=takes if isinstance(takes, str) else None,
        default=None if unset else str(action.default),
        positional=not action.option_strings,
    )


# From Python 3.14 argparse colours its usage on a terminal; the pages are plain text and roff.
_SGR = re.compile(r"\x1b\[[0-9;]*m")


def _usage(parser: argparse.ArgumentParser) -> str:
    return " ".join(_SGR.sub("", parser.format_usage()).removeprefix("usage: ").split())


def command_page(name: str, parser: argparse.ArgumentParser) -> Page:
    """The page of the command `name`, whose parser is `parser`."""
    summary, *rest = _paragraphs(parser.description or "")
    text = TEXTS[name]
    return Page(
        name=name,
        summary=summary,
        usage=_usage(parser),
        description=(*rest, *_paragraphs(text.description)),
        commands=(),
        options=tuple(_option(a) for a in _actions(parser)),
        examples=_examples(text.examples),
        see_also=text.see_also,
    )


def overview_page(parser: argparse.ArgumentParser, commands: Mapping[str, str]) -> Page:
    """The page of `jabara` itself; `commands` maps each command to its docstring."""
    text = TEXTS[""]
    return Page(
        name="",
        summary=_paragraphs(parser.description or "")[0],
        usage=_usage(parser),
        description=_paragraphs(text.description),
        commands=tuple((name, _first_sentence(doc)) for name, doc in commands.items()),
        options=tuple(_option(a) for a in _actions(parser) if a.option_strings),
        examples=_examples(text.examples),
        see_also=text.see_also,
    )


# --- plain text ---

_INDENT = "  "
_MAX_WIDTH = 100
_MIN_WIDTH = 40
# Names longer than this go on a line of their own, with the help below them.
_NAME_COLUMN = 24


def width() -> int:
    """The width help text wraps to: the terminal's (or $COLUMNS), at most 100 columns."""
    return max(_MIN_WIDTH, min(shutil.get_terminal_size().columns, _MAX_WIDTH) - 2)


def _fill(text: str, cols: int, indent: str = "") -> list[str]:
    return textwrap.wrap(text, cols, initial_indent=indent, subsequent_indent=indent, break_on_hyphens=False) or [""]


def _table(rows: list[tuple[str, str]], cols: int) -> list[str]:
    """Two columns: a name, and its text wrapped beside it."""
    column = min(max((len(n) for n, _ in rows), default=0), _NAME_COLUMN) + len(_INDENT) * 2
    out: list[str] = []
    for name, text in rows:
        head = f"{_INDENT}{name}"
        lines = _fill(text, cols, " " * column)
        if len(head) + len(_INDENT) <= column:
            lines[0] = head.ljust(column) + lines[0].lstrip()
        else:
            out.append(head)
        out += lines
    return out


def _usage_lines(page: Page, cols: int) -> list[str]:
    """`usage: ...`, wrapped between bracketed groups, with the later lines under the first argument."""
    lines = [f"usage: {page.prog}"]
    indent = " " * (len(lines[0]) + 1)
    for word in re.findall(r"\[[^\]]*\]|\S+", page.usage.removeprefix(page.prog)):
        if len(lines[-1]) + 1 + len(word) > cols and lines[-1].strip() != "":
            lines.append(indent + word)
        else:
            lines[-1] += f" {word}"
    return lines


def option_text(option: Option) -> str:
    """The help of `option`, then what it takes and its default in brackets: `timed runs per codec [positive
    integer, default 3]`."""
    notes = [n for n in (option.takes, f"default {option.default}" if option.default else None) if n]
    return f"{option.help} [{', '.join(notes)}]" if notes else option.help


def _example_lines(example: Example, *, output: bool = True) -> list[str]:
    return [f"{_INDENT}$ {example.command}", *(f"{_INDENT}{line}".rstrip() for line in example.output if output)]


def short_text(page: Page) -> str:
    """The help `-h` prints: the usage, one line per argument and option, and one example."""
    cols = width()
    out = [*_usage_lines(page, cols), "", *_fill(page.summary, cols), ""]
    if page.commands:
        out += ["commands:", *_table(list(page.commands), cols), ""]
        out += ["quick start:", *(line for e in page.examples for line in _example_lines(e, output=False)), ""]
    else:
        rows = [(o.names, option_text(o)) for o in page.options if "--help" not in o.names]
        out += [*_table(rows, cols), ""] if rows else []
        if page.examples:
            out += ["example:", *_example_lines(page.examples[0], output=False), ""]
    more = f"'{page.prog} --help' or '{page.prog} -H' prints the full help."
    if not page.name:
        more += f" Documentation: {DOCS_URL}"
    out += _fill(more, cols)
    return "\n".join(out) + "\n"


def full_text(page: Page) -> str:
    """The help `--help`, `-H` and `jabara help` print."""
    cols = width()
    out = [*_usage_lines(page, cols), "", *_fill(page.summary, cols)]
    for paragraph in page.description:
        out += ["", *_fill(paragraph, cols)]
    if page.commands:
        out += ["", "commands:", *_table(list(page.commands), cols)]
    positionals = [(o.names, option_text(o)) for o in page.options if o.positional]
    if positionals:
        out += ["", "arguments:", *_table(positionals, cols)]
    out += ["", "options:", *_table([(o.names, option_text(o)) for o in page.options if not o.positional], cols)]
    out += ["", "exit status:", *_table(list(EXIT_STATUS), cols)]
    if page.examples:
        out += ["", "examples:" if len(page.examples) > 1 else "example:"]
        for i, example in enumerate(page.examples):
            out += ([""] if i else []) + _example_lines(example)
    out += ["", "see also:"]
    related = ", ".join(f"jabara {name}" for name in page.see_also)
    out += _fill(related, cols, _INDENT) if related else []
    out += [f"{_INDENT}{page.url}", f"{_INDENT}man {page.prog.replace(' ', '-')}"]
    return "\n".join(out) + "\n"


def emit(text: str) -> None:
    """Write `text` to standard output, as `print` does: nowhere when there is none (`sys.stdout` is None). A reader
    that is gone, such as `head`, is handled by `jabara.cli.main`."""
    if sys.stdout is not None:
        sys.stdout.write(text)
