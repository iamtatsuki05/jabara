"""Manual pages of the `jabara` command, rendered from the same `Page` as the help (`jabara._help`).

The pages in docs/man/man1/ are this module's output, committed and installed with the wheel under share/man/man1;
scripts/gen_man_pages.py writes them and tests/jabara/test_man.py checks that they are current.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from jabara import __version__
from jabara._help import EXIT_STATUS, Option, Page, emit

#: The date of the release `__version__` names in CHANGELOG.md; tests/jabara/test_man.py checks that they agree.
DATE = "2026-11-30"
# mandoc -T lint asks for source lines of at most 80 bytes.
_LINE = 80


def name(page: Page) -> str:
    """The name of the page: `jabara`, or `jabara-compress` for a command."""
    return page.prog.replace(" ", "-")


def _esc(text: str) -> str:
    """`text` as one roff line: backslashes and hyphens escaped (so options copy as ASCII hyphens), and a leading
    control character (`.` or `'`) made literal."""
    text = text.replace("\\", "\\e").replace("-", "\\-")
    return f"\\&{text}" if text.startswith((".", "'")) else text


def _text(text: str) -> str:
    """`text` as roff lines of at most 80 bytes, which the formatter fills again."""
    lines = textwrap.wrap(text, _LINE - 2, break_long_words=False, break_on_hyphens=False)
    return "\n".join(_esc(line) for line in lines)


def _option_head(option: Option) -> str:
    """`\\fB\\-\\-threads\\fR \\fIN\\fR`: names in bold, the value in italics."""
    if option.positional:
        return f"\\fI{_esc(option.names)}\\fR"
    parts = []
    for spelling in option.names.split(", "):
        flag, _, value = spelling.partition(" ")
        parts.append(f"\\fB{_esc(flag)}\\fR" + (f" \\fI{_esc(value)}\\fR" if value else ""))
    return ", ".join(parts)


def _option_body(option: Option) -> str:
    notes = [option.help.rstrip(".") + "."] if option.help else []
    if option.takes:
        notes.append(f"Takes a {option.takes}." if option.takes[0] not in "aeiou" else f"Takes an {option.takes}.")
    if option.default:
        notes.append(f"Default: {option.default}.")
    return _text(" ".join(notes))


def _verbatim(lines: list[str]) -> list[str]:
    return [".RS 4", ".nf", *(_esc(line) for line in lines), ".fi", ".RE"]


def roff(page: Page) -> str:
    """The manual page of `page`, in the man(7) macros."""
    out = [
        f'.TH {name(page).upper()} 1 {DATE} "jabara {__version__}" "Jabara Manual"',
        # No hyphenation: a word split at a line end would copy as two words.
        ".nh",
        ".SH NAME",
        _text(f"{name(page)} - {page.summary}"),
        ".SH SYNOPSIS",
        f".B {_esc(page.prog)}",
        _text(page.usage.removeprefix(page.prog).strip()),
        ".SH DESCRIPTION",
    ]
    for i, paragraph in enumerate(page.description or (page.summary,)):
        out += [".PP"] * bool(i) + [_text(paragraph)]
    if page.commands:
        out.append(".SH COMMANDS")
        for command, summary in page.commands:
            out += [
                ".TP",
                f"\\fBjabara {_esc(command)}\\fR",
                _text(summary),
                f"See \\fBjabara\\-{_esc(command)}\\fR(1).",
            ]
    sections = (
        ("ARGUMENTS", [o for o in page.options if o.positional]),
        ("OPTIONS", [o for o in page.options if not o.positional]),
    )
    for title, options in sections:
        if options:
            out.append(f".SH {title}")
            for option in options:
                out += [".TP", _option_head(option), _option_body(option)]
    out.append(".SH EXIT STATUS")
    for status, text in EXIT_STATUS:
        out += [".TP", f".B {status}", _text(text)]
    if page.examples:
        out.append(".SH EXAMPLES")
        for i, example in enumerate(page.examples):
            out += [".PP"] * bool(i) + _verbatim([f"$ {example.command}", *example.output])
    out.append(".SH SEE ALSO")
    related = [f"\\fBjabara\\-{_esc(command)}\\fR(1)" for command in page.see_also]
    if page.name:
        related.insert(0, "\\fBjabara\\fR(1)")
    out += [",\n".join(related), ".PP", "The documentation:", f"\\fI{_esc(page.url)}\\fR"]
    return "\n".join(out) + "\n"


def show(page: Page) -> None:
    """`jabara man`: open the page with man(1) on a terminal; print its roff source anywhere else."""
    text = roff(page)
    if not sys.stdout.isatty():
        emit(text)
        return
    man = shutil.which("man")
    if man is None:
        target = f"{page.prog} --help" if page.name else "jabara --help"
        raise FileNotFoundError(f"no man program on PATH; '{target}' prints the same text")
    with tempfile.TemporaryDirectory(prefix="jabara-man-") as tmp:
        path = Path(tmp) / f"{name(page)}.1"
        path.write_text(text, encoding="utf-8")
        # A name with a slash is a file to man-db and to the BSD and macOS man alike.
        status = subprocess.run([man, str(path)], check=False).returncode
    if status:
        raise SystemExit(status)
