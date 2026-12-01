"""The help of the `jabara` command: -h, -H, --help, `jabara help`, and `jabara` alone."""

from __future__ import annotations

import os
import subprocess
import sys
from argparse import SUPPRESS
from pathlib import Path

import pytest

from jabara import __version__, _help
from jabara.cli import COMMANDS, _page, _parsers, main
from tests.docs.test_pages import SITE_DOCS, USER_PAGES, commands, lines_match

Capture = pytest.CaptureFixture[str]
JABARA = str(Path(sys.executable).parent / "jabara")
NAMES = list(COMMANDS)


@pytest.fixture(autouse=True)
def columns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", "80")


def printed(capsys: Capture, *argv: str, code: int = 0) -> str:
    """Standard output of `jabara *argv`, which must exit with `code` and print nothing on standard error."""
    capsys.readouterr()
    try:
        main(list(argv))
        status: object = 0
    except SystemExit as e:
        status = e.code
    out, err = capsys.readouterr()
    assert (status, err) == (code, "")
    return out


def option_strings(name: str) -> list[str]:
    _, parsers = _parsers()
    return [s for a in parsers[name]._actions if a.help != SUPPRESS for s in a.option_strings]


@pytest.mark.parametrize("name", NAMES)
def test_short_help_lists_every_option_and_fits_a_screen(capsys: Capture, name: str) -> None:
    out = printed(capsys, name, "-h")
    assert out.startswith(f"usage: jabara {name} ")
    assert all(s in out for s in option_strings(name) if s not in ("-h", "-H", "--help"))
    # 24 lines was the budget before --config and --show-config; compress, which has the most options, took the 25th,
    # and --part-size and --parts took six more: two rows, a line of usage, and the wider name column.
    assert len(out.splitlines()) <= 25
    assert f"'jabara {name} --help' or 'jabara {name} -H' prints the full help." in " ".join(out.split())


@pytest.mark.parametrize("name", NAMES)
def test_full_help_has_every_section(capsys: Capture, name: str) -> None:
    out = printed(capsys, name, "--help")
    assert out == printed(capsys, name, "-H") == printed(capsys, "help", name)
    headings = ["options:", "exit status:", "see also:"]
    headings += ["arguments:"] * any(o.positional for o in _page(name).options)
    assert set(headings) <= set(out.splitlines())
    assert all(s in out for s in option_strings(name))
    assert f"{SITE_DOCS}reference/cli.html#jabara-{name}" in out
    assert f"man jabara-{name}" in out


def test_version_prints_the_version_and_exits_0(capsys: Capture) -> None:
    assert printed(capsys, "--version") == f"jabara {__version__}\n"
    # A command does not take it, and it stands alone: anything else with it is a usage error.
    for argv, error in [
        (["codecs", "--version"], "unrecognized arguments: --version"),
        (["--version", "--bogus"], "write --version on its own"),
        (["--version", "codecs"], "write --version on its own"),
    ]:
        with pytest.raises(SystemExit) as e:
            main(argv)
        assert e.value.code == 2, argv
        assert error in capsys.readouterr().err, argv


def test_overview(capsys: Capture) -> None:
    short, full = printed(capsys, "-h"), printed(capsys, "--help")
    assert full == printed(capsys, "-H") == printed(capsys, "help")
    for out in (short, full):
        assert out.startswith("usage: jabara [-h] [--version] COMMAND ...\n")
        assert all(f"\n  {name} " in out for name in NAMES)
        assert SITE_DOCS in out
    # The quick start: a newcomer's first commands, without opening the documentation.
    assert [line for line in short.splitlines() if line.startswith("  $ ")] == [
        "  $ jabara compress checkpoint-1000",
        "  $ jabara verify checkpoint-1000",
        "  $ jabara decompress checkpoint-1000",
    ]
    assert "'jabara codecs' lists the codecs" in full


def test_no_argument_prints_the_short_help_on_stderr_with_status_2(capsys: Capture) -> None:
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        main([])
    out, err = capsys.readouterr()
    assert (exc.value.code, out) == (2, "")
    assert err == _help.short_text(_page(None))


@pytest.mark.parametrize(
    "argv", [["help", "nope"], ["help", "compress", "ls"], ["man", "nope"], ["compress", "x", "-Hx"]]
)
def test_help_and_man_refuse_what_is_not_one_command(capsys: Capture, argv: list[str]) -> None:
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    assert capsys.readouterr().out == ""


def test_text_wraps_to_the_terminal(capsys: Capture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", "60")
    page = _page("bench")
    # Commands, their output and addresses are not broken.
    verbatim = {f"  $ {e.command}" for e in page.examples} | {f"  {line}" for e in page.examples for line in e.output}
    verbatim.add(f"  {page.url}")
    long = [line for line in printed(capsys, "bench", "--help").splitlines() if len(line) > 58]
    assert set(long) <= verbatim


def test_every_command_has_its_text_and_no_other() -> None:
    assert set(_help.TEXTS) == {"", *NAMES}
    for name, text in _help.TEXTS.items():
        assert set(text.see_also) <= set(NAMES) - {name}, name


def test_every_example_is_a_command_that_a_documentation_page_runs() -> None:
    # tests/docs/test_pages.py runs the console blocks of these pages and compares the output they show.
    shown = [(command, output) for page in USER_PAGES for command, output in commands(page)]
    examples = [e for page in [_page(None), *(_page(n) for n in NAMES)] for e in page.examples]
    assert examples
    for example in examples:
        assert any(
            command == example.command and lines_match(list(example.output), output) for command, output in shown
        ), f"{example.command!r} with its output is on no documentation page"


def test_docs_address_is_the_one_the_documentation_tests_use() -> None:
    assert _help.DOCS_URL == SITE_DOCS


def test_a_closed_pipe_ends_the_help_quietly() -> None:
    read, write = os.pipe()
    os.close(read)
    with subprocess.Popen([JABARA, "--help"], stdout=write, stderr=subprocess.PIPE) as proc:
        os.close(write)
        _, err = proc.communicate(timeout=60)
    assert (proc.returncode, err) == (0, b"")


@pytest.mark.parametrize("argv", [["--help"], ["compress", "-h"], ["help", "bench"], ["man", "ls"]])
def test_help_imports_no_framework(argv: list[str]) -> None:
    # DESIGN.md, "Layers": the core never imports torch; help must stay as fast as the rest of the command line.
    code = (
        "import sys\nfrom jabara.cli import main\n"
        f"try:\n    main({argv!r})\nexcept SystemExit:\n    pass\n"
        "heavy = sorted(m for m in ('torch', 'zipnn', 'transformers', 'lightning', 'safetensors') if m in sys.modules)\n"
        "sys.stderr.write(repr(heavy))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stderr == "[]"


def test_help_is_plain_text_on_a_colour_terminal(capsys: Capture, monkeypatch: pytest.MonkeyPatch) -> None:
    # argparse colours its usage from Python 3.14 when it may; the help pages never do.
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.delenv("NO_COLOR", raising=False)
    for argv in (["-h"], ["compress", "-h"], ["bench", "--help"]):
        assert "\x1b" not in printed(capsys, *argv)
