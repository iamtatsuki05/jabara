"""The manual pages: generated from the help, committed in docs/man/man1/, valid roff, and shown by `jabara man`."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from jabara import __version__, _man
from jabara.cli import COMMANDS, _page, main
from tests.scripts import load_script

ROOT = Path(__file__).resolve().parents[2]
GEN = load_script(ROOT / "scripts" / "gen_man_pages.py")
JABARA = str(Path(sys.executable).parent / "jabara")


def test_committed_pages_are_current() -> None:
    assert GEN.stale() == [], "docs/man/man1 is stale: run python scripts/gen_man_pages.py"


def test_one_page_for_jabara_and_each_command() -> None:
    assert sorted(GEN.pages()) == sorted(["jabara.1", *(f"jabara-{name}.1" for name in COMMANDS)])


def test_date_is_the_release_date_of_the_version() -> None:
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## \[{re.escape(__version__)}\] - {_man.DATE}$", changelog, re.MULTILINE)


# mandoc on macOS and the BSDs, groff (with man-db) on Linux; CI's runner has groff.
LINTERS = {"mandoc": ["mandoc", "-T", "lint", "-W", "warning"], "groff": ["groff", "-man", "-ww", "-z"]}


@pytest.mark.parametrize("linter", sorted(LINTERS))
def test_pages_are_valid_roff(linter: str) -> None:
    if shutil.which(linter) is None:
        pytest.skip(f"{linter} is not installed")
    for page in sorted((ROOT / "docs" / "man" / "man1").glob("*.1")):
        result = subprocess.run([*LINTERS[linter], str(page)], capture_output=True, text=True, check=False)
        assert (result.returncode, result.stdout + result.stderr) == (0, ""), page.name


@pytest.mark.parametrize("name", [None, *COMMANDS])
def test_jabara_man_prints_the_installed_page_off_a_terminal(name: str | None) -> None:
    result = subprocess.run([JABARA, "man", *([name] if name else [])], capture_output=True, text=True, check=True)
    page = "jabara.1" if name is None else f"jabara-{name}.1"
    assert result.stdout == (ROOT / "docs" / "man" / "man1" / page).read_text(encoding="utf-8")


def test_roff_escapes_what_roff_would_read_as_markup() -> None:
    assert _man._text("--keep") == "\\-\\-keep"
    assert _man._text("a\\b") == "a\\eb"
    # A line that starts with a dot or a quote would be a request; wrapping must not make one either.
    assert all(line.startswith("\\&.") for line in _man._text("... threads").splitlines())
    assert not any(re.match(r"[.']", line) for line in _man._text("x " * 39 + "... y").splitlines())


def test_man_without_a_man_program_names_the_help(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(SystemExit) as exc:
        main(["man", "compress"])
    assert exc.value.code == 1
    assert capsys.readouterr().err == "jabara: no man program on PATH; 'jabara compress --help' prints the same text\n"


def test_man_opens_the_page_with_man_on_a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_run(argv: list[str], check: bool) -> subprocess.CompletedProcess[str]:
        seen.append(Path(argv[1]).read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/man")
    monkeypatch.setattr(subprocess, "run", fake_run)
    main(["man", "verify"])
    assert seen == [_man.roff(_page("verify"))]
