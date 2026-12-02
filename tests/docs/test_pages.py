"""Every example in the documentation runs as shown.

Shell examples are `console` blocks: each `$` line of a page runs, in page order, in one temporary directory that
holds the scripts of docs/_snippets/ and the checkpoint that make_checkpoint.py writes; the lines after a command are
its expected output, where `...` matches any text. Python examples on pages run in the Sphinx doctest build, so a
page may not hold a plain Python block. The Python blocks of README.md and README_JA.md run here.
"""

from __future__ import annotations

import doctest
import json
import os
import pkgutil
import re
import shlex
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest

import jabara
from jabara.codecs import get_codec
from tests.scripts import load_script

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
SNIPPETS = DOCS / "_snippets"
# The Japanese tree (docs/ja/) is checked against these pages by test_translation.py.
PAGES = sorted(
    p
    for p in DOCS.rglob("*.md")
    if not p.relative_to(DOCS).parts[0].startswith("_") and p.relative_to(DOCS).parts[0] != "ja"
)
READMES = [ROOT / "README.md", ROOT / "README_JA.md"]
# Where the documentation is deployed. GitHub does not render the MyST sources, so the READMEs link the pages there.
SITE_DOCS = "https://jabara.iamtatsuki05.com/docs/"
USER_PAGES = [*READMES, *(p for p in PAGES if p != DOCS / "README.md")]
FENCE = re.compile(r"^(`{3,})[ \t]*(\{[\w-]+\}|[\w-]*)[^\n]*\n(.*?)^\1[ \t]*$", re.MULTILINE | re.DOTALL)
NOT_RUN = (
    "git clone ",
    "cd jabara",
    "pip install ",
    "uv pip install ",
    "uv add ",
    "uv sync ",
    "python -m venv ",
    "source ",
)
INSTALL_EXTRAS = set(metadata.metadata("jabara").get_all("Provides-Extra") or [])
BIN = Path(sys.executable).parent
BUILT_IN = load_script(DOCS / "_ext" / "jabara_reference.py").builtin_codec_ids()


def blocks(page: Path) -> list[tuple[str, str]]:
    return [(m.group(2), m.group(3)) for m in FENCE.finditer(page.read_text(encoding="utf-8"))]


def commands(page: Path) -> list[tuple[str, list[str]]]:
    """The `$` lines of the page's console blocks, each with the output lines shown after it."""
    found: list[tuple[str, list[str]]] = []
    for lang, body in blocks(page):
        if lang != "console":
            continue
        for line in body.splitlines():
            if line.startswith("$ "):
                found.append((line[2:], []))
            else:
                assert found, f"{page}: output before the first command"
                found[-1][1].append(line)
    return found


def lines_match(shown: list[str], actual: list[str]) -> bool:
    """Line for line, with `...` matching any text inside one line. It never matches a newline, so an output line
    that is missing or extra fails. No shown line means that the command prints nothing."""
    checker = doctest.OutputChecker()
    return len(shown) == len(actual) and all(
        checker.check_output(s + "\n", a + "\n", doctest.ELLIPSIS) for s, a in zip(shown, actual, strict=True)
    )


def json_line_matches(shown: str, actual: list[str]) -> bool:
    """One JSON object on one line. The shown line is JSON in which `...` stands for a value that varies. The
    object printed must have the same top-level keys, in the same order, and equal the shown value for every key
    whose shown value is not `...`."""
    if len(actual) != 1:
        return False
    try:
        want, got = json.loads(shown.replace("...", "null")), json.loads(actual[0])
    except json.JSONDecodeError:
        return False
    return (
        isinstance(want, dict)
        and isinstance(got, dict)
        and list(want) == list(got)
        and all(v is None or v == got[k] for k, v in want.items())
    )


def output_matches(shown: list[str], actual: list[str]) -> bool:
    if len(shown) == 1 and shown[0].startswith("{"):
        return json_line_matches(shown[0], actual)
    return lines_match(shown, with_slashes(actual))


def with_slashes(actual: list[str]) -> list[str]:
    """The command prints paths with the platform's separator (docs/reference/cli.md, "Output"); the pages show "/"."""
    return actual if os.sep == "/" else [line.replace(os.sep, "/") for line in actual]


def test_ellipsis_matches_within_one_line_only() -> None:
    assert lines_match(["a: ... -> ... bytes"], ["a: 1 -> 2 bytes"])
    assert not lines_match(["a", "..."], ["a", "b", "c"])  # a line in the middle is not hidden
    assert not lines_match(["a", "c"], ["a", "b", "c"])
    assert not lines_match(["a ... c"], ["a b", "c"])
    assert not lines_match([], ["a line the page does not show"])


def test_json_line_is_checked_by_its_top_level_keys() -> None:
    shown = '{"bench":1,"environment":...,"rows":...}'
    assert output_matches([shown], ['{"bench":1,"environment":{"threads":8},"rows":[]}'])
    assert not output_matches([shown], ['{"bench":2,"environment":{},"rows":[]}'])  # a shown value must be equal
    assert not output_matches([shown], ['{"bench":1,"rows":[],"environment":{}}'])  # same keys, same order
    assert not output_matches([shown], ['{"bench":1,"environment":{}}'])
    assert not output_matches([shown], ["Warning: text", '{"bench":1,"environment":{},"rows":[]}'])  # one line
    assert not output_matches([shown], ["not json"])


def name(page: Path) -> str:
    return page.relative_to(ROOT).as_posix()


@pytest.mark.parametrize("page", PAGES + READMES, ids=name)
def test_no_unchecked_code_block(page: Path) -> None:
    allowed = {"console", "text", "json", "{testcode}", "{testoutput}", "{testsetup}", "{literalinclude}"}
    allowed |= {"{toctree}", "{include}", "{eval-rst}"}
    if page in READMES:
        # GitHub renders the README, so it holds plain fences only; the Python blocks run in test_readme_python_runs.
        allowed = {"console", "text", "python"}
    langs = {lang for lang, _ in blocks(page)}
    assert langs <= allowed, f"{name(page)}: unchecked code blocks {sorted(langs - allowed)}"
    text = page.read_text(encoding="utf-8")
    assert not re.search(r"^~~~", text, re.MULTILINE), f"{name(page)}: use backtick fences"
    for lang, body in blocks(page):
        if lang == "{eval-rst}":  # autodoc only: a code block in reStructuredText would escape the checks
            assert all(line.startswith((".. auto", "   :")) for line in body.splitlines() if line.strip())
    assert not indented_code(text), f"{name(page)}: indented code block at {indented_code(text)}; use a fence"
    # Included files are ones a test runs, or generated files that test_reference.py checks.
    for target in re.findall(r"^`{3,}\{literalinclude\}[ \t]+(\S+)", text, re.MULTILINE):
        folder = (page.parent / target).resolve().parent
        assert folder in (SNIPPETS, DOCS / "_generated", ROOT / "examples" / "extend"), f"{name(page)}: {target}"


def indented_code(text: str) -> list[str]:
    """Lines indented four spaces or a tab outside fences and list items, which MyST renders as code."""
    found, owner = [], ""
    for line in re.sub(FENCE, "", text).splitlines():
        if line.strip() and not line.startswith((" ", "\t")):
            owner = line
        elif line.startswith(("    ", "\t")) and not re.match(r"\s*([-*+]|\d+\.)\s", owner):
            found.append(line)
    return found


def test_indented_code_is_found() -> None:
    assert indented_code("text\n\n    $ jabara frobnicate\n")
    assert not indented_code("- item\n\n    more\n")
    assert not indented_code("```console\n    $ x\n```\n")


def _run(command: str, cwd: Path) -> str:
    argv = shlex.split(command)
    if argv[0] == "jabara":
        argv[0] = str(BIN / "jabara")
    elif argv[0] == "python":
        argv[0] = sys.executable
    else:
        raise AssertionError(f"unexpected command {command!r}")
    result = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"{command!r} exited {result.returncode}:\n{result.stdout}{result.stderr}"
    return result.stdout


def page_scripts(page: Path) -> list[Path]:
    """The snippet scripts and config files that a page shows or links, which a reader saves next to the checkpoint."""
    text = page.read_text(encoding="utf-8")
    names = set(re.findall(r"_snippets/([\w-]+\.(?:py|toml|json|ya?ml))", text))
    return [SNIPPETS / n for n in sorted(names) if (SNIPPETS / n).is_file()]


@pytest.mark.parametrize("page", [p for p in USER_PAGES if commands(p)], ids=name)
def test_console_blocks_run(page: Path, tmp_path: Path) -> None:
    # The stated start is an empty directory with the scripts that the page itself shows or links. The top-level
    # READMEs work on a checkpoint that the reader has, so only they start with one.
    for script in page_scripts(page):
        shutil.copy(script, tmp_path)
    steps = [(c, out) for c, out in commands(page) if not c.startswith(NOT_RUN)]
    if page in READMES:
        shutil.copy(SNIPPETS / "make_checkpoint.py", tmp_path)
        _run("python make_checkpoint.py", tmp_path)
    for command, shown in steps:
        actual = _run(command, tmp_path).splitlines()
        if command.startswith("jabara bench "):
            # A row for zipnn/1 exists only where the optional package is installed, so pages show the other rows.
            actual = [line for line in actual if not line.startswith("zipnn/1 ")]
        assert output_matches(shown, actual), (
            f"{name(page)}: {command!r} printed\n" + "\n".join(actual) + "\nwhich does not match\n" + "\n".join(shown)
        )


@pytest.mark.parametrize(
    "page", [p for p in USER_PAGES[len(READMES) :] if "make_checkpoint.py" in p.read_text(encoding="utf-8")], ids=name
)
def test_a_page_that_uses_the_checkpoint_says_how_to_start(page: Path) -> None:
    # Every example of such a page runs from an empty directory, so the page has to tell the reader to create the
    # checkpoint there: with a link to the script and the command that runs it.
    text = page.read_text(encoding="utf-8")
    assert "empty directory" in text, f"{name(page)} does not name its starting state"
    assert (
        "[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py)"
        in text
        or ("{literalinclude} ../_snippets/make_checkpoint.py" in text)
    )
    assert "python make_checkpoint.py" in [c for c, _ in commands(page)]


def test_page_list_matches_the_toctrees_and_the_files() -> None:
    # A translation mirrors the page list of docs/README.md, so it must name the pages that the site has.
    listed = re.search(r"```text\n(index\.md\n.*?)```", (DOCS / "README.md").read_text(encoding="utf-8"), re.DOTALL)
    assert listed
    pages, folder = ["index"], ""
    for line in listed.group(1).splitlines()[1:]:
        if not line.startswith(" "):
            folder = line
        else:
            pages.append(folder + line.strip().removesuffix(".md"))
    index = (DOCS / "index.md").read_text(encoding="utf-8")
    bodies = re.findall(r"^`{3,}\{toctree\}[^\n]*\n(.*?)^`{3,}", index, re.MULTILINE | re.DOTALL)
    in_toctrees = [e for body in bodies for e in body.splitlines() if e.strip() and not e.startswith(":")]
    on_disk = sorted(
        p.relative_to(DOCS).with_suffix("").as_posix() for p in PAGES if p.name not in ("index.md", "README.md")
    )
    assert sorted(pages[1:]) == on_disk
    assert sorted(in_toctrees) == on_disk


def test_api_page_lists_every_public_module() -> None:
    # Packages only re-export names of their modules, so the modules are what the page must list.
    public = {
        m.name
        for m in pkgutil.walk_packages(jabara.__path__, "jabara.")
        if not m.ispkg and not any(part.startswith("_") for part in m.name.split("."))
    }
    page = (DOCS / "reference" / "api.md").read_text(encoding="utf-8")
    listed = set(re.findall(r"^\.\. automodule:: (\S+)", page, re.MULTILINE))
    assert public - listed == set(), f"docs/reference/api.md does not list {sorted(public - listed)}"


def _lines(page: Path) -> list[str]:
    return [c for c, _ in commands(page)]


@pytest.mark.parametrize("page", USER_PAGES, ids=name)
def test_install_commands_install_jabara_from_pypi(page: Path) -> None:
    # Install commands are not run, so check what they install: jabara by name, with extras it has, or safetensors.
    for line in _lines(page):
        words = shlex.split(line)
        if not any(w in words for w in ("install", "sync", "add")):
            continue
        if line.startswith(("pip install ", "uv pip install ", "uv add ")):
            targets = [w for w in words[2:] if not w.startswith("-")]
            targets = targets[1:] if line.startswith("uv pip") else targets
            assert all(t == "safetensors" or re.fullmatch(r"jabara(\[[a-z,]+\])?", t) for t in targets), line
        for group in re.findall(r"(?:--extra |jabara\[)([a-z,]+)", line):
            for extra in group.split(","):
                assert extra in INSTALL_EXTRAS, f"{name(page)}: unknown extra {extra!r}"


@pytest.mark.parametrize("page", USER_PAGES, ids=name)
def test_pip_install_of_jabara_needs_a_virtual_environment(page: Path) -> None:
    # Without one, pip stops with externally-managed-environment on a managed Python.
    lines = _lines(page)
    for i, line in enumerate(lines):
        if line.startswith("pip install ") and re.search(r"\s\"?jabara", line):
            assert "python -m venv .venv" in lines[:i], line
            assert "source .venv/bin/activate" in lines[:i], line
        if line.startswith("uv sync "):
            assert "cd jabara" in lines[:i], line


def built_pages() -> set[str]:
    """The paths below SITE_DOCS of the pages that the English and the Japanese Sphinx builds write."""
    ja = DOCS / "ja"
    english = {p.relative_to(DOCS).with_suffix(".html").as_posix() for p in PAGES if p != DOCS / "README.md"}
    japanese = {
        "ja/" + p.relative_to(ja).with_suffix(".html").as_posix()
        for p in ja.rglob("*.md")
        if p != ja / "README.md" and not p.relative_to(ja).parts[0].startswith("_")
    }
    return english | japanese | {"", "ja/"}


@pytest.mark.parametrize("readme", READMES, ids=name)
def test_readme_links_name_files_and_built_pages(readme: Path) -> None:
    text = re.sub(FENCE, "", readme.read_text(encoding="utf-8"))
    # The header is HTML, so its links and images are attributes, not Markdown links.
    targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'\b(?:href|src)="([^"]+)"', text)
    assert any(t.startswith(SITE_DOCS) for t in targets)
    pages = built_pages()
    for target in targets:
        if target.startswith("#"):
            continue
        path = target.split("#")[0]
        if path.startswith(SITE_DOCS):
            page = path.removeprefix(SITE_DOCS)
            assert page in pages, f"{readme.name} links to {target}, which is not a page of the documentation"
            continue
        if path.startswith(("http://", "https://")):
            continue
        assert (ROOT / path).is_file(), f"{readme.name} links to {target}, which does not exist"
        assert not path.startswith("docs/_"), target


def test_github_readers_can_reach_the_tutorial_script() -> None:
    # GitHub shows a literalinclude as directive text, so the tutorial also links the script it includes.
    text = (DOCS / "getting-started" / "tutorial.md").read_text(encoding="utf-8")
    link = re.search(
        r"\]\(https://github\.com/iamtatsuki05/jabara/blob/main/(docs/_snippets/make_checkpoint\.py)\)", text
    )
    assert link, "tutorial.md does not link make_checkpoint.py"
    assert (ROOT / link.group(1)).is_file()


@pytest.mark.parametrize("readme", READMES, ids=name)
def test_readme_gives_the_site_build_command(readme: Path) -> None:
    assert "sphinx-build -W --keep-going -b html docs docs/_build/html" in readme.read_text(encoding="utf-8")


def test_build_commands_run_in_ci() -> None:
    # docs/README.md shows how to build the site; the CI job `docs` runs exactly those lines.
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    shown = [c for c, _ in commands(DOCS / "README.md")]
    assert shown
    for command in shown:
        assert f"run: {command}\n" in workflow, f"docs/README.md shows {command!r}, which the docs job does not run"


@pytest.mark.parametrize("readme", READMES, ids=name)
def test_readme_python_runs(readme: Path, tmp_path: Path) -> None:
    code = [body for lang, body in blocks(readme) if lang == "python"]
    assert code
    for source in code:
        result = subprocess.run(
            [sys.executable, "-c", source], cwd=tmp_path, capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("readme", READMES, ids=name)
def test_readme_codec_table_matches_the_registry(readme: Path) -> None:
    # The table is in the README's language: lossless or lossy, and whether the codec needs a base.
    lossless, lossy, yes, no = {
        "README.md": ("lossless", "lossy", "yes", "no"),
        "README_JA.md": ("可逆", "非可逆", "はい", "いいえ"),
    }[readme.name]
    table = re.compile(rf"^\| `([^`]+)` \| ({lossless}|{lossy}) \| ({yes}|{no}) \|$", re.MULTILINE)
    rows = table.findall(readme.read_text(encoding="utf-8"))
    expected = [
        (i, lossless if get_codec(i).lossless else lossy, yes if get_codec(i).needs_ref else no) for i in BUILT_IN
    ]
    assert rows == expected
