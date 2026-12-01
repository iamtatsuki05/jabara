from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.scripts import load_script

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "changelog.py"

HEAD = "# Changelog\n\nNotes.\n\n## [Unreleased]\n\n"
TAIL = "## [0.1.0] - 2026-11-30\n\nFirst release.\n\n[0.1.0]: https://github.com/o/r/releases/tag/v0.1.0\n"
CHANGELOG = f"{HEAD}### Fixed\n\n- Old fix.\n\n{TAIL}"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository with the script, a changelog with one bullet under "## [Unreleased]", and no fragment."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(SCRIPT, tmp_path / "scripts" / "changelog.py")
    (tmp_path / "changelog.d").mkdir()
    (tmp_path / "changelog.d" / "README.md").write_text("# Fragments\n", encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text(CHANGELOG, encoding="utf-8")
    return tmp_path


def run(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    script = repo / "scripts" / "changelog.py"
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, check=False)


def add(repo: Path, name: str, text: str | bytes) -> None:
    (repo / "changelog.d" / name).write_bytes(text if isinstance(text, bytes) else text.encode())


def tree(repo: Path) -> dict[str, bytes]:
    return {str(p.relative_to(repo)): p.read_bytes() for p in repo.rglob("*") if p.is_file()}


def test_fold_orders_sections_and_fragments_and_keeps_existing_bullets_first(repo: Path) -> None:
    add(repo, "b-second.md", "### Fixed\n\n- B fix.\n\n### Added\n\n- B add.\n")
    add(repo, "a-first.md", "### Security\n\n- A security.\n\n### Fixed\n\n- A fix one.\n- A fix two.\n")
    add(repo, "c-third.md", "### Changed\n\n- C change.\n")

    result = run(repo)

    assert result.returncode == 0, result.stderr
    assert result.stdout == "folded into CHANGELOG.md: a-first.md, b-second.md, c-third.md\n"
    assert (repo / "CHANGELOG.md").read_text(encoding="utf-8") == (
        f"{HEAD}"
        "### Added\n\n- B add.\n\n"
        "### Changed\n\n- C change.\n\n"
        "### Fixed\n\n- Old fix.\n- A fix one.\n- A fix two.\n- B fix.\n\n"
        "### Security\n\n- A security.\n\n"
        f"{TAIL}"
    )
    assert sorted(p.name for p in (repo / "changelog.d").iterdir()) == ["README.md"]


def test_fold_creates_unreleased_above_the_newest_version_when_it_is_missing(repo: Path) -> None:
    (repo / "CHANGELOG.md").write_text(f"# Changelog\n\nNotes.\n\n{TAIL}", encoding="utf-8")
    add(repo, "a.md", "### Added\n\n- A add.\n")

    assert run(repo).returncode == 0
    assert (repo / "CHANGELOG.md").read_text(encoding="utf-8") == f"{HEAD}### Added\n\n- A add.\n\n{TAIL}"


def test_without_fragments_nothing_changes(repo: Path) -> None:
    # Headings out of the canonical order would be reordered by a fold; with nothing to fold they stay.
    unordered = f"{HEAD}### Fixed\n\n- Old fix.\n\n### Added\n\n- Old add.\n\n{TAIL}"
    (repo / "CHANGELOG.md").write_text(unordered, encoding="utf-8")
    before = tree(repo)

    fold = run(repo)

    assert (fold.returncode, fold.stdout) == (0, "changelog.d/ holds no fragment\n")
    assert tree(repo) == before


def test_fold_twice_is_fold_once(repo: Path) -> None:
    add(repo, "a.md", "### Added\n\n- A add.\n")
    assert run(repo).returncode == 0
    once = tree(repo)

    assert run(repo).returncode == 0
    assert tree(repo) == once


def test_folding_in_two_rounds_equals_folding_at_once(repo: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    at_once = tmp_path_factory.mktemp("at-once")
    shutil.copytree(repo, at_once, dirs_exist_ok=True)
    first, second = ("a.md", "### Added\n\n- A add.\n"), ("b.md", "### Added\n\n- B add.\n\n### Fixed\n\n- B fix.\n")
    add(at_once, *first)
    add(at_once, *second)
    assert run(at_once).returncode == 0

    add(repo, *first)
    assert run(repo).returncode == 0
    add(repo, *second)
    assert run(repo).returncode == 0

    assert tree(repo) == tree(at_once)


def test_empty_heading_under_unreleased_is_dropped(repo: Path) -> None:
    (repo / "CHANGELOG.md").write_text(f"{HEAD}### Added\n\n### Fixed\n\n- Old fix.\n\n{TAIL}", encoding="utf-8")
    add(repo, "a.md", "### Fixed\n\n- A fix.\n")

    assert run(repo).returncode == 0
    assert (repo / "CHANGELOG.md").read_text(encoding="utf-8") == f"{HEAD}### Fixed\n\n- Old fix.\n- A fix.\n\n{TAIL}"


RELEASED = f"# Changelog\n\nNotes.\n\n## [0.2.0] - 2026-12-05\n\n### Fixed\n\n- Old fix.\n\n{TAIL}"


@pytest.mark.parametrize("unreleased", ["", "## [Unreleased]\n\n"])
def test_check_passes_on_a_commit_ready_for_release(repo: Path, unreleased: str) -> None:
    (repo / "CHANGELOG.md").write_text(RELEASED.replace("## [0.2.0]", f"{unreleased}## [0.2.0]"), encoding="utf-8")

    result = run(repo, "--check")

    assert result.returncode == 0, result.stderr


def test_check_fails_while_a_fragment_waits_and_changes_nothing(repo: Path) -> None:
    (repo / "CHANGELOG.md").write_text(RELEASED, encoding="utf-8")
    add(repo, "b.md", "### Added\n\n- B add.\n")
    add(repo, "a.md", "### Fixed\n\n- A fix.\n")
    before = tree(repo)

    result = run(repo, "--check")

    assert result.returncode == 1
    assert "changelog.d/ holds fragments: a.md, b.md." in result.stderr
    assert tree(repo) == before


def test_check_fails_when_a_fold_after_the_rename_leaves_notes_under_unreleased(repo: Path) -> None:
    # The release pull request folds and renames "## [Unreleased]" to its version; then a fragment arrives from main
    # and a second fold puts it under a new "## [Unreleased]", which the release notes of the version do not read.
    (repo / "CHANGELOG.md").write_text(RELEASED, encoding="utf-8")
    add(repo, "late.md", "### Fixed\n\n- Late fix.\n")
    assert run(repo).returncode == 0

    result = run(repo, "--check")

    assert result.returncode == 1
    assert "CHANGELOG.md has notes under '## [Unreleased]'; move them into the section" in result.stderr


def test_unknown_heading_under_unreleased_stops_and_writes_nothing(repo: Path) -> None:
    (repo / "CHANGELOG.md").write_text(f"{HEAD}### Notes\n\n- Old note.\n\n{TAIL}", encoding="utf-8")
    add(repo, "a.md", "### Added\n\n- A add.\n")
    before = tree(repo)

    result = run(repo)

    assert result.returncode == 1
    assert result.stderr.startswith("CHANGELOG.md: '### Notes' under '## [Unreleased]'")
    assert tree(repo) == before


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("", "bad.md:1: the file is empty"),
        ("### Fixed\n\n- A fix.", "bad.md:3: the file does not end with a newline"),
        ("### Fixed\n\n- A fix.\n\n", "bad.md:4: the file ends with a blank line"),
        ("# Changes\n\n### Fixed\n\n- A fix.\n", "bad.md:1: expected a heading"),
        ("## Fixed\n\n- A fix.\n", "bad.md:1: expected a heading"),
        ("### Fixes\n\n- A fix.\n", "bad.md:1: expected a heading"),
        ("### Fixed\n- A fix.\n", "bad.md:2: expected a blank line after '### Fixed'"),
        ("### Fixed\n\nA fix.\n", "bad.md:3: expected a '- ' bullet of one line"),
        ("### Fixed\n\n- A fix. \n", "bad.md:3: expected a '- ' bullet of one line"),
        (b"### Fixed\n\n- \xe9\n", "bad.md:1: the file is not UTF-8"),
        ("### Fixed\n\n- A fix\n  that wraps.\n", "bad.md:4: expected a '- ' bullet of one line or a blank line"),
        ("### Fixed\n\n- A fix.\n  - A sub-bullet.\n", "bad.md:4: expected a '- ' bullet of one line or a blank line"),
        ("### Fixed\n\n- A fix.\n\n\n### Added\n\n- A.\n", "bad.md:5: expected a heading"),
        ("### Fixed\n\n- A fix.\n\n### Fixed\n\n- B fix.\n", "bad.md:5: '### Fixed' appears twice"),
        ("### Fixed\n\n- A fix.\n\n### Added\n", "bad.md:5: '### Added' has no bullets"),
    ],
)
def test_malformed_fragment_stops_with_file_and_line_and_writes_nothing(
    repo: Path, text: str | bytes, error: str
) -> None:
    add(repo, "a-good.md", "### Added\n\n- A add.\n")
    add(repo, "bad.md", text)
    before = tree(repo)

    result = run(repo)

    assert result.returncode == 1
    assert result.stderr.startswith(f"changelog.d/{error}")
    assert tree(repo) == before


def test_every_fragment_in_the_tree_has_the_form() -> None:
    # A malformed fragment fails the pull request that adds it, not the release that folds it.
    changelog = load_script(SCRIPT)
    entries = sorted(p.name for p in (ROOT / "changelog.d").iterdir())
    assert "README.md" in entries
    assert all(name.endswith(".md") for name in entries), f"changelog.d/ holds files that are not <slug>.md: {entries}"
    for path in changelog.fragments(ROOT):
        assert changelog.read_fragment(path)
