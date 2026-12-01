"""Fold the changelog fragments of changelog.d/ into the "## [Unreleased]" section of CHANGELOG.md.

A pull request adds one fragment instead of editing CHANGELOG.md, so pull requests do not conflict there
(changelog.d/README.md gives the form). A release folds them and deletes them (docs/README.md, "Releasing"):

    python3 scripts/changelog.py            # fold every fragment, then delete them
    python3 scripts/changelog.py --check    # exit 1 unless the commit can be released
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Literal, NoReturn

ROOT = Path(__file__).resolve().parents[1]
# The order in which the sections of a version appear in CHANGELOG.md.
SECTIONS = ("Added", "Changed", "Deprecated", "Removed", "Fixed", "Security")
UNRELEASED = re.compile(r"^## \[Unreleased\][^\n]*\n(.*?)(?=^## \[|^\[[^\]]+\]: |\Z)", re.MULTILINE | re.DOTALL)


def fragments(root: Path) -> list[Path]:
    """The fragments, in the order of their file names, which does not depend on the machine."""
    return sorted((p for p in (root / "changelog.d").glob("*.md") if p.name != "README.md"), key=lambda p: p.name)


def read_fragment(path: Path) -> dict[str, list[str]]:
    """The bullets under each heading of one fragment. Exits with `changelog.d/<name>:<line>: <reason>` when the
    file breaks the form."""

    def fail(number: int, reason: str) -> NoReturn:
        raise SystemExit(f"{path.parent.name}/{path.name}:{number}: {reason}")

    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        fail(1, "the file is not UTF-8")
    if not text:
        fail(1, "the file is empty")
    if not text.endswith("\n"):
        fail(text.count("\n") + 1, "the file does not end with a newline")
    sections: dict[str, list[str]] = {}
    heading = ""
    expect: Literal["heading", "blank", "first bullet", "bullet or blank"] = "heading"
    for number, line in enumerate(text[:-1].split("\n"), 1):
        if expect == "heading":
            heading = line.removeprefix("### ")
            if not line.startswith("### ") or heading not in SECTIONS:
                fail(number, f"expected a heading, one of {', '.join(f'### {s}' for s in SECTIONS)}")
            if heading in sections:
                fail(number, f"'### {heading}' appears twice")
            sections[heading] = []
            expect = "blank"
        elif expect == "blank":
            if line:
                fail(number, f"expected a blank line after '### {heading}'")
            expect = "first bullet"
        elif re.fullmatch(r"- \S(.*\S)?", line):
            sections[heading].append(line)
            expect = "bullet or blank"
        elif expect == "bullet or blank" and not line:
            expect = "heading"
        else:
            fail(
                number, "expected a '- ' bullet of one line" + (" or a blank line" if expect != "first bullet" else "")
            )
    if expect != "bullet or blank":
        fail(number, "the file ends with a blank line" if expect == "heading" else f"'### {heading}' has no bullets")
    return sections


def merge(changelog: str, folded: dict[str, list[str]]) -> str:
    """`changelog` with the bullets of `folded` after those already under each heading of "## [Unreleased]", the
    headings in the order of SECTIONS. A missing "## [Unreleased]" is created above the newest version."""
    match = UNRELEASED.search(changelog)
    if match is None:
        newest = re.search(r"^## \[", changelog, re.MULTILINE)
        if newest is None:
            raise SystemExit("CHANGELOG.md has no '## [' section to put '## [Unreleased]' above")
        changelog = f"{changelog[: newest.start()]}## [Unreleased]\n\n{changelog[newest.start() :]}"
        match = UNRELEASED.search(changelog)
        assert match is not None
    preamble, *parts = re.split(r"^### ([^\n]*)\n", match.group(1), flags=re.MULTILINE)
    existing: dict[str, list[str]] = {}
    for heading, body in zip(parts[::2], parts[1::2], strict=True):
        if heading not in SECTIONS:
            raise SystemExit(
                f"CHANGELOG.md: '### {heading}' under '## [Unreleased]' is not one of {', '.join(SECTIONS)}"
            )
        if body.strip():
            existing.setdefault(heading, []).append(body.strip("\n"))
    blocks = [preamble.strip("\n")] if preamble.strip() else []
    for heading in SECTIONS:
        lines = existing.get(heading, []) + folded.get(heading, [])
        if lines:
            blocks.append(f"### {heading}\n\n" + "\n".join(lines))
    end = "\n\n" if match.end(1) < len(changelog) else "\n"
    return changelog[: match.start(1)] + "\n" + "\n\n".join(blocks) + end + changelog[match.end(1) :]


def fold(root: Path) -> list[Path]:
    """Fold every fragment into CHANGELOG.md and delete them; return the fragments folded. Every fragment is read
    before anything is written, so a malformed one leaves the tree as it was."""
    paths = fragments(root)
    if not paths:
        return []
    folded: dict[str, list[str]] = {}
    for path in paths:
        for heading, bullets in read_fragment(path).items():
            folded.setdefault(heading, []).extend(bullets)
    changelog = root / "CHANGELOG.md"
    changelog.write_text(merge(changelog.read_text(encoding="utf-8"), folded), encoding="utf-8")
    for path in paths:
        path.unlink()
    return paths


def release_problems(root: Path) -> list[str]:
    """Why the notes of the version being released would miss a change, if they would: a fragment not folded, or
    notes under "## [Unreleased]", which the release notes do not read."""
    problems = []
    if waiting := fragments(root):
        problems.append(
            f"changelog.d/ holds fragments: {', '.join(p.name for p in waiting)}. Run python3 scripts/changelog.py "
            "and move what it puts under '## [Unreleased]' into the section of the version being released."
        )
    match = UNRELEASED.search((root / "CHANGELOG.md").read_text(encoding="utf-8"))
    if match and match.group(1).strip():
        problems.append(
            "CHANGELOG.md has notes under '## [Unreleased]'; move them into the section of the version being released."
        )
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--check",
        action="store_true",
        help="change nothing; exit 1 while a fragment waits or '## [Unreleased]' holds notes (for a release)",
    )
    args = parser.parse_args()

    if args.check:
        if problems := release_problems(ROOT):
            raise SystemExit("\n".join(problems))
        return
    folded = fold(ROOT)
    names = ", ".join(p.name for p in folded)
    sys.stdout.write(f"folded into CHANGELOG.md: {names}\n" if folded else "changelog.d/ holds no fragment\n")


if __name__ == "__main__":
    main()
