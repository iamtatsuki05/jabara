"""Write the manual pages of the `jabara` command into docs/man/man1/, from the same pages as its help.

The wheel installs docs/man/man1/ as share/man/man1 (pyproject.toml, `shared-data`), so `man jabara` works once the
environment's bin directory is on PATH. The pages are committed rather than built with the wheel: building them runs
the package, and the isolated build environment does not have its dependencies.

    uv run python scripts/gen_man_pages.py          # write the pages that changed
    uv run python scripts/gen_man_pages.py --check  # exit 1 when a committed page is stale

tests/jabara/test_man.py runs the same check.
"""

from __future__ import annotations

import sys
from pathlib import Path

from jabara import _man
from jabara.cli import COMMANDS, _page

MAN1 = Path(__file__).resolve().parents[1] / "docs" / "man" / "man1"


def pages() -> dict[str, str]:
    """The roff source of every page, keyed by its file name: `jabara.1`, then one per command."""
    found = [_page(None), *(_page(name) for name in COMMANDS)]
    return {f"{_man.name(page)}.1": _man.roff(page) for page in found}


def stale() -> list[str]:
    """The pages whose committed file differs from what the code produces now, and stray files in docs/man/man1/."""
    want = pages()
    have = {p.name for p in MAN1.glob("*")} if MAN1.is_dir() else set()
    differ = [n for n, text in want.items() if not (MAN1 / n).is_file() or (MAN1 / n).read_text("utf-8") != text]
    return sorted(differ + sorted(have - set(want)))


def write() -> list[str]:
    """Write the pages that changed, delete stray files, and return the names of both."""
    MAN1.mkdir(parents=True, exist_ok=True)
    changed = stale()
    want = pages()
    for name in changed:
        if name in want:
            (MAN1 / name).write_text(want[name], encoding="utf-8")
        else:
            (MAN1 / name).unlink()
    return changed


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        names = stale()
        for name in names:
            sys.stderr.write(f"stale: docs/man/man1/{name}; run python scripts/gen_man_pages.py\n")
        raise SystemExit(1 if names else 0)
    for name in write():
        sys.stdout.write(f"updated docs/man/man1/{name}\n")
