import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
# Built from parts so that this file does not match itself.
MARKERS = tuple(char * 7 for char in "<>")


def test_no_tracked_file_holds_a_merge_conflict_marker() -> None:
    listing = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=False)
    if listing.returncode != 0:
        pytest.skip("not a git checkout")
    found = []
    for name in listing.stdout.decode().split("\0"):
        path = ROOT / name
        if not name or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        found += [
            f"{name}:{number}"
            for number, line in enumerate(text.splitlines(), 1)
            if line.startswith(MARKERS) and line[7:8] in ("", " ")
        ]
    assert not found, f"merge conflict markers: {found}"
