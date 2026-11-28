"""scripts/integrations/check_upstream.py, offline: every script matches its upstream file, and an edit fails."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

INTEGRATIONS = Path(__file__).parents[2] / "scripts" / "integrations"
SCRIPTS = [entry["script"] for entry in json.loads((INTEGRATIONS / "upstream.json").read_text())["scripts"]]


def check(manifest: Path) -> subprocess.CompletedProcess[str]:
    checker = INTEGRATIONS / "check_upstream.py"
    return subprocess.run(
        [sys.executable, str(checker), f"--manifest={manifest}"],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_every_script_matches_its_upstream_file() -> None:
    result = check(INTEGRATIONS / "upstream.json")
    assert result.returncode == 0, result.stderr
    assert sorted(
        line.split()[1].rstrip(":") for line in result.stdout.splitlines() if line.startswith("ok ")
    ) == sorted(SCRIPTS)


@pytest.mark.parametrize("script", SCRIPTS)
def test_an_edit_outside_a_jabara_block_fails(tmp_path: Path, script: str) -> None:
    manifest = json.loads((INTEGRATIONS / "upstream.json").read_text())
    manifest["scripts"] = [entry for entry in manifest["scripts"] if entry["script"] == script]
    (tmp_path / "upstream.json").write_text(json.dumps(manifest))
    copy = tmp_path / script
    copy.parent.mkdir(parents=True)
    lines = (INTEGRATIONS / script).read_text().splitlines(keepends=True)
    inside, outside = False, []
    for i, line in enumerate(lines):
        if line.lstrip().startswith(("# >>> jabara", "# <<< jabara")):
            inside = line.lstrip().startswith("# >>>")
        elif not inside and line.strip():
            outside.append(i)
    edited = outside[len(outside) // 2]
    lines[edited] = lines[edited].rstrip("\n") + "  # edited\n"
    copy.write_text("".join(lines))

    result = check(tmp_path / "upstream.json")
    assert result.returncode == 1
    assert f"FAIL {script}: restored file does not have the recorded sha256" in result.stderr


def check_one(tmp_path: Path, script: bytes, upstream: bytes) -> subprocess.CompletedProcess[str]:
    """Check `script` against a manifest that records the hash of `upstream`."""
    entry = {"script": "s.py", "repository": "o/r", "path": "s.py", "tag": "v1", "commit": "0" * 40}
    entry["sha256"] = hashlib.sha256(upstream).hexdigest()
    (tmp_path / "upstream.json").write_text(json.dumps({"scripts": [entry]}))
    (tmp_path / "s.py").write_bytes(script)
    return check(tmp_path / "upstream.json")


@pytest.mark.parametrize(
    ("script", "problem"),
    [
        (
            b"a\n# >>> jabara: x\n# >>> jabara: y\n# <<< jabara\n",
            "line 3: block opened inside the block opened at line 2",
        ),
        (b"a\n# >>> jabara: x\nb\n", "line 2: block is never closed"),
        (b"a\n# <<< jabara\n", "line 2: '# <<< jabara' without an open block"),
        (b"a\n# >>> jabara\n# <<< jabara\n", "line 2: a block opens with '# >>> jabara: <what this block does>'"),
    ],
)
def test_a_malformed_block_fails(tmp_path: Path, script: bytes, problem: str) -> None:
    result = check_one(tmp_path, script, b"a\n")
    assert result.returncode == 1
    assert f"FAIL s.py: {problem}" in result.stderr


def test_a_changed_line_ending_fails(tmp_path: Path) -> None:
    assert check_one(tmp_path, b"a\n# >>> jabara: x\n# <<< jabara\nb\n", b"a\nb\n").returncode == 0
    result = check_one(tmp_path, b"a\r\n# >>> jabara: x\n# <<< jabara\nb\n", b"a\nb\n")
    assert result.returncode == 1
    assert "FAIL s.py: restored file does not have the recorded sha256" in result.stderr


def entry_json(tmp_path: Path, **fields: object) -> subprocess.CompletedProcess[str]:
    entry = {"script": "s.py", "repository": "o/r", "path": "s.py", "commit": "0" * 40, **fields}
    entry["sha256"] = hashlib.sha256(b"a\n").hexdigest()
    (tmp_path / "upstream.json").write_text(json.dumps({"scripts": [entry]}))
    (tmp_path / "s.py").write_bytes(b"a\n# >>> jabara: x\n# <<< jabara\n")
    return check(tmp_path / "upstream.json")


def test_an_entry_whose_repository_has_no_tags_says_so_with_a_null_tag(tmp_path: Path) -> None:
    result = entry_json(tmp_path, tag=None)
    assert result.returncode == 0, result.stderr
    assert f"ok s.py: o/r@{'0' * 12}:s.py plus 1 jabara blocks" in result.stdout


@pytest.mark.parametrize("fields", [{}, {"tag": ""}])
def test_an_entry_that_omits_its_tag_or_leaves_it_empty_is_rejected(tmp_path: Path, fields: dict[str, str]) -> None:
    result = entry_json(tmp_path, **fields)
    assert result.returncode != 0
    assert "tag" in result.stderr


def test_a_string_literal_that_spans_two_blocks_fails(tmp_path: Path) -> None:
    # Each block is fenced on its own lines, yet the string turns the upstream line between them into text.
    script = b'a\n# >>> jabara: x\ns = """\n# <<< jabara\nupstream()\n# >>> jabara: y\n"""\n# <<< jabara\nb\n'
    result = check_one(tmp_path, script, b"a\nupstream()\nb\n")
    assert result.returncode == 1
    assert "FAIL s.py: line 4: a fence line inside a multi-line string literal" in result.stderr


def test_an_f_string_that_spans_two_blocks_fails(tmp_path: Path) -> None:
    # Python 3.12 and later tokenize an f-string as FSTRING_START, FSTRING_MIDDLE, and FSTRING_END, not as one STRING.
    script = b'a\n# >>> jabara: x\ns = f"""\n# <<< jabara\nupstream()\n# >>> jabara: y\n"""\n# <<< jabara\nb\n'
    result = check_one(tmp_path, script, b"a\nupstream()\nb\n")
    assert result.returncode == 1
    assert "FAIL s.py: line 4: a fence line inside a multi-line string literal" in result.stderr


def test_a_fence_inside_a_nested_f_string_fails(tmp_path: Path) -> None:
    script = b"a\n# >>> jabara: x\ns = f\"\"\"{f'''\n# <<< jabara\nupstream()\n# >>> jabara: y\n'''}\"\"\"\n# <<< jabara\nb\n"
    result = check_one(tmp_path, script, b"a\nupstream()\nb\n")
    assert result.returncode == 1
    assert "FAIL s.py: line 4: a fence line inside a multi-line string literal" in result.stderr
