"""scripts/integrations/check_upstream.py, offline: every script matches its upstream file, and an edit fails."""

from __future__ import annotations

import json
import shutil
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
    shutil.copy(INTEGRATIONS / "upstream.json", tmp_path)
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
