"""The operating systems that `pyproject.toml` names are the ones whose tests gate a merge (`test-core` in
`.github/workflows/tests.yml`, which `ci-ok` requires), so a platform is claimed only while its job can fail a pull
request."""

from __future__ import annotations

import re
import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).parents[1]
CLASSIFIER = {"ubuntu": "Operating System :: POSIX :: Linux", "macos": "Operating System :: MacOS"}
CLASSIFIER["windows"] = "Operating System :: Microsoft :: Windows"


def test_the_classified_operating_systems_are_the_gated_ones() -> None:
    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    job = workflow.split("\n  test-core:\n", 1)[1].split("\n  # ", 1)[0]
    assert "continue-on-error" not in job  # every entry fails ci-ok when it fails
    # The step that runs the tests runs on every entry: an `if` on it would let a platform pass without its tests.
    step = job.split("- name: Run tests\n", 1)[1].split("\n      - name:", 1)[0]
    assert "run: uv run --no-sync tox -e py" in step
    assert not re.search(r"^\s+if:", step, re.MULTILINE)
    tested = {CLASSIFIER[os] for os in re.findall(r"\bos: (\w+)-latest\b", job)}
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    claimed = {c for c in project["classifiers"] if c.startswith("Operating System ::")}
    assert claimed == tested
