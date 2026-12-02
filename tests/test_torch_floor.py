"""Every torch that `pyproject.toml` lets an install pick has the fix for CVE-2026-24747 (GHSA-63cw-57p8-fm3p), and so
for CVE-2025-32434 (GHSA-53q9-r3pm-6pq6): up to 2.9.1, `torch.load(weights_only=True)` can run code that the file
holds, and Jabara calls it on every torch file it compresses and on the restored file of a torch-zip archive."""

from __future__ import annotations

import sys
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

FIXED = Version("2.10")


def _torch_requirements() -> list[Requirement]:
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    lists = [*project["project"]["optional-dependencies"].values(), *project["dependency-groups"].values()]
    found = [Requirement(r) for group in lists for r in group if isinstance(r, str)]
    return [r for r in found if r.name == "torch"]


def test_every_declared_torch_has_the_weights_only_fix() -> None:
    requirements = _torch_requirements()
    assert len(requirements) >= 4  # the torch, hf and lightning extras and the dev group
    for r in requirements:
        floors = [Version(s.version) for s in r.specifier if s.operator in {">=", "==", "~=", "==="}]
        assert floors, f"{r} sets no lower bound"
        assert max(floors) >= FIXED, f"{r} allows a torch before {FIXED}"
