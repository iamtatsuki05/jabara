from __future__ import annotations

import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest

from jabara import __version__

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dist(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The sdist and the wheel, built as a release builds them: the wheel from the sdist."""
    uv = shutil.which("uv")
    assert uv is not None, "building the distributions needs uv on PATH"
    out = tmp_path_factory.mktemp("dist")
    subprocess.run([uv, "build", "--no-sources", "--quiet", "--out-dir", str(out), str(REPO)], check=True)
    return out


def test_wheel_holds_only_the_library_and_its_manual_pages(dist: Path) -> None:
    (wheel,) = dist.glob("*.whl")
    names = zipfile.ZipFile(wheel).namelist()
    data = f"jabara-{__version__}.data"
    assert {name.split("/")[0] for name in names} == {"jabara", f"jabara-{__version__}.dist-info", data}
    # The data directory holds the manual pages and nothing else; they install under <environment>/share/man/man1.
    pages = sorted(p.name for p in (REPO / "docs" / "man" / "man1").glob("*.1"))
    assert pages
    assert sorted(n for n in names if n.startswith(data)) == [f"{data}/data/share/man/man1/{p}" for p in pages]


def test_sdist_holds_only_the_library_its_manual_pages_and_the_package_files(dist: Path) -> None:
    (sdist,) = dist.glob("*.tar.gz")
    root = f"jabara-{__version__}/"
    with tarfile.open(sdist) as tar:
        names = [m.name for m in tar.getmembers() if m.isfile()]
    assert all(n.startswith(root) for n in names)
    files = {n.removeprefix(root) for n in names}
    top = {f for f in files if "/" not in f}
    assert top == {"PKG-INFO", "pyproject.toml", "README.md", "CHANGELOG.md", "LICENSE", ".gitignore"}
    nested = files - top
    assert all(f.startswith(("src/jabara/", "docs/man/man1/")) for f in nested), sorted(nested)
    assert "src/jabara/__init__.py" in nested
