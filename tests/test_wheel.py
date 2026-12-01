from __future__ import annotations

import re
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


def test_long_description_names_every_link_and_image_by_its_full_address(dist: Path) -> None:
    # PyPI shows README.md outside the repository, where a relative address resolves to nothing.
    (wheel,) = dist.glob("*.whl")
    metadata = zipfile.ZipFile(wheel).read(f"jabara-{__version__}.dist-info/METADATA").decode("utf-8")
    description = metadata.split("\n\n", 1)[1]
    relative = re.findall(r'\]\((?!https?://|#)[^)]+\)|\b(?:href|src)="(?!https?://|#)[^"]+"', description)
    assert not relative, relative
    tag = f"iamtatsuki05/jabara/v{__version__}"
    assert f'src="https://raw.githubusercontent.com/{tag}/docs/assets/readme-demo.png"' in description
    assert f'href="https://github.com/iamtatsuki05/jabara/blob/v{__version__}/README_JA.md"' in description
