from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

from jabara import __version__

REPO = Path(__file__).resolve().parents[1]


def test_wheel_holds_only_the_library_and_its_manual_pages(tmp_path: Path) -> None:
    uv = shutil.which("uv")
    assert uv is not None, "building the wheel needs uv on PATH"
    subprocess.run([uv, "build", "--wheel", "--quiet", "--out-dir", str(tmp_path), str(REPO)], check=True)
    (wheel,) = tmp_path.glob("*.whl")
    names = zipfile.ZipFile(wheel).namelist()
    data = f"jabara-{__version__}.data"
    assert {name.split("/")[0] for name in names} == {"jabara", f"jabara-{__version__}.dist-info", data}
    # The data directory holds the manual pages and nothing else; they install under <environment>/share/man/man1.
    pages = sorted(p.name for p in (REPO / "docs" / "man" / "man1").glob("*.1"))
    assert pages
    assert sorted(n for n in names if n.startswith(data)) == [f"{data}/data/share/man/man1/{p}" for p in pages]
