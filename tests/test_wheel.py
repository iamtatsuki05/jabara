from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

from jabara import __version__

REPO = Path(__file__).resolve().parents[1]


def test_wheel_holds_only_the_library(tmp_path: Path) -> None:
    uv = shutil.which("uv")
    assert uv is not None, "building the wheel needs uv on PATH"
    subprocess.run([uv, "build", "--wheel", "--quiet", "--out-dir", str(tmp_path), str(REPO)], check=True)
    (wheel,) = tmp_path.glob("*.whl")
    tops = {name.split("/")[0] for name in zipfile.ZipFile(wheel).namelist()}
    assert tops == {"jabara", f"jabara-{__version__}.dist-info"}
