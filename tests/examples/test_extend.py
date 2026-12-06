"""The extension examples on the project page run as written: each defines something and round-trips it."""

from __future__ import annotations

import ast
import os
import re
import runpy
from collections.abc import Callable
from pathlib import Path

import pytest

import jabara.container
from jabara.container import ArchiveInfo
from jabara.files import SUFFIX

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "extend"


@pytest.mark.parametrize("name", ["custom_codec", "codec_with_params", "custom_assigner", "custom_schema"])
def test_example_runs(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    written: list[Path] = []
    write_archive: Callable[..., ArchiveInfo] = jabara.container.write_archive

    def recording(path: str | os.PathLike[str], *args: object, **kwargs: object) -> ArchiveInfo:
        written.append(Path(path))
        return write_archive(path, *args, **kwargs)

    monkeypatch.setattr(jabara.container, "write_archive", recording)

    runpy.run_path(str(EXAMPLES / f"{name}.py"), run_name="__main__")
    # The convention is `<name>.jbr`; the pages show these files as they are.
    assert written
    assert all(p.suffix == SUFFIX for p in written)


def _definition_lines(path: Path, name: str) -> int:
    """Non-blank lines of the top-level class, function, or assignment `name`, decorators included."""
    source = path.read_text().splitlines()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            found = node.name == name
        else:
            found = isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets
            )
        if found:
            start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
            assert node.end_lineno is not None
            return sum(1 for line in source[start - 1 : node.end_lineno] if line.strip())
    raise AssertionError(f"{path.name} defines no top-level {name}")


def test_recorded_line_counts_match_the_files() -> None:
    """examples/extend/README.md is the one record of how many lines each extension takes."""
    readme = (EXAMPLES / "README.md").read_text()
    table = readme.split("<!-- extension-lines -->")[1].split("<!-- /extension-lines -->")[0]
    recorded = {
        m[1]: (re.findall(r"`(\w+)`", m[2]), int(m[3]))
        for m in re.finditer(r"^\| `(\w+\.py)` \| (.+?) \| (\d+) \|$", table, re.MULTILINE)
    }
    assert sorted(recorded) == sorted(
        f"{n}.py" for n in ["custom_codec", "codec_with_params", "custom_assigner", "custom_schema"]
    )
    for file, (names, count) in recorded.items():
        actual = sum(_definition_lines(EXAMPLES / file, n) for n in names)
        assert actual == count, (
            f"{file}: {names} take {actual} non-blank lines, examples/extend/README.md says {count}"
        )


def test_the_format_line_count_on_the_how_to_page_is_the_code() -> None:
    """docs/how-to/extend.md shows the built-in NumPy format as the whole of one entry and says how long it is."""
    page = (EXAMPLES.parents[1] / "docs" / "how-to" / "extend.md").read_text()
    stated = re.search(
        r"The `Npy` class is (\d+) non-blank lines, and its two header-parsing helper functions are (\d+) more", page
    )
    assert stated, "docs/how-to/extend.md no longer states the line counts of Npy"
    source = EXAMPLES.parents[1] / "src" / "jabara" / "formats" / "npy.py"
    assert int(stated[1]) == _definition_lines(source, "Npy")
    assert int(stated[2]) == _definition_lines(source, "array_span") + _definition_lines(source, "dtype_name")
