"""Numbers that the pages quote from the code or the CI workflow, computed from there.

Each pattern holds the sentence around its number, so a page that drops or rewords the sentence fails here as well
as one that quotes a stale number. Whitespace is collapsed first, so where a line wraps does not matter.
"""

from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from jabara.container import CHUNK_SIZE, MAX_CHAIN, write_archive
from jabara.formats import formats
from jabara.parts import HEADER_SIZE
from jabara.types import TensorMeta, TensorRecord
from tests.scripts import load_script

ROOT = Path(__file__).resolve().parents[2]
WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
PLATFORM = {"ubuntu": "Linux", "macos": "macOS", "windows": "Windows"}


def _quoted(path: str, pattern: str) -> list[tuple[str, ...]]:
    text = " ".join((ROOT / path).read_text(encoding="utf-8").split())
    found = [m.groups() for m in re.finditer(pattern, text)]
    assert found, f"{path} no longer has a sentence that matches {pattern!r}"
    return found


def _format_module_lines() -> tuple[int, int]:
    """The shortest and the longest module of a registered format, in lines, as `wc -l` counts them."""
    modules = {inspect.getsourcefile(type(f)) for f in formats()}
    counts = [len(Path(m).read_text(encoding="utf-8").splitlines()) for m in modules if m]
    return min(counts), max(counts)


FORMAT_LINES = {
    "README.md": r"each built-in format module is (\d+) to (\d+) lines",
    "docs/how-to/extend.md": r"each built-in format module is (\d+) to (\d+) lines",
    "docs/explanation/use-cases.md": r"the built-in format modules are (\d+) to (\d+) lines each",
    "web/src/pages/index.astro": r"the built-in format modules are (\d+) to (\d+) lines each",
    "web/src/pages/about/index.astro": r"The built-in format modules are (\d+) to (\d+) lines each",
    "README_JA.md": r"組み込みの形式モジュールはそれぞれ (\d+) 行から (\d+) 行である",
    "docs/ja/how-to/extend.md": r"組み込みの形式モジュールはそれぞれ (\d+) 行から (\d+) 行である",
    "docs/ja/explanation/use-cases.md": r"組み込み形式のモジュールはそれぞれ (\d+) 行から (\d+) 行である",
}


@pytest.mark.parametrize("path", sorted(FORMAT_LINES))
def test_the_quoted_size_of_the_format_modules_is_the_code(path: str) -> None:
    lowest, highest = _format_module_lines()
    assert {(int(a), int(b)) for a, b in _quoted(path, FORMAT_LINES[path])} == {(lowest, highest)}


# The about page counts the codecs in words: "eight built-in codecs", and the four of its figure are half of them.
CODEC_COUNT = [
    ("web/src/pages/about/index.astro", r"(\w+) built-in codecs", 1),
    ("web/src/pages/about/index.astro", r"The (\w+) codecs shown are half of the built-in ones", 2),
]


@pytest.mark.parametrize(("path", "pattern", "times"), CODEC_COUNT)
def test_the_quoted_number_of_built_in_codecs_is_the_registry(path: str, pattern: str, times: int) -> None:
    built_in = load_script(ROOT / "docs" / "_ext" / "jabara_reference.py").builtin_codec_ids()
    assert {WORDS[word] * times for (word,) in _quoted(path, pattern)} == {len(built_in)}


CHUNK_MIB = [
    ("docs/how-to/split-archives.md", r"the (\d+) MiB chunk size uses this unit"),
    ("docs/how-to/split-archives.md", r"any tensor smaller than (\d+) MiB is a single chunk"),
    ("docs/ja/how-to/split-archives.md", r"(\d+) MiB のチャンクサイズもこの単位である"),
    ("docs/ja/how-to/split-archives.md", r"(\d+) MiB 未満のテンソルは 1 チャンクになる"),
    ("docs/reference/archive-format.md", r"The default is (\d+) MiB \(`CHUNK_SIZE`\)"),
    ("docs/ja/reference/archive-format.md", r"既定値は (\d+) MiB（`CHUNK_SIZE`）"),
    ("web/src/pages/about/index.astro", r"(?i)chunks of (\d+) MiB, each with a CRC-32"),
    ("web/src/pages/about/index.astro", r"splits each tensor into chunks of (\d+) MiB by default"),
]


@pytest.mark.parametrize(("path", "pattern"), CHUNK_MIB)
def test_the_quoted_chunk_size_is_the_code(path: str, pattern: str) -> None:
    assert CHUNK_SIZE % (1 << 20) == 0
    assert {int(n) for (n,) in _quoted(path, pattern)} == {CHUNK_SIZE >> 20}


PART_HEADER = [
    ("docs/reference/cli.md", r"Each part, including its (\d+)-byte header, is at most `SIZE`"),
    ("docs/ja/reference/cli.md", r"各部品は (\d+) バイトのヘッダを含めて `SIZE` バイト以下に収まる"),
    (
        "docs/how-to/split-archives.md",
        r"each part, including its (\d+)-byte header\. A `--part-size 2GB` part is therefore at most 2,000,000,000 bytes total",
    ),
    (
        "docs/ja/how-to/split-archives.md",
        r"(\d+) バイトのヘッダを含む各部品のファイルサイズ全体に適用される。したがって、`--part-size 2GB` の部品は合計 2,000,000,000 バイト以下である",
    ),
    ("docs/reference/archive-format.md", r"The header is (\d+) bytes, and concatenating the parts' data"),
    ("docs/ja/reference/archive-format.md", r"ヘッダは (\d+) バイトで、各部品のデータ"),
    ("docs/reference/archive-format.md", r"each file is `(\d+) \+ length` bytes"),
    ("docs/ja/reference/archive-format.md", r"各ファイルのサイズが `(\d+) \+ length` バイトである"),
    # The help is the source of `jabara compress --help`, the generated reference, and the manual pages.
    ("src/jabara/_help.py", r"every part, its (\d+)-byte header included, is at most SIZE bytes"),
]


@pytest.mark.parametrize(("path", "pattern"), PART_HEADER)
def test_the_quoted_part_header_size_is_the_code(path: str, pattern: str) -> None:
    assert {int(n) for (n,) in _quoted(path, pattern)} == {HEADER_SIZE}


# The layout lists the header's fields, the last a CRC-32 of the bytes before it.
HEADER_CRC = ["docs/reference/archive-format.md", "docs/ja/reference/archive-format.md", "DESIGN.md"]


@pytest.mark.parametrize("path", HEADER_CRC)
def test_the_quoted_span_of_the_part_header_crc_is_the_code(path: str) -> None:
    assert {int(n) for (n,) in _quoted(path, r"header crc 4 bytes CRC-32 of the (\d+) bytes above")} == {
        HEADER_SIZE - 4
    }


# How many archives may stand behind one, and so how many a chain holds.
CHAIN = [
    (
        "docs/how-to/delta-checkpoints.md",
        r"at most (\d+) preceding archives \(`jabara\.container\.MAX_CHAIN`\), allowing at most (\d+) checkpoints per chain",
    ),
    (
        "docs/ja/how-to/delta-checkpoints.md",
        r"先行アーカイブは最大 (\d+) 個（`jabara\.container\.MAX_CHAIN`）であり、1 本の連鎖に含められるチェックポイントは最大 (\d+) 個",
    ),
    (
        "docs/reference/archive-format.md",
        r"Jabara writes at most (\d+) archives behind a delta, or (\d+) archives in a chain",
    ),
    (
        "docs/ja/reference/archive-format.md",
        r"一つの差分の先に最大 (\d+) 個、連鎖全体で (\d+) 個までである",
    ),
]


@pytest.mark.parametrize(("path", "pattern"), CHAIN)
def test_the_quoted_chain_limit_is_the_code(path: str, pattern: str) -> None:
    assert {(int(a), int(b)) for a, b in _quoted(path, pattern)} == {(MAX_CHAIN, MAX_CHAIN + 1)}


def _tested() -> dict[str, set[tuple[int, int]]]:
    """The Python versions that the test jobs of the CI workflow run, by platform."""
    jobs = yaml.safe_load((ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8"))["jobs"]
    entries = [("ubuntu", v) for v in jobs["test-uv"]["strategy"]["matrix"]["python-version"]]
    assert jobs["test-uv"]["runs-on"] == "ubuntu-latest"
    entries += [
        (e["os"].removesuffix("-latest"), e["python-version"])
        for e in jobs["test-core"]["strategy"]["matrix"]["include"]
    ]
    tested: dict[str, set[tuple[int, int]]] = {}
    for os_name, version in entries:
        major, minor = version.split(".")
        tested.setdefault(PLATFORM[os_name], set()).add((int(major), int(minor)))
    return tested


INSTALLATION = {
    "docs/getting-started/installation.md": (
        r"The test suite runs on Linux with Python 3\.(\d+) to 3\.(\d+), and on macOS \(Apple silicon\) and "
        r"Windows with Python 3\.(\d+)\. Changes merge only when tests pass on all (three) platforms\."
    ),
    "docs/ja/getting-started/installation.md": (
        r"テストスイートは、Linux の Python 3\.(\d+) から 3\.(\d+)、macOS（Apple シリコン）と Windows の "
        r"Python 3\.(\d+) で実行している。変更は (3) つのプラットフォームすべてでテストが通ったときだけマージされる"
    ),
}


@pytest.mark.parametrize("path", sorted(INSTALLATION))
def test_the_installation_page_names_the_tested_pythons_and_platforms(path: str) -> None:
    tested = _tested()
    [(low, high, other, count)] = _quoted(path, INSTALLATION[path])
    assert tested["Linux"] == {(3, minor) for minor in range(int(low), int(high) + 1)}
    assert tested["macOS"] == tested["Windows"] == {(3, int(other))}
    assert len(tested) == (int(count) if count.isdigit() else WORDS[count])


FRONT_PAGES = {
    "README.md": r"The test suite runs on ([\w, ]+)\.",
    "README_JA.md": r"テストは ([\w、]+) で実行している",
    "web/public/llms.txt": r"its tests run on ([\w, ]+)\.",
    "web/src/pages/index.astro": r"its tests run on ([\w, ]+)\.",
}


@pytest.mark.parametrize("path", sorted(FRONT_PAGES))
def test_the_front_pages_name_the_tested_platforms(path: str) -> None:
    for (names,) in _quoted(path, FRONT_PAGES[path]):
        assert set(re.split(r",? and |, |、", names)) == set(_tested())


# The deepest skeleton that `write_archive` accepts on Windows, and elsewhere ("about": to the nearest ten).
SKELETON_DEPTH = {
    "docs/getting-started/installation.md": (
        r"reject skeletons deeper than (?P<windows>\d+) levels on Windows or about (?P<other>\d+) levels on Linux and "
        r"macOS"
    ),
    "docs/ja/getting-started/installation.md": (
        r"Windows では (?P<windows>\d+) 段、Linux と macOS では約 (?P<other>\d+) 段を超えるスケルトンを拒否する"
    ),
    "docs/reference/archive-format.md": r"about (?P<other>\d+) levels on Linux and macOS, and (?P<windows>\d+) levels on Windows",
    "docs/ja/reference/archive-format.md": r"Linux と macOS では約 (?P<other>\d+) 段、Windows では (?P<windows>\d+) 段である",
}


def _deepest_skeleton(tmp_path: Path) -> int:
    """The deepest skeleton that `write_archive` accepts here: the limit is pydantic-core's, so it is found, not set."""
    nested = load_script(ROOT / "tests" / "jabara" / "data" / "make_archives.py").nested
    record = TensorRecord(TensorMeta(name="w", dtype="uint8", shape=(1,), role="other"), np.zeros(1, dtype=np.uint8))

    def accepted(depth: int) -> bool:
        try:
            write_archive(tmp_path / f"{depth}.jbr", [record], skeleton=nested(depth))
        except ValueError:
            return False
        return True

    low, high = 1, 400
    assert not accepted(high)
    while low < high:
        mid = (low + high + 1) // 2
        low, high = (mid, high) if accepted(mid) else (low, mid - 1)
    return low


@pytest.mark.parametrize("path", sorted(SKELETON_DEPTH))
def test_the_quoted_skeleton_depth_is_what_write_archive_accepts_here(path: str, tmp_path: Path) -> None:
    text = " ".join((ROOT / path).read_text(encoding="utf-8").split())
    match = re.search(SKELETON_DEPTH[path], text)
    assert match, f"{path} no longer has a sentence that matches {SKELETON_DEPTH[path]!r}"
    depth = _deepest_skeleton(tmp_path)
    if sys.platform == "win32":
        assert int(match["windows"]) == depth
    else:
        assert int(match["other"]) == round(depth, -1)
