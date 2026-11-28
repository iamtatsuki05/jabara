"""The Japanese documentation (docs/ja/ and README_JA.md) says what the English one says, and cannot drift from it.

- The page set is the English one, apart from the pages that NOT_YET_TRANSLATED lists, and the toctrees have the same
  structure.
- The fenced blocks of a Japanese page equal those of its English page, in order, so the examples that the English
  tests run are the ones the Japanese reader sees. An included file counts by the file it names, because the Japanese
  pages sit one folder deeper.
- The inline code and the link targets of a page are the same set as in the English page, so an identifier, an option
  or a message cannot be dropped or misspelled.
- Each Japanese page records, on its first line, the SHA-256 (first 12 hex digits) of the English source it was
  translated from. After an English edit the test fails until someone has read the change, updated the translation and
  written the new hash, which `shasum -a 256 docs/<page>.md | cut -c1-12` prints.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from .test_pages import DOCS, FENCE, PAGES, ROOT

JA = DOCS / "ja"
README = ROOT / "README.md"
README_JA = ROOT / "README_JA.md"

# Pages (path under docs/ without the suffix) that have no Japanese page yet. Empty means the translation is complete.
NOT_YET_TRANSLATED: set[str] = set()

HASH_LINE = re.compile(r"\A(?:% |<!-- )translated-from: ([0-9a-f]{12})(?: -->)?\n")
INCLUDE = re.compile(r"^(`{3,}\{(?:literalinclude|include)\})[ \t]+(\S+)", re.MULTILINE)
TOCTREE = re.compile(r"^`{3,}\{toctree\}[^\n]*\n(.*?)^`{3,}", re.MULTILINE | re.DOTALL)
INLINE_CODE = re.compile(r"`([^`\n]+)`")
LINK_TARGET = re.compile(r"\]\(([^)\s]+)\)")


def page_ids() -> list[str]:
    return sorted(str(p.relative_to(DOCS).with_suffix("")) for p in PAGES if p != DOCS / "README.md")


def ja_page_ids() -> list[str]:
    return sorted(
        str(p.relative_to(JA).with_suffix(""))
        for p in JA.rglob("*.md")
        if not (p.parent == JA and p.name == "README.md") and not p.relative_to(JA).parts[0].startswith("_")
    )


TRANSLATED = [i for i in page_ids() if i not in NOT_YET_TRANSLATED]


def english(page_id: str) -> Path:
    return DOCS / f"{page_id}.md"


def japanese(page_id: str) -> Path:
    return JA / f"{page_id}.md"


def text_of(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def normalized_blocks(path: Path, *, keep_toctree: bool = False) -> list[str]:
    """The fenced blocks of a page, with the path of each include resolved to the file it names. A toctree holds a
    translated caption, so it is compared by `toctrees` instead."""

    def resolve(match: re.Match[str]) -> str:
        target = (path.parent / match.group(2)).resolve()
        assert target.is_file(), f"{path.relative_to(ROOT)} includes {match.group(2)}, which does not exist"
        return f"{match.group(1)} {target.relative_to(ROOT)}"

    found = []
    for m in FENCE.finditer(text_of(path)):
        if m.group(2) == "{toctree}" and not keep_toctree:
            continue
        found.append(INCLUDE.sub(resolve, m.group(0), count=1))
    return found


def toctrees(path: Path) -> list[tuple[list[str], list[str]]]:
    """Each toctree as (its options other than the caption, its entries)."""
    result = []
    for body in TOCTREE.findall(text_of(path)):
        lines = [line for line in body.splitlines() if line.strip()]
        options = [line for line in lines if line.startswith(":") and not line.startswith(":caption:")]
        result.append((options, [line for line in lines if not line.startswith(":")]))
    return result


def prose(path: Path) -> str:
    return re.sub(FENCE, "", text_of(path))


def test_page_set_is_the_english_one() -> None:
    ja = set(ja_page_ids())
    missing = sorted(set(page_ids()) - ja - NOT_YET_TRANSLATED)
    extra = sorted(ja - set(page_ids()))
    assert not missing, f"English pages with no Japanese page and not in NOT_YET_TRANSLATED: {missing}"
    assert not extra, f"Japanese pages with no English page: {extra}"
    # An entry that no longer names a missing page would hide a page that was translated.
    assert NOT_YET_TRANSLATED <= set(page_ids()) and not NOT_YET_TRANSLATED & ja, sorted(NOT_YET_TRANSLATED & ja)


def test_toctrees_have_the_same_structure() -> None:
    expected = [
        (options, [e for e in entries if e not in NOT_YET_TRANSLATED])
        for options, entries in toctrees(DOCS / "index.md")
    ]
    assert toctrees(JA / "index.md") == expected
    listed = [e for _, entries in toctrees(JA / "index.md") for e in entries]
    assert sorted(listed) == sorted(i for i in ja_page_ids() if i != "index")


@pytest.mark.parametrize("page_id", TRANSLATED)
def test_code_blocks_equal_the_english_ones(page_id: str) -> None:
    assert normalized_blocks(japanese(page_id)) == normalized_blocks(english(page_id)), page_id


@pytest.mark.parametrize("page_id", TRANSLATED)
def test_inline_code_and_links_equal_the_english_ones(page_id: str) -> None:
    en, ja = prose(english(page_id)), prose(japanese(page_id))
    assert set(INLINE_CODE.findall(ja)) == set(INLINE_CODE.findall(en)), page_id
    assert set(LINK_TARGET.findall(ja)) == set(LINK_TARGET.findall(en)), page_id


@pytest.mark.parametrize("page_id", TRANSLATED)
def test_translation_follows_the_english_source(page_id: str) -> None:
    recorded = HASH_LINE.match(text_of(japanese(page_id)))
    assert recorded, f"docs/ja/{page_id}.md must start with '% translated-from: <hash of docs/{page_id}.md>'"
    assert recorded.group(1) == sha(english(page_id)), (
        f"docs/{page_id}.md changed after docs/ja/{page_id}.md was translated from it. Update the translation, then "
        f"set its first line to '% translated-from: {sha(english(page_id))}'."
    )


def test_readme_ja_follows_readme() -> None:
    recorded = HASH_LINE.match(text_of(README_JA))
    assert recorded, "README_JA.md must start with '<!-- translated-from: <hash of README.md> -->'"
    assert recorded.group(1) == sha(README), (
        f"README.md changed after README_JA.md was translated from it. Update README_JA.md, then set its first line "
        f"to '<!-- translated-from: {sha(README)} -->'."
    )


def test_readme_ja_has_the_blocks_and_sections_of_readme() -> None:
    assert normalized_blocks(README_JA, keep_toctree=True) == normalized_blocks(README, keep_toctree=True)
    headings = re.compile(r"^(#+) ", re.MULTILINE)
    assert headings.findall(prose(README_JA)) == headings.findall(prose(README))
    assert set(INLINE_CODE.findall(prose(README_JA))) == set(INLINE_CODE.findall(prose(README)))


def test_readme_ja_links_the_japanese_pages() -> None:
    def targets(path: Path) -> list[str]:
        return [t for t in LINK_TARGET.findall(prose(path)) if t not in ("README.md", "README_JA.md")]

    # Each docs/<page>.html link of README.md has a docs/ja/<page>.html link in README_JA.md, in the same place.
    expected = [re.sub(r"^docs/(?!ja/)(.*\.html)$", r"docs/ja/\1", t) for t in targets(README)]
    assert targets(README_JA) == expected
    assert any(t.startswith("docs/ja/") for t in expected)


def test_readmes_link_each_other_at_the_top() -> None:
    assert "(README_JA.md)" in "".join(text_of(README).splitlines()[:5])
    assert "(README.md)" in "".join(text_of(README_JA).splitlines()[:5])
