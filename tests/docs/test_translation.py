"""The Japanese documentation (docs/ja/ and README_JA.md) says what the English one says, and cannot drift from it.

- The page set is the English one, apart from the pages that NOT_YET_TRANSLATED lists, and the toctrees have the same
  structure.
- The fenced blocks of a Japanese page equal those of its English page, in order, so the examples that the English
  tests run are the ones the Japanese reader sees. An included file counts by the file it names, because the Japanese
  pages sit one folder deeper.
- The inline code and the link targets of a page are the same set as in the English page, so an identifier, an option
  or a message cannot be dropped or misspelled. A link to a file that has a Japanese version (TRANSLATED_FILES) must
  point at the Japanese version, and counts as the English file in the comparison.
- Each Japanese page records, on its first line, the git blob id (first 12 hex digits) of the English source it was
  translated from. After an English edit the test fails until someone has updated the translation and written the new
  id, which `git hash-object docs/<page>.md` prints. docs/ja/README.md gives the command that shows the English change.
"""

from __future__ import annotations

import difflib
import hashlib
import re
from pathlib import Path

import pytest

from .test_pages import DOCS, FENCE, PAGES, ROOT, SITE_DOCS

JA = DOCS / "ja"
README = ROOT / "README.md"
README_JA = ROOT / "README_JA.md"

# Pages (path under docs/ without the suffix) that have no Japanese page yet. Empty means the translation is complete.
NOT_YET_TRANSLATED: set[str] = set()

# Files that exist in both languages, as paths from the repository root. A Japanese page links the Japanese file.
TRANSLATED_FILES = {
    "README.md": "README_JA.md",
    "scripts/README.md": "scripts/README_JA.md",
    "scripts/integrations/README.md": "scripts/integrations/README_JA.md",
    "scripts/integrations/pytorch_imagenet/README.md": "scripts/integrations/pytorch_imagenet/README_JA.md",
    "scripts/integrations/pytorch_lightning/README.md": "scripts/integrations/pytorch_lightning/README_JA.md",
    "scripts/integrations/transformers/README.md": "scripts/integrations/transformers/README_JA.md",
    "scripts/llm/README.md": "scripts/llm/README_JA.md",
}
REPO_URL = "https://github.com/iamtatsuki05/jabara/blob/main/"
RECORD_LINE = re.compile(r"\A(?:% |<!-- )translated-from: blob ([0-9a-f]{12})(?: -->)?\n")
INCLUDE = re.compile(r"^(`{3,}\{(?:literalinclude|include)\})[ \t]+(\S+)", re.MULTILINE)
TOCTREE = re.compile(r"^`{3,}\{toctree\}[^\n]*\n(.*?)^`{3,}", re.MULTILINE | re.DOTALL)
INLINE_CODE = re.compile(r"`([^`\n]+)`")
LINK_TARGET = re.compile(r"\]\(([^)\s]+)\)")
LINK = re.compile(r"\[([^\]]*)\]\(([^)\s]+)\)")
LANGUAGE_NAMES = {"English", "日本語"}


def page_ids() -> list[str]:
    return sorted(p.relative_to(DOCS).with_suffix("").as_posix() for p in PAGES if p != DOCS / "README.md")


def ja_page_ids() -> list[str]:
    return sorted(
        p.relative_to(JA).with_suffix("").as_posix()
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


def blob_id(path: Path) -> str:
    """What `git hash-object <path>` prints (first 12 hex digits), computed without git, so a shallow checkout works."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()[:12]


def first_difference(japanese_items: list[str], english_items: list[str]) -> str:
    """The first position where two lists differ, both sides labelled, for a failure message."""
    for i, (ja, en) in enumerate(zip(japanese_items, english_items, strict=False)):
        if ja != en:
            diff = difflib.unified_diff(en.splitlines(), ja.splitlines(), "English", "Japanese", lineterm="")
            return f"item {i + 1} differs:\n" + "\n".join(diff)
    return f"the English side has {len(english_items)} items and the Japanese side {len(japanese_items)}"


def english_link(target: str) -> str:
    """A Japanese link target as the English page writes it: the Japanese version of a file counts as the file."""
    for en, ja in TRANSLATED_FILES.items():
        if target == REPO_URL + ja:
            return REPO_URL + en
    return target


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
    assert set(page_ids()) >= NOT_YET_TRANSLATED, sorted(NOT_YET_TRANSLATED - set(page_ids()))
    assert not NOT_YET_TRANSLATED & ja, sorted(NOT_YET_TRANSLATED & ja)


def test_toctrees_have_the_same_structure() -> None:
    expected = [
        (options, [e for e in entries if e not in NOT_YET_TRANSLATED])
        for options, entries in toctrees(DOCS / "index.md")
    ]
    found = toctrees(JA / "index.md")
    assert found == expected, (
        "The toctrees of docs/ja/index.md must have the options and entries of docs/index.md, in the same order; only "
        f"the :caption: is translated. docs/index.md gives {expected}, docs/ja/index.md has {found}."
    )
    listed = [e for _, entries in toctrees(JA / "index.md") for e in entries]
    assert sorted(listed) == sorted(i for i in ja_page_ids() if i != "index")


@pytest.mark.parametrize("page_id", TRANSLATED)
def test_code_blocks_equal_the_english_ones(page_id: str) -> None:
    ja, en = normalized_blocks(japanese(page_id)), normalized_blocks(english(page_id))
    assert ja == en, (
        f"The fenced blocks of docs/ja/{page_id}.md differ from docs/{page_id}.md, which is the source. Copy the block "
        f"from the English page; an include path gets one more ../ (includes below show the file they name). "
        f"{first_difference(ja, en)}"
    )


@pytest.mark.parametrize("page_id", TRANSLATED)
def test_inline_code_and_links_equal_the_english_ones(page_id: str) -> None:
    en, ja = prose(english(page_id)), prose(japanese(page_id))
    for kind, en_items, ja_items in [
        ("inline code", set(INLINE_CODE.findall(en)), set(INLINE_CODE.findall(ja))),
        ("link targets", set(LINK_TARGET.findall(en)), {english_link(t) for t in LINK_TARGET.findall(ja)}),
    ]:
        assert ja_items == en_items, (
            f"docs/ja/{page_id}.md and docs/{page_id}.md must have the same {kind}; the English page is the source. "
            f"Only in Japanese: {sorted(ja_items - en_items)}. Only in English: {sorted(en_items - ja_items)}."
        )
    untranslated = sorted(t for t in LINK_TARGET.findall(ja) if t.removeprefix(REPO_URL) in TRANSLATED_FILES)
    assert not untranslated, (
        f"docs/ja/{page_id}.md links {untranslated}, which have Japanese versions; link those (TRANSLATED_FILES)."
    )


def test_translated_files_exist() -> None:
    missing = [p for pair in TRANSLATED_FILES.items() for p in pair if not (ROOT / p).is_file()]
    assert not missing, f"TRANSLATED_FILES names files that do not exist: {missing}"


@pytest.mark.parametrize("page_id", TRANSLATED)
def test_translation_follows_the_english_source(page_id: str) -> None:
    recorded = RECORD_LINE.match(text_of(japanese(page_id)))
    current = blob_id(english(page_id))
    assert recorded, (
        f"docs/ja/{page_id}.md must start with '% translated-from: blob <git hash-object docs/{page_id}.md>'"
    )
    assert recorded.group(1) == current, (
        f"docs/{page_id}.md changed after docs/ja/{page_id}.md was translated from it. "
        f"`git diff {recorded.group(1)} $(git hash-object -w docs/{page_id}.md)` shows the English change. Translate "
        f"it, then set "
        f"the first line of docs/ja/{page_id}.md to '% translated-from: blob {current}'."
    )


def test_readme_ja_follows_readme() -> None:
    recorded = RECORD_LINE.match(text_of(README_JA))
    current = blob_id(README)
    assert recorded, "README_JA.md must start with '<!-- translated-from: blob <git hash-object README.md> -->'"
    assert recorded.group(1) == current, (
        f"README.md changed after README_JA.md was translated from it. `git diff {recorded.group(1)} $(git hash-object -w "
        f"README.md)` shows the English change. Translate it, then set the first line of README_JA.md to "
        f"'<!-- translated-from: blob {current} -->'."
    )


def test_readme_ja_has_the_blocks_and_sections_of_readme() -> None:
    ja, en = normalized_blocks(README_JA, keep_toctree=True), normalized_blocks(README, keep_toctree=True)
    assert ja == en, f"The fenced blocks of README_JA.md must equal those of README.md. {first_difference(ja, en)}"
    headings = re.compile(r"^(#+) ", re.MULTILINE)
    ja, en = headings.findall(prose(README_JA)), headings.findall(prose(README))
    assert ja == en, f"README_JA.md must have the heading levels of README.md, in order: {en}, not {ja}."
    ja_code, en_code = set(INLINE_CODE.findall(prose(README_JA))), set(INLINE_CODE.findall(prose(README)))
    assert ja_code == en_code, (
        "README_JA.md and README.md must have the same inline code; README.md is the source. "
        f"Only in Japanese: {sorted(ja_code - en_code)}. Only in English: {sorted(en_code - ja_code)}."
    )


def japanese_twin(target: str) -> str:
    """For a link to a page of the English documentation, the same page of the Japanese one; any other link as it is."""
    page = target.removeprefix(SITE_DOCS)
    if page == target or page.startswith("ja/"):
        return target
    return f"{SITE_DOCS}ja/{page}"


def test_readme_ja_links_the_japanese_pages() -> None:
    def links(path: Path) -> list[tuple[str, str]]:
        return [(text, t) for text, t in LINK.findall(prose(path)) if t not in ("README.md", "README_JA.md")]

    # A link named after a language chooses that language's site, so both READMEs keep it as it is.
    expected = [t if text in LANGUAGE_NAMES else japanese_twin(t) for text, t in links(README)]
    found = [t for _, t in links(README_JA)]
    assert found == expected, (
        "README_JA.md must link what README.md links, in the same order, with each page of the English documentation "
        f"({SITE_DOCS}<page>) as the same page of the Japanese one ({SITE_DOCS}ja/<page>). "
        f"Expected from README.md: {expected}. README_JA.md has: {found}. {first_difference(found, expected)}"
    )
    assert any(t.startswith(f"{SITE_DOCS}ja/") and t.endswith(".html") for t in expected)


def test_readmes_link_each_other_at_the_top() -> None:
    # The top is the HTML header, before the first section, so the link is an href and not a Markdown link.
    def top(path: Path) -> str:
        return text_of(path).split("\n## ", 1)[0]

    assert '<a href="README_JA.md">' in top(README)
    assert '<a href="README.md">' in top(README_JA)
