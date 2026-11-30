"""Reader-facing text uses one word for one concept.

The codec tables of the READMEs, the generated reference, and the project page name their first columns alike, and
a short list of variants that a terminology pass removed stays out of the files in READER_FILES.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
CODEC_COLUMNS = ["Codec", "Type", "Needs a base"]
# README_JA.md heads the same table in Japanese.
README_COLUMNS = {"README.md": CODEC_COLUMNS, "README_JA.md": ["コーデック", "種類", "ベースが必要か"]}

READER_FILES = sorted(
    {
        *ROOT.glob("README*.md"),
        *(p for p in DOCS.rglob("*.md") if "_build" not in p.relative_to(DOCS).parts),
        *ROOT.glob("scripts/**/README*.md"),
        *ROOT.glob("examples/**/README*.md"),
        ROOT / "web" / "README.md",
        *ROOT.glob("web/src/content/updates/*.md"),
        *ROOT.glob("web/src/pages/**/*.astro"),
        ROOT / "web" / "public" / "llms.txt",
    }
)
# Each pattern is a variant; the value says what to write instead.
VARIANTS = {
    r"\b(bit|byte)-identical\b": "bit for bit, byte for byte, or bit-exact",
    r"(?i)(?<!entropy )\bcoders?\b": "codec, or compression for the general method",
    r"HuggingFace(?![A-Z0-9]+/| Inc\.)": "Hugging Face (organization ids and the company name stay)",
    "(?<![ァ-ヴー])ロール(?![ァ-ヴー])": "役割",
    "デコード": "復号",
    "終了コード": "終了ステータス",
    # docs/ja/README.md: no final long-vowel mark on -er, -or, and -ar words of three or more morae.
    "(ユーザ|サーバ|ワーカ|チェッカ|トレーナ|ランナ|パラメータ|オプティマイザ|アダプタ|ヘッダ|ブラウザ|パーサ|バッファ)ー": (
        "the word without the final ー"
    ),
}


def test_codec_tables_name_the_same_columns() -> None:
    generated = (DOCS / "_generated" / "codecs.md").read_text(encoding="utf-8")
    header = next(line for line in generated.splitlines() if line.startswith("| Codec |"))
    assert [c.strip() for c in header.strip("|").split("|")][:3] == CODEC_COLUMNS

    page = (ROOT / "web" / "src" / "pages" / "index.astro").read_text(encoding="utf-8")
    thead = re.search(r'<table id="codecs">.*?<thead>(.*?)</thead>', page, re.DOTALL)
    assert thead, "the project page has no codec table"
    assert re.findall(r'<th scope="col">(.*?)</th>', thead.group(1))[:3] == CODEC_COLUMNS


@pytest.mark.parametrize("name", sorted(README_COLUMNS))
def test_readme_codec_table_names_the_same_columns(name: str) -> None:
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    header = next(line for line in lines if line.startswith(f"| {README_COLUMNS[name][0]} |"))
    assert [c.strip() for c in header.strip("|").split("|")][:3] == README_COLUMNS[name]


@pytest.mark.parametrize("path", READER_FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_replaced_variant(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    found = [
        f"{m.group(0)!r} on line {text.count(chr(10), 0, m.start()) + 1}: write {instead}"
        for pattern, instead in VARIANTS.items()
        for m in re.finditer(pattern, text)
    ]
    assert not found, "\n".join(found)
