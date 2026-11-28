"""The generated reference files in docs/_generated/ match what the code produces now."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from jabara.codecs import codec_ids, get_codec

DOCS = Path(__file__).resolve().parents[2] / "docs"


def _generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("jabara_reference", DOCS / "_ext" / "jabara_reference.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _generator()
# Taken at import, before any test runs: tests/examples registers an example codec in the same process.
GENERATED: dict[str, str] = GEN.generate()
BUILT_IN = codec_ids()


@pytest.mark.parametrize("name", sorted(GENERATED))
def test_generated_file_is_current(name: str) -> None:
    committed = (DOCS / "_generated" / name).read_text(encoding="utf-8")
    assert committed == GENERATED[name], f"docs/_generated/{name} is stale: run python docs/_ext/jabara_reference.py"


def test_no_stray_generated_file() -> None:
    assert sorted(p.name for p in (DOCS / "_generated").iterdir()) == sorted(GENERATED)


def test_every_codec_has_a_row_and_a_section() -> None:
    text = GENERATED["codecs.md"]
    for codec_id in BUILT_IN:
        assert f"| [`{codec_id}`]" in text
        assert f"## `{codec_id}`" in text


def test_dtype_probe_matches_the_documented_rules() -> None:
    # DESIGN.md, "Codec interface": the quantizers take float dtypes, zipnn/1 three of them, sub-delta/1 all but
    # complex128. The probe must find exactly these, or the table would mislead.
    floats = ["float16", "bfloat16", "float32", "float64"]
    assert GEN.accepted_dtypes(get_codec("quant8-linear/1")) == floats
    assert GEN.accepted_dtypes(get_codec("quant8-log/1")) == floats
    assert GEN.accepted_dtypes(get_codec("zipnn/1")) == ["float16", "bfloat16", "float32"]
    assert "complex128" not in GEN.accepted_dtypes(get_codec("sub-delta/1"))
    assert "complex128" in GEN.accepted_dtypes(get_codec("xor-delta/1"))
