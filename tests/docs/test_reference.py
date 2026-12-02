"""The generated reference files in docs/_generated/ match what the code produces now."""

from __future__ import annotations

import warnings
from pathlib import Path
from types import ModuleType

import pytest

from jabara.codecs import Codec, get_codec
from jabara.errors import UnsupportedDtypeError
from jabara.types import DTYPE_ITEMSIZE, TensorMeta
from tests.jabara.conftest import require_zipnn
from tests.scripts import load_script

DOCS = Path(__file__).resolve().parents[2] / "docs"


def _generator() -> ModuleType:
    return load_script(DOCS / "_ext" / "jabara_reference.py")


GEN = _generator()
# Taken at import, before any test runs: tests/examples registers an example codec in the same process.
GENERATED: dict[str, str] = GEN.generate()
BUILT_IN = GEN.builtin_codec_ids()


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


def accepted_dtypes(codec: Codec) -> list[str]:
    """The dtype names whose chunk of four zero items `codec` encodes and decodes back without
    `UnsupportedDtypeError`."""
    accepted = []
    for dtype, itemsize in DTYPE_ITEMSIZE.items():
        meta = TensorMeta(name="probe", dtype=dtype, shape=(4,))
        chunk = memoryview(bytes(4 * itemsize))
        try:
            with warnings.catch_warnings():  # zipnn/1 imports torch, which warns on import
                warnings.simplefilter("ignore", FutureWarning)
                payload = codec.encode(chunk, meta, chunk)
                codec.decode(memoryview(payload), meta, len(chunk), chunk)
        except UnsupportedDtypeError:
            continue
        accepted.append(dtype)
    return accepted


def test_dtype_probe_matches_the_documented_rules() -> None:
    # DESIGN.md, "Codec interface": the quantizers take float dtypes, zipnn/1 three of them, sub-delta/1 all but
    # complex128. The probe must find exactly these, or the check below would prove nothing.
    floats = ["float16", "bfloat16", "float32", "float64"]
    assert accepted_dtypes(get_codec("quant8-linear/1")) == floats
    assert accepted_dtypes(get_codec("quant8-log/1")) == floats
    assert "complex128" not in accepted_dtypes(get_codec("sub-delta/1"))
    assert "complex128" in accepted_dtypes(get_codec("xor-delta/1"))


def test_dtype_probe_finds_the_three_dtypes_of_zipnn() -> None:
    require_zipnn()
    assert accepted_dtypes(get_codec("zipnn/1")) == ["float16", "bfloat16", "float32"]


@pytest.mark.parametrize("codec_id", BUILT_IN)
def test_declared_dtypes_are_the_ones_the_codec_encodes(codec_id: str) -> None:
    # The table, `jabara codecs` and the site read `Codec.dtypes`, which must not import a codec's package to answer.
    if codec_id == "zipnn/1":
        require_zipnn()  # the probe encodes
    codec = get_codec(codec_id)
    assert sorted(codec.dtypes) == sorted(accepted_dtypes(codec))
