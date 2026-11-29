from __future__ import annotations

import pytest
from pydantic import ValidationError

from jabara.assign import CodecChoice, DefaultAssigner, RoleAssigner, UniformAssigner
from jabara.types import TensorMeta


def meta(dtype: str = "float32", role: str = "other") -> TensorMeta:
    return TensorMeta(name="t", dtype=dtype, shape=(2,), role=role)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_floats_use_bytegroup(dtype: str) -> None:
    assert DefaultAssigner().choose(meta(dtype)).codec_id == "bytegroup-zstd/1"


@pytest.mark.parametrize("dtype", ["int64", "uint8", "bool", "int32"])
def test_non_floats_use_zstd(dtype: str) -> None:
    choice = DefaultAssigner().choose(meta(dtype))
    assert choice.codec_id == "zstd/1"
    assert choice.fallback is None


def test_uniform_applies_to_floats_only() -> None:
    assigner = UniformAssigner(CodecChoice(codec_id="raw/1"))
    assert assigner.choose(meta("float32")).codec_id == "raw/1"
    assert assigner.choose(meta("int64")).codec_id == "zstd/1"


def test_role_assigner_picks_per_role_and_defaults_the_rest() -> None:
    assigner = RoleAssigner(
        {"adam_m": CodecChoice(codec_id="raw/1"), "adam_v": CodecChoice(codec_id="zstd/1", params={"level": 9})}
    )
    assert assigner.choose(meta(role="adam_m")).codec_id == "raw/1"
    assert assigner.choose(meta(role="adam_v")).params == {"level": 9}
    assert assigner.choose(meta(role="weight")).codec_id == "bytegroup-zstd/1"
    assert assigner.choose(meta("int64", role="step")).codec_id == "zstd/1"


def test_choice_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        CodecChoice(codec_id="raw/1", level=3)  # type: ignore[call-arg]  # the unknown field under test
