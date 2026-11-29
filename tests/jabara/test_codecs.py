from __future__ import annotations

import pytest
from pydantic import ValidationError

from jabara.codecs import Codec, codec_ids, get_codec, register_codec
from jabara.errors import UnknownCodecError
from jabara.types import TensorMeta
from tests.jabara.conftest import make_record

CODECS = ["raw/1", "zstd/1", "bytegroup-zstd/1"]


@pytest.mark.parametrize("codec_id", CODECS)
@pytest.mark.parametrize(
    ("dtype", "shape"),
    [
        ("float32", (64, 8)),
        ("bfloat16", (33,)),
        ("int64", (17,)),
        ("uint8", (5,)),
        ("float32", (0,)),
        ("float16", (1,)),
    ],
)
def test_round_trip_is_bit_exact(codec_id: str, dtype: str, shape: tuple[int, ...]) -> None:
    rec = make_record("t", dtype, shape)
    codec = get_codec(codec_id)
    data = memoryview(bytes(rec.data))
    payload = codec.encode(data, rec.meta)
    assert codec.decode(memoryview(payload), rec.meta, len(data)) == bytes(data)


def test_bytegroup_beats_zstd_on_float32() -> None:
    rec = make_record("t", "float32", (4096,))
    data = memoryview(bytes(rec.data))
    plain = len(get_codec("zstd/1").encode(data, rec.meta))
    grouped = len(get_codec("bytegroup-zstd/1").encode(data, rec.meta))
    assert grouped < plain


def test_params_change_the_instance() -> None:
    meta = TensorMeta(name="t", dtype="uint8", shape=(4096,))
    data = memoryview(bytes(range(256)) * 16)
    low = get_codec("zstd/1", {"level": 1}).encode(data, meta)
    high = get_codec("zstd/1", {"level": 19}).encode(data, meta)
    assert get_codec("zstd/1").decode(memoryview(high), meta, len(data)) == bytes(data)
    assert get_codec("zstd/1").decode(memoryview(low), meta, len(data)) == bytes(data)


def test_unknown_codec_names_the_id() -> None:
    with pytest.raises(UnknownCodecError, match="nope/9"):
        get_codec("nope/9")


def test_duplicate_registration_is_rejected() -> None:
    with pytest.raises(ValueError, match="already registered"):

        @register_codec
        class Dup(Codec):
            id = "raw/1"
            lossless = True

            def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
                return bytes(data)

            def decode(
                self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None
            ) -> bytes:
                return bytes(payload)


def test_bad_params_are_rejected() -> None:
    with pytest.raises(ValidationError):
        get_codec("zstd/1", {"lvl": 3})
    with pytest.raises(ValidationError):
        get_codec("zstd/1", {"level": "high"})
    with pytest.raises(ValidationError):
        get_codec("raw/1", {"level": 3})


def test_codec_ids_lists_builtins() -> None:
    assert {"raw/1", "zstd/1", "bytegroup-zstd/1"} <= set(codec_ids())


def test_codec_base_is_abstract() -> None:
    with pytest.raises(TypeError):
        Codec()  # type: ignore[abstract]  # instantiating the abstract base is what is tested


def test_codec_flags() -> None:
    for codec_id in CODECS:
        codec = get_codec(codec_id)
        assert codec.lossless
        assert not codec.needs_ref
        assert codec.id == codec_id
