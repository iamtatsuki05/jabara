from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jabara.assign import CodecChoice
from jabara.codecs import get_codec
from jabara.errors import MissingDependencyError, UnsupportedDtypeError
from jabara.types import DTYPE_ITEMSIZE, TensorMeta
from tests.jabara.conftest import special_floats

PLAIN = ["raw/1", "zstd/1", "bytegroup-zstd/1", "zipnn/1"]


def payloads(dtype: str) -> dict[str, bytes]:
    size = DTYPE_ITEMSIZE[dtype]
    rng = np.random.default_rng(1)
    out = {
        "random": rng.integers(0, 256, 37 * size, dtype=np.uint8).tobytes(),
        "zeros": bytes(64 * size),
        "single": rng.integers(0, 256, size, dtype=np.uint8).tobytes(),
        "empty": b"",
        "ones": b"\xff" * (5 * size),
    }
    if dtype in ("float16", "bfloat16", "float32", "float64"):
        out["specials"] = special_floats(dtype)
    return out


def accepts(codec_id: str, dtype: str) -> bool:
    if codec_id == "zipnn/1":
        return dtype in ("float16", "bfloat16", "float32")
    return True


def round_trip(codec_id: str, dtype: str, data: bytes) -> None:
    meta = TensorMeta(name="t", dtype=dtype, shape=(len(data) // DTYPE_ITEMSIZE[dtype],))
    codec = get_codec(codec_id)
    payload = codec.encode(memoryview(data), meta)
    assert codec.decode(memoryview(payload), meta, len(data)) == data


@pytest.mark.parametrize(
    ("codec_id", "dtype", "kind"),
    [(c, d, k) for c in PLAIN for d in DTYPE_ITEMSIZE for k in payloads(d) if accepts(c, d)],
)
def test_plain_codecs_round_trip(codec_id: str, dtype: str, kind: str) -> None:
    round_trip(codec_id, dtype, payloads(dtype)[kind])


@pytest.mark.parametrize("codec_id", PLAIN)
@pytest.mark.parametrize("items", [1, 3, 7, 1001])
def test_odd_lengths(codec_id: str, items: int) -> None:
    data = np.random.default_rng(items).integers(0, 256, items * 4, dtype=np.uint8).tobytes()
    round_trip(codec_id, "float32", data)


@pytest.mark.parametrize("dtype", [d for d in DTYPE_ITEMSIZE if not accepts("zipnn/1", d)])
def test_zipnn_rejects_other_dtypes(dtype: str) -> None:
    meta = TensorMeta(name="t", dtype=dtype, shape=(2,))
    with pytest.raises(UnsupportedDtypeError):
        get_codec("zipnn/1").encode(memoryview(bytes(2 * DTYPE_ITEMSIZE[dtype])), meta)


def test_zipnn_does_not_touch_the_callers_buffer() -> None:
    data = bytearray(np.random.default_rng(0).integers(0, 256, 4001 * 4, dtype=np.uint8).tobytes())
    before = bytes(data)
    meta = TensorMeta(name="t", dtype="float32", shape=(4001,))
    for _ in range(2):
        get_codec("zipnn/1").encode(memoryview(data), meta)
        assert bytes(data) == before


def test_zipnn_missing_package_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "zipnn", None)
    meta = TensorMeta(name="t", dtype="float32", shape=(2,))
    with pytest.raises(MissingDependencyError, match=r"jabara\[zipnn\]"):
        get_codec("zipnn/1").encode(memoryview(bytes(8)), meta)


def test_zipnn_in_a_threaded_multi_chunk_archive(tmp_path: Path) -> None:
    from jabara.assign import UniformAssigner
    from jabara.container import Archive, write_archive
    from tests.jabara.conftest import make_record

    recs = [make_record("a", "float32", (3001,), seed=1), make_record("b", "bfloat16", (2001,), seed=2)]
    write_archive(
        tmp_path / "z.jbr", recs, assign=UniformAssigner(CodecChoice(codec_id="zipnn/1")), chunk_size=1000, threads=4
    )
    with Archive.open(tmp_path / "z.jbr") as ar:
        assert [ar.read(r.meta.name, threads=4) for r in recs] == [bytes(r.data) for r in recs]


def test_importing_jabara_and_codecs_does_not_import_zipnn_or_torch() -> None:
    # A subprocess, because this test session has probably imported both already.
    code = (
        "import sys, jabara, jabara.codecs\n"
        "loaded = sorted(m for m in ('zipnn', 'torch') if m in sys.modules)\n"
        "assert not loaded, loaded\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
