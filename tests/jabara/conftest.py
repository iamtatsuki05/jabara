from __future__ import annotations

import sys

import numpy as np
import pytest

import jabara.codecs.zipnn as zipnn_codec
from jabara.assign import Assigner, CodecChoice
from jabara.types import TensorMeta, TensorRecord


def make_record(name: str, dtype: str, shape: tuple[int, ...], seed: int = 0, role: str = "other") -> TensorRecord:
    meta = TensorMeta(name=name, dtype=dtype, shape=shape, role=role)
    rng = np.random.default_rng(seed)
    if dtype == "float32":
        # Trained-looking floats: small magnitudes so the exponent bytes are compressible.
        data = (rng.standard_normal(meta.nbytes // 4) * 0.02).astype("<f4").tobytes()
    elif dtype == "bfloat16":
        wide = (rng.standard_normal(meta.nbytes // 2) * 0.02).astype("<f4").view("<u4")
        data = (wide >> 16).astype("<u2").tobytes()
    else:
        data = rng.integers(0, 256, meta.nbytes, dtype=np.uint8).tobytes()
    return TensorRecord(meta, data)


class Fixed(Assigner):
    """`choice` for every tensor, whatever its dtype."""

    def __init__(self, choice: CodecChoice) -> None:
        self.choice = choice

    def choose(self, meta: TensorMeta) -> CodecChoice:
        return self.choice


FLOAT_NP = {"float16": "<f2", "float32": "<f4", "float64": "<f8"}


def float_bytes(dtype: str, values: list[float]) -> bytes:
    """Little-endian bytes of `values` in a float dtype; bfloat16 keeps the top half of float32."""
    if dtype == "bfloat16":
        wide = np.array(values, dtype="<f4").view("<u4")
        return (wide >> 16).astype("<u2").tobytes()
    return np.array(values, dtype=FLOAT_NP[dtype]).tobytes()


def special_floats(dtype: str) -> bytes:
    tiny = float(np.finfo(np.float32).smallest_subnormal) if dtype in ("bfloat16", "float32") else 6e-8
    if dtype == "float64":
        tiny = 5e-324
    return float_bytes(dtype, [float("nan"), float("inf"), float("-inf"), -0.0, 0.0, tiny, -tiny, 1.0, -1.5])


def require_zipnn() -> None:
    """Skip on Windows, where zipnn has no wheel and CI installs everything else. Elsewhere it is in the dev group, so
    a zipnn that does not import fails the test instead of skipping it."""
    if sys.platform == "win32":
        pytest.importorskip("zipnn")


@pytest.fixture
def no_zipnn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `import zipnn` raise ImportError, even if an earlier test already imported it."""
    monkeypatch.setitem(sys.modules, "zipnn", None)
    monkeypatch.setattr(zipnn_codec, "_ZIPNN", None)
