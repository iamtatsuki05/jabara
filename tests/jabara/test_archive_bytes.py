"""The bytes of an archive do not depend on `threads` or on the order in which chunks finish.

The digests were taken from archives written by main at 7912047, before chunks of different tensors were coded
concurrently, with Zstandard replaced by the identity (so that they depend on Jabara's layout and arithmetic only,
not on the zstandard version) and the writer string fixed. An archive whose bytes equal main's reads wherever main's
reads, and the reverse. `quant8-log/1` (its grid uses the platform's `log` and `exp`) and `zipnn/1` (a third-party
format) are not pinned; their archives are checked to be the same for every thread count, and the layout they share
with the pinned codecs is pinned.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from jabara.assign import Assigner, CodecChoice
from jabara.container import Archive, write_archive
from jabara.types import DTYPE_ITEMSIZE, FLOAT_DTYPES, TensorMeta, TensorRecord
from tests.jabara.conftest import FLOAT_NP

CHUNK = 1000
THREADS = [1, 2, 4, 8, None]
LOSSY = {"quant8-linear/1", "quant8-log/1"}
BASE_DIGEST = "373055b42d248ca7b4fc805b370e1e85f51474707aade36214863ab4be6f3de9"
DIGESTS = {
    "raw/1": "c925933e28bc5d9d1554c28270f08b38fce2659933261e239a7e8ef0e45c35f2",
    "zstd/1": "869de8c1b5d784f1e72961eeb71f6b6a04a1f9fa2d4735f044248fbaa1cedfe0",
    "bytegroup-zstd/1": "b100ef243c98506ebc7c09956e73a97e49ea66ff15c5d9ee939981a18f034851",
    "xor-delta/1": "1417dd0b249546dc8cf977ee496335cf1c9f9aea85e69e91c47ebdef7ee35b9f",
    "sub-delta/1": "cc64845f9175562c2ac5d6b6e33656c2ec4d90a30626f75e9b7e03a834ef4cf4",
    "quant8-linear/1": "b8088ecba691a7056edb00a1d7968abc036d518d45e93cbbd6b29cc81189f6c7",
}
UNPINNED = ["quant8-log/1", "zipnn/1"]


class Fixed(Assigner):
    def __init__(self, choice: CodecChoice) -> None:
        self.choice = choice

    def choose(self, meta: TensorMeta) -> CodecChoice:
        return self.choice


def accepts(codec_id: str, dtype: str) -> bool:
    if codec_id in LOSSY:
        return dtype in FLOAT_DTYPES
    if codec_id == "zipnn/1":
        return dtype in ("float16", "bfloat16", "float32")
    return not (codec_id == "sub-delta/1" and DTYPE_ITEMSIZE[dtype] > 8)


def _data(dtype: str, count: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    if dtype in FLOAT_NP:
        return (rng.standard_normal(count) * 0.02).astype(FLOAT_NP[dtype]).tobytes()
    if dtype == "bfloat16":
        wide = (rng.standard_normal(count) * 0.02).astype("<f4").view("<u4")
        return (wide >> 16).astype("<u2").tobytes()
    return rng.integers(0, 256, count * DTYPE_ITEMSIZE[dtype], dtype=np.uint8).tobytes()


def counts(itemsize: int) -> list[int]:
    """Item counts of the tensors of one dtype: tiny tensors, an empty one, tensors that end one item before, on,
    and one item after a chunk boundary, two of them two chunks long, and one tensor of many chunks.
    """
    per_chunk = CHUNK // itemsize
    tiny = [1, 2, 3, 1, 5, 1, 2, 7, 1, 1, 4, 1]
    edges = [per_chunk - 1, per_chunk, per_chunk + 1, 2 * per_chunk - 1, 2 * per_chunk, 2 * per_chunk + 1]
    return [*tiny[:6], 0, *edges, *tiny[6:], 0, 37 * per_chunk + 3, 1]


def records(codec_id: str) -> list[TensorRecord]:
    recs = []
    for i, dtype in enumerate(d for d in DTYPE_ITEMSIZE if accepts(codec_id, d)):
        for j, n in enumerate(counts(DTYPE_ITEMSIZE[dtype])):
            meta = TensorMeta(name=f"{dtype}/{j}", dtype=dtype, shape=(n,), role="weight" if j % 2 else "adam_m")
            recs.append(TensorRecord(meta, _data(dtype, n, seed=100 * i + j)))
    return recs


def base_records() -> list[TensorRecord]:
    """The base of the delta archives: every tensor of `records` but the last of each dtype, a few items changed."""
    base = []
    for r in records("xor-delta/1"):
        if r.meta.name.endswith(f"/{len(counts(1)) - 1}"):
            continue
        arr = np.frombuffer(r.data, dtype=np.uint8).copy()  # type: ignore[arg-type]
        arr[::7] ^= 0x35
        base.append(TensorRecord(r.meta, arr.tobytes()))
    return base


@pytest.fixture
def identity_zstd(monkeypatch: pytest.MonkeyPatch) -> None:
    def decompress(payload: bytes | memoryview, raw_length: int) -> bytes:
        return bytes(payload)

    for module in ("jabara.codecs.builtin", "jabara.codecs.quant"):
        monkeypatch.setattr(f"{module}._zstd_compress", lambda data, level: bytes(data))
        monkeypatch.setattr(f"{module}._zstd_decompress", decompress)
    monkeypatch.setattr("jabara.container.__version__", "pinned")


def write_all(tmp_path: Path, codec_id: str) -> tuple[dict[int | None, bytes], str]:
    """Write the archive of `codec_id` at every thread count; return the bytes per count and the base's digest."""
    recs = records(codec_id)
    choice = CodecChoice(codec_id=codec_id, fallback=CodecChoice(codec_id="zstd/1"))
    base_path = tmp_path / "base.jbr"
    write_archive(base_path, base_records(), chunk_size=CHUNK, threads=4)
    files: dict[int | None, bytes] = {}
    with Archive.open(base_path) as base:
        for threads in THREADS:
            path = tmp_path / f"{threads}.jbr"
            write_archive(
                path, recs, assign=Fixed(choice), chunk_size=CHUNK, threads=threads, base=base, allow_lossy=True
            )
            files[threads] = path.read_bytes()
            with Archive.open(path, base=base) as ar:
                ar.verify(threads=threads)
                got = [ar.read(r.meta.name, threads=threads) for r in recs]
                if codec_id not in LOSSY:
                    assert got == [bytes(r.data) for r in recs]
    return files, hashlib.sha256(base_path.read_bytes()).hexdigest()


@pytest.mark.usefixtures("identity_zstd")
@pytest.mark.parametrize("codec_id", list(DIGESTS))
def test_archives_are_the_bytes_main_wrote_at_every_thread_count(tmp_path: Path, codec_id: str) -> None:
    files, base = write_all(tmp_path, codec_id)
    assert base == BASE_DIGEST
    assert {t: hashlib.sha256(b).hexdigest() for t, b in files.items()} == {t: DIGESTS[codec_id] for t in THREADS}


@pytest.mark.parametrize("codec_id", UNPINNED)
def test_unpinned_codecs_write_the_same_archive_at_every_thread_count(tmp_path: Path, codec_id: str) -> None:
    if codec_id == "zipnn/1":
        pytest.importorskip("zipnn")
    files, _ = write_all(tmp_path, codec_id)
    assert len(set(files.values())) == 1
