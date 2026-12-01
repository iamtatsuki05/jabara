"""How the pool schedules chunks does not change the bytes written: many tiny tensors and one of large chunks, each
written on its own and as a delta of a base, are the same archive at 1, 2, and 8 threads, and the archive main wrote
at e70171b (Zstandard replaced by the identity and the writer string fixed, as in `test_archive_bytes`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from jabara.assign import CodecChoice, DefaultAssigner, UniformAssigner
from jabara.container import Archive, write_archive
from jabara.types import TensorMeta, TensorRecord
from tests.jabara.test_archive_bytes import identity_zstd  # noqa: F401 - a fixture, used by name

CHUNK = 256 << 10
DIGESTS = {
    ("tiny", "plain"): "6b89c46529a9e4a8c9781b875ec71e3aa7bb5ef3ac4f49a9c325460939b0f0b7",
    ("tiny", "delta"): "c40275fcaa42964fb426f6be1b845006cbf529cd54caab54d43cf6ab8ac106ed",
    ("large", "plain"): "c81c5e7c4c00dc1f25fdfe81922011ea408cc6a3c24d94a9d3cd12fd1307e494",
    ("large", "delta"): "0bb0f37e010829b320189af84f2b4ccb1e127b06e4812bb8bd5b3bd5a1f67456",
}


def _floats(count: int, seed: int) -> bytes:
    return (np.random.default_rng(seed).standard_normal(count) * 0.02).astype("<f4").tobytes()


def tensors(kind: str) -> list[TensorRecord]:
    """`tiny`: 3,000 tensors of 1 to 300 float32 items. `large`: one tensor of 9 chunks and a tail, and tensors just
    under and over 64 KiB."""
    if kind == "tiny":
        sizes = [1 + (i * 37) % 300 for i in range(3000)]
    else:
        sizes = [9 * CHUNK // 4 + 5, (64 << 10) // 4 - 1, (64 << 10) // 4 + 1]
    return [
        TensorRecord(TensorMeta(name=f"{kind}.{i}", dtype="float32", shape=(n,), role="weight"), _floats(n, i))
        for i, n in enumerate(sizes)
    ]


def changed(recs: list[TensorRecord]) -> list[TensorRecord]:
    out = []
    for r in recs:
        arr = np.frombuffer(r.data, dtype=np.uint8).copy()
        arr[::5] ^= 0x21
        out.append(TensorRecord(r.meta, arr.tobytes()))
    return out


@pytest.mark.usefixtures("identity_zstd")
@pytest.mark.parametrize("kind", ["tiny", "large"])
@pytest.mark.parametrize("mode", ["plain", "delta"])
def test_the_archive_is_the_same_bytes_at_every_thread_count_and_as_main_wrote_it(
    tmp_path: Path, kind: str, mode: str
) -> None:
    recs = tensors(kind)
    write_archive(tmp_path / "base.jbr", changed(recs), chunk_size=CHUNK, threads=2)
    delta = CodecChoice(codec_id="xor-delta/1", fallback=CodecChoice(codec_id="bytegroup-zstd/1"))
    assign = UniformAssigner(delta) if mode == "delta" else DefaultAssigner()
    digests = {}
    with Archive.open(tmp_path / "base.jbr") as base:
        for threads in (1, 2, 8):
            path = tmp_path / f"{threads}.jbr"
            bases = base if mode == "delta" else None
            write_archive(path, recs, assign=assign, chunk_size=CHUNK, threads=threads, base=bases)
            digests[threads] = hashlib.sha256(path.read_bytes()).hexdigest()
            with Archive.open(path, base=bases) as ar:
                ar.verify(threads=threads)
                assert [ar.read(r.meta.name, threads=threads) for r in recs[:3]] == [bytes(r.data) for r in recs[:3]]
    assert digests == dict.fromkeys((1, 2, 8), DIGESTS[kind, mode])
