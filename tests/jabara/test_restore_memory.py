"""A restore holds the chunks in flight, never a whole tensor.

Measured as the bytes `tracemalloc` traces (Python objects and NumPy buffers), not resident size, so the bound does not
move with the platform or the allocator. The bound, 0.75 of one tensor, leaves room for the two 16 MiB blocks in which
`archive_differs` reads the source to checksum it.
"""

from __future__ import annotations

import json
import shutil
import tracemalloc
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from jabara.container import write_archive
from jabara.files import archive_differs, decompress_file
from jabara.types import TensorMeta, TensorRecord

TENSOR = 64 << 20
CHUNK = 256 << 10


def _checkpoint(directory: Path, count: int) -> tuple[Path, Path]:
    """A safetensors file of `count` adjacent float32 tensors of `TENSOR` bytes each, and its archive written in
    chunks of `CHUNK` bytes."""
    directory.mkdir()
    rng = np.random.default_rng(count)
    records = [
        TensorRecord(TensorMeta(name=f"t{i}", dtype="float32", shape=(TENSOR // 4,)), rng.bytes(TENSOR))
        for i in range(count)
    ]
    header = json.dumps(
        {
            r.meta.name: {"dtype": "F32", "shape": [TENSOR // 4], "data_offsets": [i * TENSOR, (i + 1) * TENSOR]}
            for i, r in enumerate(records)
        }
    ).encode()
    header += b" " * (-len(header) % 8)
    src = directory / "model.safetensors"
    src.write_bytes(len(header).to_bytes(8, "little") + header + b"".join(bytes(r.data) for r in records))
    archive = directory / "model.safetensors.jbr"
    write_archive(archive, records, source={"kind": "safetensors", "header": header.decode()}, chunk_size=CHUNK)
    return src, archive


@pytest.fixture(scope="module", params=[1, 2], ids=["one-tensor", "two-adjacent-tensors"])
def checkpoint(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return _checkpoint(tmp_path_factory.mktemp("memory") / f"{request.param}", request.param)


def _traced_peak(fn: Callable[[], object]) -> int:
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("threads", [1, 2, 8])
def test_decompress_holds_no_tensor_whole(tmp_path: Path, checkpoint: tuple[Path, Path], threads: int) -> None:
    src, archive = checkpoint
    copy = tmp_path / archive.name
    shutil.copyfile(archive, copy)
    peak = _traced_peak(lambda: decompress_file(copy, keep=True, threads=threads))
    assert (tmp_path / src.name).read_bytes() == src.read_bytes()
    assert peak < TENSOR * 3 // 4, f"traced {peak} bytes at the peak restoring tensors of {TENSOR} bytes"


@pytest.mark.parametrize("threads", [1, 2, 8])
def test_restore_check_holds_no_tensor_whole(checkpoint: tuple[Path, Path], threads: int) -> None:
    src, archive = checkpoint
    result: list[object] = []
    peak = _traced_peak(lambda: result.append(archive_differs(src, archive, threads=threads)))
    assert result == [None]
    assert peak < TENSOR * 3 // 4, f"traced {peak} bytes at the peak checking tensors of {TENSOR} bytes"
