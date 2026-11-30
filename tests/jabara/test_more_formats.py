"""NumPy, GGUF, and HDF5 (Keras) files: each comes back byte for byte, and what Jabara cannot restore is refused."""

from __future__ import annotations

import hashlib
import importlib
import io
import os
import struct
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from jabara.assign import CodecChoice, UniformAssigner
from jabara.container import Archive
from jabara.errors import ArchiveFormatError, MissingDependencyError
from jabara.files import REMAINDER, SUFFIX, compress_dir, compress_file, decompress_file

QUANT = UniformAssigner(CodecChoice(codec_id="quant8-linear/1", fallback=CodecChoice(codec_id="zstd/1")))
rng = np.random.default_rng(0)


class Payload:
    """Unpickling this would create the directory `marker`."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return os.mkdir, (str(self.marker),)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def round_trip(path: Path) -> dict[str, tuple[str, tuple[int, ...], str]]:
    """Compress and decompress `path`; assert it comes back byte for byte; return each tensor's dtype, shape, role."""
    before = sha(path)
    compress_file(path)
    archive = path.with_name(path.name + SUFFIX)
    with Archive.open(archive) as opened:
        opened.verify()
        metas = {n: opened.meta(n) for n in opened.names() if n != REMAINDER}
    decompress_file(archive)
    assert sha(path) == before
    return {n: (m.dtype, tuple(m.shape), m.role) for n, m in metas.items()}


@pytest.mark.parametrize(
    "array",
    [
        rng.standard_normal((16, 8)).astype("<f4"),
        np.arange(12, dtype="<i8").reshape(3, 4),
        np.asfortranarray(rng.standard_normal((4, 6))),
        np.float16(1.5) * np.ones(()),
        np.arange(5, dtype=">f4"),  # big-endian: kept as bytes
        np.zeros(0, dtype="<f4"),
    ],
    ids=["float32", "int64", "fortran", "scalar", "big-endian", "empty"],
)
def test_a_npy_file_comes_back_byte_for_byte(array: np.ndarray, tmp_path: Path) -> None:
    path = tmp_path / "array.npy"
    np.save(path, array)
    ((dtype, shape, role),) = round_trip(path).values()
    if array.dtype.byteorder == ">":
        assert (dtype, role) == ("uint8", "other")
    else:
        assert (shape, role) == (array.shape, "weight" if array.dtype.kind == "f" else "other")


def test_a_npy_file_in_header_version_2_comes_back(tmp_path: Path) -> None:
    path = tmp_path / "array.npy"
    with path.open("wb") as f:
        np.lib.format.write_array(f, np.arange(8, dtype="<f8"), version=(2, 0))
    assert round_trip(path) == {"array": ("float64", (8,), "weight")}


def test_an_object_array_is_kept_as_bytes_and_never_unpickled(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    path = tmp_path / "objects.npy"
    np.save(path, np.array([Payload(marker), 1], dtype=object), allow_pickle=True)
    assert round_trip(path)["array"][0::2] == ("uint8", "other")
    assert not marker.exists()


def test_a_npz_file_comes_back_byte_for_byte(tmp_path: Path) -> None:
    path = tmp_path / "weights.npz"
    np.savez(path, w=rng.standard_normal((32, 16)).astype("<f4"), b=np.zeros(16, "<f4"), step=np.int64(3))
    assert round_trip(path) == {
        "b": ("float32", (16,), "weight"),
        "step": ("int64", (), "other"),
        "w": ("float32", (32, 16), "weight"),
    }


def test_a_lossy_npz_comes_back_as_a_zip_that_numpy_reads(tmp_path: Path) -> None:
    path = tmp_path / "weights.npz"
    w = rng.standard_normal((32, 16)).astype("<f4")
    np.savez(path, w=w)
    compress_file(path, assign=QUANT, allow_lossy=True)
    with Archive.open(path.with_name(path.name + SUFFIX)) as archive:
        (err,) = [t.max_abs_err for t in archive.stats() if t.max_abs_err is not None]
    decompress_file(path.with_name(path.name + SUFFIX))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
    back = np.load(path)["w"]
    assert float(np.abs(back - w).max()) <= err
    assert not np.array_equal(back, w)


def test_a_compressed_npz_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "weights.npz"
    np.savez_compressed(path, w=np.ones(64, "<f4"))
    before = sha(path)
    with pytest.raises(ArchiveFormatError, match=r"np\.savez_compressed deflates its members"):
        compress_file(path)
    assert sha(path) == before


def gguf(path: Path, tensors: list[tuple[str, int, tuple[int, ...], bytes]], *, alignment: int = 32) -> None:
    """A GGUF version 3 file with one string key, the alignment, and `tensors` as (name, GGML type, GGUF dims, data)."""

    def string(text: str) -> bytes:
        return struct.pack("<Q", len(text)) + text.encode()

    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 2)
    head += string("general.architecture") + struct.pack("<I", 8) + string("llama")
    head += string("general.alignment") + struct.pack("<II", 4, alignment)
    offset, data = 0, b""
    for name, kind, dims, payload in tensors:
        head += string(name) + struct.pack(f"<I{len(dims)}Q", len(dims), *dims) + struct.pack("<IQ", kind, offset)
        padded = payload + b"\0" * (-len(payload) % alignment)
        data += padded
        offset += len(padded)
    head += b"\0" * (-len(head) % alignment)
    path.write_bytes(head + data)


def test_a_gguf_file_comes_back_byte_for_byte(tmp_path: Path) -> None:
    path = tmp_path / "model.gguf"
    f32 = rng.standard_normal((4, 8)).astype("<f4")
    f16 = rng.standard_normal(16).astype("<f2")
    q8 = rng.integers(0, 256, 34 * 2, dtype=np.uint8).tobytes()  # two Q8_0 blocks of 32 values
    gguf(
        path, [("tok_embd.weight", 0, (8, 4), f32.tobytes()), ("norm", 1, (16,), f16.tobytes()), ("ffn", 8, (64,), q8)]
    )
    tensors = round_trip(path)
    assert tensors["tok_embd.weight"] == ("float32", (4, 8), "weight")
    assert tensors["norm"] == ("float16", (16,), "weight")
    assert tensors["ffn"][0::2] == ("uint8", "other")


@pytest.mark.parametrize("damage", ["truncated", "version 1", "past the end"])
def test_a_damaged_gguf_file_is_refused(damage: str, tmp_path: Path) -> None:
    path = tmp_path / "model.gguf"
    gguf(path, [("w", 0, (8,), np.ones(8, "<f4").tobytes())])
    raw = path.read_bytes()
    if damage == "truncated":
        raw = raw[:40]
    elif damage == "version 1":
        raw = raw[:4] + struct.pack("<I", 1) + raw[8:]
    else:
        raw = raw[:-16]
    path.write_bytes(raw)
    with pytest.raises(ArchiveFormatError):
        compress_file(path)
    assert path.read_bytes() == raw


def test_the_new_formats_are_not_taken_from_a_directory(tmp_path: Path) -> None:
    np.save(tmp_path / "a.npy", np.ones(4))
    np.savez(tmp_path / "b.npz", x=np.ones(4))
    gguf(tmp_path / "c.gguf", [("w", 0, (4,), np.ones(4, "<f4").tobytes())])
    (tmp_path / "model.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
    assert [Path(i.path).name for i in compress_dir(tmp_path)] == ["model.safetensors.jbr"]
    assert {p.name for p in tmp_path.iterdir()} == {"a.npy", "b.npz", "c.gguf", "model.safetensors.jbr"}


try:
    h5py: Any = importlib.import_module("h5py")
except ImportError:  # no wheel for this Python yet (see pyproject.toml)
    h5py = None
needs_h5py = pytest.mark.skipif(h5py is None, reason="h5py is not installed")


def keras_weights(file: object) -> None:
    """The layout of Keras 3's model.weights.h5: layers/<name>/vars/<i> and optimizer/vars/<i>."""
    with h5py.File(file, "w") as f:
        dense = f.create_group("layers/dense/vars")
        dense.create_dataset("0", data=rng.standard_normal((8, 16)).astype("<f4"))
        dense.create_dataset("1", data=np.zeros(16, "<f4"))
        f.create_group("optimizer/vars").create_dataset("0", data=np.ones((8, 16), "<f4"))


@needs_h5py
def test_an_hdf5_weights_file_comes_back_byte_for_byte(tmp_path: Path) -> None:
    path = tmp_path / "model.weights.h5"
    keras_weights(path)
    assert round_trip(path) == {
        "layers/dense/vars/0": ("float32", (8, 16), "weight"),
        "layers/dense/vars/1": ("float32", (16,), "weight"),
        "optimizer/vars/0": ("float32", (8, 16), "other"),
    }


@needs_h5py
def test_a_chunked_or_compressed_dataset_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "model.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("w", data=np.ones((64, 64), "<f4"), chunks=(16, 16), compression="gzip")
    before = sha(path)
    with pytest.raises(ArchiveFormatError, match="chunked, compressed, or stored elsewhere"):
        compress_file(path)
    assert sha(path) == before


def keras_file(path: Path) -> None:
    weights = io.BytesIO()
    keras_weights(weights)
    with zipfile.ZipFile(path, "w") as z:  # stored, as Keras writes it
        z.writestr("metadata.json", '{"keras_version": "3.15.1"}')
        z.writestr("config.json", '{"class_name": "Sequential"}')
        z.writestr("model.weights.h5", weights.getvalue())


@needs_h5py
def test_a_keras_file_comes_back_byte_for_byte(tmp_path: Path) -> None:
    path = tmp_path / "model.keras"
    keras_file(path)
    assert set(round_trip(path)) == {"layers/dense/vars/0", "layers/dense/vars/1", "optimizer/vars/0"}


@needs_h5py
def test_a_lossy_keras_file_comes_back_as_a_zip_with_readable_weights(tmp_path: Path) -> None:
    path = tmp_path / "model.keras"
    keras_file(path)
    with zipfile.ZipFile(path) as z, h5py.File(io.BytesIO(z.read("model.weights.h5"))) as f:
        before = f["layers/dense/vars/0"][()]
    compress_file(path, assign=QUANT, allow_lossy=True)
    decompress_file(path.with_name(path.name + SUFFIX))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        with h5py.File(io.BytesIO(z.read("model.weights.h5"))) as f:
            after = f["layers/dense/vars/0"][()]
    assert after.shape == before.shape
    assert float(np.abs(after - before).max()) < 0.05


@needs_h5py
def test_without_h5py_an_hdf5_file_is_refused_with_the_extra_to_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "model.weights.h5"
    keras_weights(path)
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(MissingDependencyError, match=r"pip install 'jabara\[hdf5\]'"):
        compress_file(path)
    assert path.exists()
