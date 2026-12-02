"""NumPy, GGUF, and HDF5 (Keras) files: each comes back byte for byte, and what Jabara cannot restore is refused."""

from __future__ import annotations

import hashlib
import importlib
import io
import os
import struct
import sys
import zipfile
from math import prod
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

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
def test_a_npy_file_comes_back_byte_for_byte(array: NDArray[Any], tmp_path: Path) -> None:
    path = tmp_path / "array.npy"
    np.save(path, array)
    ((dtype, shape, role),) = round_trip(path).values()
    if array.dtype.byteorder == ">":
        assert (dtype, role) == ("uint8", "other")
    else:
        fortran = array.ndim > 1 and array.flags.f_contiguous and not array.flags.c_contiguous
        assert (shape, role) == (array.shape, "weight" if array.dtype.kind == "f" and not fortran else "other")


def test_a_npy_file_in_header_version_2_comes_back(tmp_path: Path) -> None:
    path = tmp_path / "array.npy"
    header = b"{'descr': '<f8', 'fortran_order': False, 'shape': (8,), }"
    header += b" " * (-(len(header) + 13) % 64) + b"\n"  # version 2: a 4-byte header length
    path.write_bytes(
        b"\x93NUMPY\x02\x00" + len(header).to_bytes(4, "little") + header + np.arange(8, dtype="<f8").tobytes()
    )
    assert np.array_equal(np.load(path), np.arange(8, dtype="<f8"))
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


def test_a_gguf_file_of_metadata_alone_comes_back(tmp_path: Path) -> None:
    path = tmp_path / "vocab.gguf"
    gguf(path, [])
    assert round_trip(path) == {}


@pytest.mark.parametrize(
    "header",
    [
        b"{'descr': '<f4', 'fortran_order': False, 'shape': (1e999,), }",
        b"{'descr': '<f4', 'fortran_order': False, 'shape': (-1,), }",
        b"{'descr': " + b"[" * 2000 + b"]" * 2000 + b"}",
    ],
    ids=["infinite", "negative", "deep"],
)
def test_a_hostile_npy_header_is_refused_or_kept_as_bytes(header: bytes, tmp_path: Path) -> None:
    path = tmp_path / "array.npy"
    padded = header + b" " * (-(len(header) + 11) % 64) + b"\n"
    raw = b"\x93NUMPY\x01\x00" + len(padded).to_bytes(2, "little") + padded + b"\0" * 4
    path.write_bytes(raw)
    try:
        assert round_trip(path)["array"][0::2] == ("uint8", "other")
    except ArchiveFormatError:
        assert path.read_bytes() == raw


def npy_v2(shape: tuple[int, ...], *, pad_to: int = 0) -> bytes:
    """A version-2 `.npy` file of a float32 array of zeros, its header padded with spaces to at least `pad_to` bytes."""
    header = repr({"descr": "<f4", "fortran_order": False, "shape": shape}).encode("latin1")
    header += b" " * max(pad_to - len(header) - 1, 0)
    header += b" " * (-(len(header) + 13) % 64) + b"\n"
    return b"\x93NUMPY\x02\x00" + len(header).to_bytes(4, "little") + header + bytes(4 * prod(shape))


# NumPy refuses more than 64 dimensions (NPY_MAXDIMS in 2.x; 1.26 refuses more than 32), and np.load refuses a
# header over 10000 characters unless the caller lifts its max_header_size. Jabara refuses a header over 64 KiB.
@pytest.mark.parametrize(
    ("raw", "error"),
    [
        pytest.param(npy_v2((1,) * 65), "65 dimensions", id="65-dims"),
        pytest.param(npy_v2((1,) * 100_000), "header of", id="100000-dims"),
        pytest.param(npy_v2((4,), pad_to=64 * 1024 + 1), "header of", id="header-over-64-KiB"),
    ],
)
def test_a_npy_header_numpy_would_not_read_is_refused(raw: bytes, error: str, tmp_path: Path) -> None:
    path = tmp_path / "array.npy"
    path.write_bytes(raw)
    with pytest.raises(ArchiveFormatError, match=error):
        compress_file(path)
    assert path.read_bytes() == raw
    assert not path.with_name(path.name + SUFFIX).exists()


def test_a_npz_member_with_an_oversized_header_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "weights.npz"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr("ok.npy", npy_v2((4,)))
        z.writestr("big.npy", npy_v2((4,), pad_to=1 << 20))
    with pytest.raises(ArchiveFormatError, match=r"big has a \.npy header of"):
        compress_file(path)


def numpy_max_dims() -> int:
    """The most dimensions the installed NumPy makes an array of: 32 before NumPy 2, 64 from it."""
    for n in range(64, 0, -1):
        try:
            np.empty((1,) * n)
        except ValueError:
            continue
        return n
    raise AssertionError("NumPy makes no array")


def test_the_largest_npy_header_np_load_reads_comes_back(tmp_path: Path) -> None:
    path = tmp_path / "array.npy"
    dims = numpy_max_dims()
    path.write_bytes(npy_v2((1,) * dims, pad_to=10_000 - 64))
    assert np.load(path).shape == (1,) * dims  # np.load's default max_header_size is 10000
    assert round_trip(path) == {"array": ("float32", (1,) * dims, "weight")}


def test_a_64_dimension_npy_file_comes_back_whatever_numpy_is_installed(tmp_path: Path) -> None:
    path = tmp_path / "array.npy"
    path.write_bytes(npy_v2((1,) * 64))  # written by hand: NumPy 1 cannot make such an array, NumPy 2 can
    assert round_trip(path) == {"array": ("float32", (1,) * 64, "weight")}


def test_a_header_np_load_reads_only_when_trusted_comes_back(tmp_path: Path) -> None:
    path = tmp_path / "array.npy"
    path.write_bytes(npy_v2((3,), pad_to=64 * 1024 - 128))  # under 64 KiB after the 64-byte alignment
    with pytest.raises(ValueError, match="max_header_size"):
        np.load(path)
    assert np.load(path, max_header_size=64 * 1024).shape == (3,)
    assert round_trip(path) == {"array": ("float32", (3,), "weight")}


def test_a_fortran_order_array_gets_no_role_that_invites_a_lossy_codec(tmp_path: Path) -> None:
    path = tmp_path / "array.npy"
    np.save(path, np.asfortranarray(rng.standard_normal((4, 6)).astype("<f4")))
    assert round_trip(path) == {"array": ("float32", (4, 6), "other")}


def test_a_damaged_zip_of_any_kind_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "weights.npz"
    np.savez(path, w=np.ones(8, "<f4"))
    raw = bytearray(path.read_bytes())
    at = raw.rfind(b"PK\x01\x02")
    raw[at + 6] = 0xFF  # "version needed to extract": zipfile raises NotImplementedError for it
    path.write_bytes(bytes(raw))
    with pytest.raises(ArchiveFormatError):
        compress_file(path)
    assert path.read_bytes() == bytes(raw)


@needs_h5py
def test_a_damaged_hdf5_file_is_refused_in_one_error(tmp_path: Path) -> None:
    path = tmp_path / "model.weights.h5"
    keras_weights(path)
    raw = bytearray(path.read_bytes())
    for at in range(96, 2048, 7):  # metadata after the superblock: h5py raises whatever it raises
        raw[at] ^= 0xFF
    path.write_bytes(bytes(raw))
    try:
        compress_file(path)
    except ArchiveFormatError:
        assert path.read_bytes() == bytes(raw)
    else:  # the damage missed every structure h5py reads: the file still comes back as it was
        decompress_file(path.with_name(path.name + SUFFIX))
        assert path.read_bytes() == bytes(raw)


@needs_h5py
def test_legacy_keras_optimizer_weights_get_the_role_other(tmp_path: Path) -> None:
    path = tmp_path / "model.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("model_weights/dense/kernel", data=np.ones((4, 4), "<f4"))
        f.create_dataset("optimizer_weights/Adam/m", data=np.ones((4, 4), "<f4"))
    assert round_trip(path) == {
        "model_weights/dense/kernel": ("float32", (4, 4), "weight"),
        "optimizer_weights/Adam/m": ("float32", (4, 4), "other"),
    }
