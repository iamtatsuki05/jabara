"""A checkpoint file format: NumPy's .npy, a text header and then the bytes of one array."""

import tempfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from numpy.lib import format as npy
from pydantic import JsonValue

from jabara.errors import ArchiveFormatError
from jabara.files import compress_file, decompress_file
from jabara.formats import CheckpointFormat, Split, register_format
from jabara.types import TensorMeta, TensorRecord


@register_format
class Npy(CheckpointFormat):
    kind = "npy-example"
    names = ("*.npy",)
    in_directory = ("*.npy",)
    frameworks = (("NumPy", "*.npy"),)

    def split(self, path: Path) -> Split:
        with path.open("rb") as f:
            read = npy.read_array_header_1_0 if npy.read_magic(f) == (1, 0) else npy.read_array_header_2_0
            shape, _, dtype = read(f)  # the header is a Python literal, read without eval or pickle
            start = f.tell()
        if dtype.hasobject or dtype.byteorder == ">":
            raise ArchiveFormatError(f"{path}: an array of Python objects or big-endian items")
        raw = path.read_bytes()
        record = TensorRecord(TensorMeta(name="array", dtype=dtype.name, shape=shape), raw[start:])
        return Split([record], {"header": raw[:start].hex()})

    def join(
        self, source: dict[str, JsonValue], remainder: bytes, tensors: Iterable[bytes], out: Path, *, exact: bool
    ) -> None:
        out.write_bytes(bytes.fromhex(str(source["header"])) + b"".join(tensors))


weights = np.random.default_rng(0).standard_normal((64, 64)).astype("<f4")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "weights.npy"
    np.save(path, weights)
    original = path.read_bytes()
    compress_file(path)
    decompress_file(path.with_name("weights.npy.jbr"))
    assert path.read_bytes() == original
