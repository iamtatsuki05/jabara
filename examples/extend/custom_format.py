"""A checkpoint file format: NumPy's .npy, a text header and then the bytes of one array."""

import ast
import tempfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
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
        raw = path.read_bytes()
        if raw[:6] != b"\x93NUMPY":
            raise ArchiveFormatError(f"{path}: not a .npy file")
        size = 2 if raw[6] == 1 else 4  # the header length is a uint16 in version 1, a uint32 later
        start = 8 + size + int.from_bytes(raw[8 : 8 + size], "little")
        header = ast.literal_eval(raw[8 + size : start].decode("latin1"))  # a Python literal: no code runs
        dtype = np.dtype(header["descr"])
        if dtype.hasobject or dtype.byteorder == ">":
            raise ArchiveFormatError(f"{path}: an array of Python objects or big-endian items")
        record = TensorRecord(TensorMeta(name="array", dtype=dtype.name, shape=header["shape"]), raw[start:])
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
