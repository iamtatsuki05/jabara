"""Checkpoint file formats and their registry. See DESIGN.md, "Checkpoint file formats"."""

from __future__ import annotations

from typing import NamedTuple

from jabara.formats.base import CheckpointFormat, Split, TensorBytes
from jabara.formats.coreml import CoreMl
from jabara.formats.flax_msgpack import FlaxMsgpack
from jabara.formats.gguf import Gguf
from jabara.formats.hdf5 import Hdf5, Keras
from jabara.formats.mindspore import MindSpore
from jabara.formats.npy import Npy, Npz
from jabara.formats.onnx import Onnx, OnnxData
from jabara.formats.registry import (
    directory_patterns,
    file_patterns,
    format_in_directory,
    format_of_file,
    format_of_kind,
    formats,
    register_format,
)
from jabara.formats.safetensors import Safetensors
from jabara.formats.tensorflow import TensorFlow
from jabara.formats.torch_zip import TorchZip


class Unsupported(NamedTuple):
    """A checkpoint format Jabara does not take, and why."""

    framework: str
    files: str
    reason: str


#: The formats people ask about that no entry takes, for the reference page.
UNSUPPORTED: tuple[Unsupported, ...] = (
    Unsupported(
        "JAX: Orbax, TensorStore",
        "a directory of zarr or OCDBT files",
        "Orbax compresses every chunk of every array with zstd, with OCDBT or without, and spreads them over many files",
    ),
    Unsupported("PaddlePaddle", "*.pdparams, *.pdopt", "a plain pickle, whose arrays are found only by running it"),
    Unsupported(
        "ONNX, external data under another name",
        "a file the model names, other than <model>.onnx.data or <model>.onnx_data",
        "only the model says where its tensors sit, and Jabara finds the model by the data file's name",
    ),
    Unsupported(
        "Core ML (neural network)",
        "*.mlmodel",
        "the weights sit inside the specification's many layer messages, which only Core ML's schema tells apart",
    ),
    Unsupported(
        "TensorRT",
        "*.engine, *.plan",
        "an engine serialized for one GPU model and TensorRT version, in a layout that NVIDIA does not publish",
    ),
    Unsupported(
        "PyTorch Distributed Checkpoint",
        "*.distcp, .metadata",
        "one zip per tensor written back to back, and a .metadata file that only pickle.load reads",
    ),
    Unsupported(
        "NumPy (np.savez_compressed)",
        "*.npz with compressed members",
        "deflating a member again gives the original bytes only with the same zlib build",
    ),
    Unsupported("PyTorch before 1.6", "*.pt, *.pth", "a plain pickle, which Jabara does not run"),
)

__all__ = [
    "UNSUPPORTED",
    "CheckpointFormat",
    "CoreMl",
    "FlaxMsgpack",
    "Gguf",
    "Hdf5",
    "Keras",
    "MindSpore",
    "Npy",
    "Npz",
    "Onnx",
    "OnnxData",
    "Safetensors",
    "Split",
    "TensorBytes",
    "TensorFlow",
    "TorchZip",
    "Unsupported",
    "directory_patterns",
    "file_patterns",
    "format_in_directory",
    "format_of_file",
    "format_of_kind",
    "formats",
    "register_format",
]
