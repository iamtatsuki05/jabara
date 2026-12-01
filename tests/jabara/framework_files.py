"""Writers of TensorFlow, MindSpore, ONNX, Core ML, and Flax files, without the frameworks, for the tests of their
formats.

Each writes the layout that the framework writes (checked once against TensorFlow 2.22, MindSpore 2.11, onnx 1.23,
coremltools 9.0, and Flax 0.12, which read these files), with only the fields that the formats' readers and the
frameworks' loaders need.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# ---- the protocol buffer wire format


def varint(n: int) -> bytes:
    out = bytearray()
    while True:
        out.append((n & 0x7F) | (0x80 if n > 0x7F else 0))
        n >>= 7
        if not n:
            return bytes(out)


def field(number: int, value: int | bytes) -> bytes:
    """A varint field for an int, a length-delimited one for bytes."""
    if isinstance(value, int):
        return varint(number << 3) + varint(value)
    return varint(number << 3 | 2) + varint(len(value)) + value


# ---- ONNX

ONNX_DTYPES = {"float32": 1, "uint8": 2, "int64": 7, "float16": 10, "float64": 11, "bfloat16": 16}


def onnx_tensor(name: str, array: NDArray[np.generic], *, external: tuple[str, int] | None = None) -> bytes:
    """A TensorProto with `raw_data`, or with its bytes in the file `external[0]` at offset `external[1]`."""
    out = (
        b"".join(field(1, d) for d in array.shape) + field(2, ONNX_DTYPES[array.dtype.name]) + field(8, name.encode())
    )
    if external is None:
        return out + field(9, array.tobytes())
    location, offset = external
    for key, value in (("location", location), ("offset", str(offset)), ("length", str(array.nbytes))):
        out += field(13, field(1, key.encode()) + field(2, value.encode()))
    return out + field(14, 1)


def onnx_model(path: Path, initializers: list[bytes]) -> None:
    """A ModelProto whose graph has one Identity node and these initializers."""
    node = field(1, b"w") + field(2, b"y") + field(4, b"Identity")
    graph = field(1, node) + field(2, b"g") + b"".join(field(5, t) for t in initializers)
    graph += field(12, field(1, b"y"))  # an output, named only
    path.write_bytes(field(1, 8) + field(2, b"jabara-tests") + field(7, graph) + field(8, field(2, 17)))


# ---- MindSpore

MS_TYPES = {"float32": "Float32", "float16": "Float16", "int32": "Int32", "bfloat16": "BFloat16"}


def mindspore_value(tag: str, dtype: str, dims: tuple[int, ...], content: bytes) -> bytes:
    tensor = b"".join(field(1, d) for d in dims) + field(2, dtype.encode()) + field(3, content)
    return field(1, field(1, tag.encode()) + field(2, tensor))


def mindspore_checkpoint(path: Path, params: dict[str, NDArray[np.generic]], *, crc: bool = False) -> None:
    """What `mindspore.save_checkpoint` writes: one value per parameter, then with `crc` the CRC-32 trailer."""
    body = b"".join(mindspore_value(t, MS_TYPES[a.dtype.name], a.shape, a.tobytes()) for t, a in params.items())
    if crc:
        body += b"crc_num" + zlib.crc32(body).to_bytes(10, "big")
    path.write_bytes(body)


# ---- TensorFlow

TF_DTYPES = {"float32": 1, "int64": 9, "float16": 19, "bfloat16": 14}
_CRC32C = [0] * 256
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ 0x82F63B78 if _c & 1 else _c >> 1
    _CRC32C[_i] = _c


def masked_crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc = _CRC32C[(crc ^ b) & 0xFF] ^ (crc >> 8)
    crc ^= 0xFFFFFFFF
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def table_block(entries: list[tuple[bytes, bytes]]) -> bytes:
    """A block of whole keys (no prefix sharing) with one restart point, as a LevelDB table stores it."""
    body = b"".join(varint(0) + varint(len(k)) + varint(len(v)) + k + v for k, v in entries)
    return body + (0).to_bytes(4, "little") + (1).to_bytes(4, "little")


def table(blocks: list[tuple[bytes, bytes]], *, block_type: int = 0, repeat: int = 1) -> bytes:
    """A LevelDB table of these data blocks, each (its last key, the block), listed `repeat` times in the index block,
    with its trailer: `block_type` (0, uncompressed) and the masked CRC32C."""
    out = b""

    def add(block: bytes, kind: int = 0) -> bytes:
        nonlocal out
        handle = varint(len(out)) + varint(len(block))
        out += block + bytes([kind]) + masked_crc32c(block + bytes([kind])).to_bytes(4, "little")
        return handle

    handles = [(key, add(block, block_type)) for key, block in blocks]
    meta_index = add(table_block([]))
    index = add(table_block([entry for entry in handles for _ in range(repeat)]))
    footer = meta_index + index
    return out + footer + b"\x00" * (40 - len(footer)) + (0xDB4775248B80FB57).to_bytes(8, "little")


def tf_header(shards: int = 1, *, big_endian: bool = False) -> bytes:
    """A BundleHeaderProto: the number of shards, the byte order, and version 1."""
    return field(1, shards) + (field(2, 1) if big_endian else b"") + field(3, field(1, 1))


def tf_checkpoint(prefix: Path, tensors: dict[str, tuple[NDArray[np.generic], int]], shards: int = 1) -> None:
    """`prefix.index` and `prefix.data-0000N-of-0000M`: each tensor (array, shard) back to back in its shard."""
    data = [b""] * shards
    entries = [(b"", tf_header(shards))]
    for name, (array, shard) in sorted(tensors.items()):
        payload = array.tobytes()
        shape = b"".join(field(2, field(1, d)) for d in array.shape)
        entry = field(1, TF_DTYPES[array.dtype.name]) + field(2, shape) + field(3, shard)
        entry += field(4, len(data[shard])) + field(5, len(payload))
        entry += b"\x35" + masked_crc32c(payload).to_bytes(4, "little")  # field 6, fixed32
        entries.append((name.encode(), entry))
        data[shard] += payload
    for i, payload in enumerate(data):
        prefix.with_name(f"{prefix.name}.data-{i:05d}-of-{shards:05d}").write_bytes(payload)
    prefix.with_name(prefix.name + ".index").write_bytes(table([(entries[-1][0], table_block(entries))]))


# ---- Core ML

COREML_DTYPES = {"float16": 1, "float32": 2, "uint8": 3, "int8": 4}


def coreml_weights(path: Path, blobs: list[NDArray[np.generic]]) -> list[int]:
    """A `weight.bin` of version 2 with these blobs; returns the offset of each blob's record, by which the program
    names the blob."""
    out = bytearray(len(blobs).to_bytes(4, "little") + (2).to_bytes(4, "little") + bytes(56))
    offsets = []
    for blob in blobs:
        offset = len(out) + 64
        record = (0xDEADBEEF).to_bytes(4, "little") + COREML_DTYPES[blob.dtype.name].to_bytes(4, "little")
        record += blob.nbytes.to_bytes(8, "little") + offset.to_bytes(8, "little")
        out += record + bytes(64 - len(record)) + blob.tobytes()
        out += bytes(-len(out) % 64)
        offsets.append(offset - 64)
    path.write_bytes(bytes(out))
    return offsets


# ---- Flax msgpack


def _sized(small: range, codes: tuple[int, ...], n: int) -> bytes:
    """The type byte and length of a msgpack value of length `n`: one byte when it fits `small`, else the first of
    `codes` (lengths of 1, 2, 4 bytes, or 2, 4 bytes) whose length holds it."""
    if n < len(small):
        return bytes([small.start + n])
    sizes = (1, 2, 4)[-len(codes) :]
    code, size = next((c, z) for c, z in zip(codes, sizes, strict=True) if n < 1 << 8 * z)
    return bytes([code]) + n.to_bytes(size, "big")


def msgpack(value: object) -> bytes:
    """msgpack of maps, lists, strings, non-negative integers, bytes, and arrays as Flax writes them: extension type 1
    holding msgpack of (shape, dtype name, bytes). An array is a NumPy array or such a tuple."""
    if isinstance(value, dict):
        return _sized(range(0x80, 0x90), (0xDE, 0xDF), len(value)) + b"".join(
            msgpack(k) + msgpack(v) for k, v in value.items()
        )
    if isinstance(value, list):
        return _sized(range(0x90, 0xA0), (0xDC, 0xDD), len(value)) + b"".join(msgpack(v) for v in value)
    if isinstance(value, str):
        return _sized(range(0xA0, 0xC0), (0xD9, 0xDA, 0xDB), len(value.encode())) + value.encode()
    if isinstance(value, bool):
        return b"\xc3" if value else b"\xc2"
    if isinstance(value, int):
        if value < 0x80:
            return bytes([value])
        size = next(z for z in (1, 2, 4, 8) if value < 1 << 8 * z)
        return bytes([{1: 0xCC, 2: 0xCD, 4: 0xCE, 8: 0xCF}[size]]) + value.to_bytes(size, "big")
    if isinstance(value, bytes):
        return _sized(range(0), (0xC4, 0xC5, 0xC6), len(value)) + value
    if isinstance(value, np.ndarray):
        value = (value.shape, value.dtype.name, value.tobytes())
    if isinstance(value, tuple):  # an array: (shape, dtype name, bytes), for a dtype NumPy lacks such as bfloat16
        shape, dtype, data = value
        payload = msgpack([list(shape), dtype, data])
        fixext = {1: 0xD4, 2: 0xD5, 4: 0xD6, 8: 0xD7, 16: 0xD8}.get(len(payload))  # as msgpack-python writes it
        head = bytes([fixext]) if fixext else _sized(range(0), (0xC7, 0xC8, 0xC9), len(payload))
        return head + b"\x01" + payload
    raise TypeError(type(value))
