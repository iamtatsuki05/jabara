"""TensorFlow, MindSpore, ONNX, Core ML, and Flax files, read without the frameworks: each comes back byte for byte, a name
that two formats share goes to the format whose file it is, and a damaged or hostile file is refused with
`ArchiveFormatError` and left as it was."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from jabara.assign import CodecChoice, UniformAssigner
from jabara.container import Archive
from jabara.errors import ArchiveFormatError, LossyNotAllowedError
from jabara.files import REMAINDER, SUFFIX, compress_dir, compress_file, decompress_file, load_records
from jabara.formats import format_of_file
from tests.jabara import framework_files as ff

QUANT = UniformAssigner(CodecChoice(codec_id="quant8-linear/1", fallback=CodecChoice(codec_id="zstd/1")))
rng = np.random.default_rng(0)
W = (rng.standard_normal((32, 16)) * 0.02).astype("<f4")
H = rng.standard_normal((8, 4)).astype("<f2")
STEP = np.arange(3, dtype="<i8")
Tensors = dict[str, tuple[str, tuple[int, ...], str]]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def round_trip(path: Path) -> tuple[str, Tensors]:
    """Compress and decompress `path`; assert it comes back byte for byte; return the archive's format and each
    tensor's dtype, shape, and role."""
    before = sha(path)
    compress_file(path)
    archive = path.with_name(path.name + SUFFIX)
    with Archive.open(archive) as opened:
        opened.verify()
        source = opened.index.source
        metas = {n: opened.meta(n) for n in opened.names() if n != REMAINDER}
    decompress_file(archive)
    assert sha(path) == before
    assert isinstance(source, dict)
    kind = source["kind"]
    assert isinstance(kind, str)
    return kind, {n: (m.dtype, tuple(m.shape), m.role) for n, m in metas.items()}


def lossy_round_trip(path: Path) -> dict[str, bytes]:
    """Compress `path` with 8-bit codes, decompress it, and return the bytes of each tensor read back from it."""
    compress_file(path, assign=QUANT, allow_lossy=True)
    decompress_file(path.with_name(path.name + SUFFIX))
    return {r.meta.name: bytes(r.data) for r in load_records(path)}


def assert_close(data: bytes, expected: NDArray[np.floating[Any]]) -> None:
    back = np.frombuffer(data, expected.dtype).reshape(expected.shape)
    assert 0 < float(np.abs(back - expected).max()) < 0.01


# ---- ONNX


def onnx_model(path: Path) -> None:
    ff.onnx_model(path, [ff.onnx_tensor("w", W), ff.onnx_tensor("h", H), ff.onnx_tensor("step", STEP)])


def test_an_onnx_model_comes_back_byte_for_byte(tmp_path: Path) -> None:
    path = tmp_path / "model.onnx"
    onnx_model(path)
    assert round_trip(path) == (
        "onnx",
        {"w": ("float32", (32, 16), "weight"), "h": ("float16", (8, 4), "weight"), "step": ("int64", (3,), "other")},
    )


def test_an_onnx_external_data_file_comes_back_byte_for_byte(tmp_path: Path) -> None:
    model = tmp_path / "model.onnx"
    w = ff.onnx_tensor("w", W, external=("model.onnx.data", 0))
    h = ff.onnx_tensor("h", H, external=("model.onnx.data", W.nbytes + 64))  # after a gap
    ff.onnx_model(model, [w, h])
    (tmp_path / "model.onnx.data").write_bytes(W.tobytes() + bytes(64) + H.tobytes())
    assert round_trip(tmp_path / "model.onnx.data") == (
        "onnx-data",
        {"w": ("float32", (32, 16), "weight"), "h": ("float16", (8, 4), "weight")},
    )
    assert round_trip(model) == ("onnx", {})  # the graph alone: all of it is the remainder


def test_an_onnx_data_file_needs_the_model_that_places_tensors_in_it(tmp_path: Path) -> None:
    data = tmp_path / "model.onnx_data"
    data.write_bytes(W.tobytes())
    with pytest.raises(ArchiveFormatError, match=r"there is no such model next to it"):
        compress_file(data)
    onnx_model(tmp_path / "model.onnx")  # its tensors are in the model itself
    with pytest.raises(ArchiveFormatError, match=r"the model places no tensor in this file"):
        compress_file(data)
    assert data.read_bytes() == W.tobytes()


def test_a_lossy_onnx_model_keeps_its_layout(tmp_path: Path) -> None:
    path = tmp_path / "model.onnx"
    onnx_model(path)
    assert_close(lossy_round_trip(path)["w"], W)


# ---- MindSpore


def test_a_mindspore_checkpoint_comes_back_byte_for_byte_with_optimizer_roles(tmp_path: Path) -> None:
    path = tmp_path / "net.ckpt"
    params = {
        "dense.weight": W,
        "moment1.dense.weight": W,
        "moment2.dense.weight": W,
        "global_step": np.array([7], dtype=np.int32),
    }
    ff.mindspore_checkpoint(path, params)
    assert round_trip(path) == (
        "mindspore",
        {
            "dense.weight": ("float32", (32, 16), "weight"),
            "moment1.dense.weight": ("float32", (32, 16), "adam_m"),
            "moment2.dense.weight": ("float32", (32, 16), "adam_v"),
            "global_step": ("int32", (1,), "other"),
        },
    )


def test_a_mindspore_parameter_cut_into_several_values_is_named_by_part(tmp_path: Path) -> None:
    path = tmp_path / "big.ckpt"
    rows = np.array_split(W, 3)  # as save_checkpoint cuts a parameter of more than 512 MiB
    path.write_bytes(b"".join(ff.mindspore_value("embed", "Float32", W.shape, r.tobytes()) for r in rows))
    assert round_trip(path) == (
        "mindspore",
        {f"embed/{i}": ("float32", (r.size,), "weight") for i, r in enumerate(rows)},
    )


def test_a_mindspore_checkpoint_with_a_crc_comes_back_only_losslessly(tmp_path: Path) -> None:
    path = tmp_path / "net.ckpt"
    ff.mindspore_checkpoint(path, {"w": W}, crc=True)
    assert round_trip(path) == ("mindspore", {"w": ("float32", (32, 16), "weight")})
    with pytest.raises(LossyNotAllowedError, match=r"crc_check=True.*codec quant8-linear/1 is lossy"):
        compress_file(path, assign=QUANT, allow_lossy=True)
    assert not path.with_name(path.name + SUFFIX).exists()


def test_a_lossy_mindspore_checkpoint_keeps_its_layout(tmp_path: Path) -> None:
    path = tmp_path / "net.ckpt"
    ff.mindspore_checkpoint(path, {"w": W})
    assert_close(lossy_round_trip(path)["w"], W)


def test_a_ckpt_goes_to_the_format_whose_file_it_is(tmp_path: Path) -> None:
    ff.mindspore_checkpoint(tmp_path / "mindspore.ckpt", {"w": W})
    torch.save({"state_dict": {"w": torch.ones(4)}}, tmp_path / "lightning.ckpt")
    assert format_of_file(tmp_path / "mindspore.ckpt").kind == "mindspore"
    assert format_of_file(tmp_path / "lightning.ckpt").kind == "torch-zip"
    before = {p.name: sha(p) for p in tmp_path.iterdir()}
    assert [Path(i.path).name for i in compress_dir(tmp_path)] == ["lightning.ckpt.jbr", "mindspore.ckpt.jbr"]
    for name in before:
        decompress_file(tmp_path / (name + SUFFIX))
    assert {p.name: sha(p) for p in tmp_path.iterdir()} == before


def test_a_shared_name_that_is_not_a_file_goes_to_the_format_that_claims_nothing(tmp_path: Path) -> None:
    (tmp_path / "dir.ckpt").mkdir()
    assert format_of_file(tmp_path / "missing.ckpt").kind == "torch-zip"
    assert format_of_file(tmp_path / "dir.ckpt").kind == "torch-zip"


def test_a_ckpt_that_no_format_claims_gets_the_torch_message(tmp_path: Path) -> None:
    path = tmp_path / "old.ckpt"
    torch.save({"w": torch.ones(4)}, path, _use_new_zipfile_serialization=False)
    with pytest.raises(ArchiveFormatError, match=r"legacy format .*save it again"):
        compress_file(path)


# ---- TensorFlow


def tf_checkpoint(directory: Path) -> None:
    ff.tf_checkpoint(
        directory / "ckpt-1",
        {
            "model/dense/kernel/.ATTRIBUTES/VARIABLE_VALUE": (W, 0),
            "model/dense/kernel/.OPTIMIZER_SLOT/optimizer/m/.ATTRIBUTES/VARIABLE_VALUE": (W, 1),
            "model/norm/scale/.ATTRIBUTES/VARIABLE_VALUE": (H, 1),
            "save_counter/.ATTRIBUTES/VARIABLE_VALUE": (STEP, 1),
        },
        shards=2,
    )


def test_each_tensorflow_shard_comes_back_byte_for_byte(tmp_path: Path) -> None:
    tf_checkpoint(tmp_path)
    index = sha(tmp_path / "ckpt-1.index")
    assert round_trip(tmp_path / "ckpt-1.data-00000-of-00002") == (
        "tensorflow",
        {"model/dense/kernel/.ATTRIBUTES/VARIABLE_VALUE": ("float32", (32, 16), "weight")},
    )
    assert round_trip(tmp_path / "ckpt-1.data-00001-of-00002") == (
        "tensorflow",
        {
            "model/dense/kernel/.OPTIMIZER_SLOT/optimizer/m/.ATTRIBUTES/VARIABLE_VALUE": (
                "float32",
                (32, 16),
                "other",
            ),
            "model/norm/scale/.ATTRIBUTES/VARIABLE_VALUE": ("float16", (8, 4), "weight"),
            "save_counter/.ATTRIBUTES/VARIABLE_VALUE": ("int64", (3,), "other"),
        },
    )
    assert sha(tmp_path / "ckpt-1.index") == index


def test_a_tensorflow_checkpoint_directory_gives_its_shards_and_keeps_the_index(tmp_path: Path) -> None:
    tf_checkpoint(tmp_path)
    (tmp_path / "checkpoint").write_text('model_checkpoint_path: "ckpt-1"\n')
    compress_dir(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "checkpoint",
        "ckpt-1.data-00000-of-00002.jbr",
        "ckpt-1.data-00001-of-00002.jbr",
        "ckpt-1.index",
    ]


def test_a_tensorflow_shard_comes_back_only_losslessly(tmp_path: Path) -> None:
    tf_checkpoint(tmp_path)
    shard = tmp_path / "ckpt-1.data-00000-of-00002"
    with pytest.raises(LossyNotAllowedError, match=r"CRC32C .* codec quant8-linear/1 is lossy"):
        compress_file(shard, assign=QUANT, allow_lossy=True)
    assert not shard.with_name(shard.name + SUFFIX).exists()


def test_a_tensorflow_shard_without_its_index_is_refused(tmp_path: Path) -> None:
    tf_checkpoint(tmp_path)
    (tmp_path / "ckpt-1.index").unlink()
    with pytest.raises(ArchiveFormatError, match=r"no index ckpt-1\.index next to it"):
        compress_file(tmp_path / "ckpt-1.data-00000-of-00002")


@pytest.mark.parametrize(
    ("index", "message"),
    [
        (ff.table([(b"", ff.table_block([(b"", ff.tf_header())]))], block_type=1), "compressed"),
        (ff.table([(b"", ff.table_block([(b"", ff.tf_header(big_endian=True))]))]), "big-endian"),
        (ff.table([(b"", ff.table_block([(b"", ff.tf_header(3))]))]), "of 3 shards, and the file name says 1"),
        (ff.table([(b"", ff.table_block([(b"", ff.tf_header())]))], repeat=2), "lists its blocks out of order"),
        (b"\0" * 64, "does not end in the magic number"),
    ],
    ids=["compressed", "big-endian", "shard count", "one block twice", "no table"],
)
def test_a_tensorflow_index_it_cannot_use_is_refused(index: bytes, message: str, tmp_path: Path) -> None:
    (tmp_path / "ckpt.index").write_bytes(index)
    shard = tmp_path / "ckpt.data-00000-of-00001"
    shard.write_bytes(W.tobytes())
    with pytest.raises(ArchiveFormatError, match=message):
        compress_file(shard)
    assert shard.read_bytes() == W.tobytes()


def test_a_tensorflow_index_whose_keys_spell_out_too_much_is_refused(tmp_path: Path) -> None:
    # Each key repeats all of the key before it and adds one byte, so a small block spells out a quadratic number of
    # bytes.
    entries = b"".join(ff.varint(i) + ff.varint(1) + ff.varint(0) + b"k" for i in range(20_000))
    block = entries + (0).to_bytes(4, "little") + (1).to_bytes(4, "little")
    (tmp_path / "ckpt.index").write_bytes(ff.table([(b"\xff", block)]))
    (tmp_path / "ckpt.data-00000-of-00001").write_bytes(bytes(8))
    with pytest.raises(ArchiveFormatError, match="spell out more bytes"):
        compress_file(tmp_path / "ckpt.data-00000-of-00001")


# ---- Core ML


def test_a_core_ml_weight_file_comes_back_byte_for_byte(tmp_path: Path) -> None:
    path = tmp_path / "weight.bin"
    offsets = ff.coreml_weights(path, [W, H, np.arange(5, dtype=np.uint8)])
    assert round_trip(path) == (
        "coreml-weights",
        {
            f"blob/{offsets[0]}": ("float32", (W.size,), "weight"),
            f"blob/{offsets[1]}": ("float16", (H.size,), "weight"),
            f"blob/{offsets[2]}": ("uint8", (5,), "other"),
        },
    )


def test_a_core_ml_bfloat16_blob_keeps_its_dtype(tmp_path: Path) -> None:
    path = tmp_path / "weight.bin"
    (offset,) = ff.coreml_weights(path, [np.arange(128, dtype=np.uint8)])
    raw = bytearray(path.read_bytes())
    raw[offset + 4 : offset + 8] = (5).to_bytes(4, "little")  # the record's data type: bfloat16
    path.write_bytes(bytes(raw))
    assert round_trip(path) == ("coreml-weights", {f"blob/{offset}": ("bfloat16", (64,), "weight")})


def test_a_weight_bin_goes_to_the_format_whose_file_it_is(tmp_path: Path) -> None:
    (tmp_path / "coreml").mkdir()
    (tmp_path / "torch").mkdir()
    ff.coreml_weights(tmp_path / "coreml" / "weight.bin", [W])
    torch.save({"w": torch.ones(4)}, tmp_path / "torch" / "weight.bin")
    assert format_of_file(tmp_path / "coreml" / "weight.bin").kind == "coreml-weights"
    assert format_of_file(tmp_path / "torch" / "weight.bin").kind == "torch-zip"


def test_a_lossy_core_ml_weight_file_keeps_its_layout(tmp_path: Path) -> None:
    path = tmp_path / "weight.bin"
    (offset,) = ff.coreml_weights(path, [W])
    assert_close(lossy_round_trip(path)[f"blob/{offset}"], W.ravel())


@pytest.mark.parametrize(
    ("change", "message"),
    [((0, 0xFFFFFFFF), "record of blob 1 runs past the end"), ((4, 1), "version 1; Jabara reads version 2")],
    ids=["huge count", "version 1"],
)
def test_a_core_ml_weight_file_it_cannot_use_is_refused(change: tuple[int, int], message: str, tmp_path: Path) -> None:
    path = tmp_path / "weight.bin"
    ff.coreml_weights(path, [W])
    raw = bytearray(path.read_bytes())
    at, value = change
    raw[at : at + 4] = value.to_bytes(4, "little")
    path.write_bytes(bytes(raw))
    with pytest.raises(ArchiveFormatError, match=message):
        compress_file(path)
    assert path.read_bytes() == bytes(raw)


def test_the_onnx_and_core_ml_files_are_not_taken_from_a_directory(tmp_path: Path) -> None:
    onnx_model(tmp_path / "model.onnx")
    ff.coreml_weights(tmp_path / "weight.bin", [W])
    assert compress_dir(tmp_path) == []


# ---- Flax msgpack


def flax_state() -> dict[str, object]:
    """A Flax TrainState as flax.serialization.to_bytes writes it, with a bfloat16 embedding and Optax's Adam state."""
    bf16 = ((W.view("<u4") >> 16).astype("<u2")).tobytes()
    params = {"dense": {"kernel": W, "bias": np.zeros(16, "<f4")}, "embed": ((32, 16), "bfloat16", bf16)}
    params["scale"] = np.array(2.0, "<f4")  # a 16-byte payload, which msgpack writes as a fixext
    adam = {"count": np.array(3, "<i4"), "mu": {"dense": {"kernel": W}}, "nu": {"dense": {"kernel": W}}}
    return {"step": 3, "params": {"params": params}, "opt_state": {"0": adam, "1": {}}}


def test_a_flax_msgpack_file_comes_back_byte_for_byte(tmp_path: Path) -> None:
    path = tmp_path / "state.msgpack"
    path.write_bytes(ff.msgpack(flax_state()))
    assert round_trip(path) == (
        "flax-msgpack",
        {
            "params/params/dense/kernel": ("float32", (32, 16), "weight"),
            "params/params/dense/bias": ("float32", (16,), "weight"),
            "params/params/embed": ("bfloat16", (32, 16), "weight"),
            "params/params/scale": ("float32", (), "weight"),
            "opt_state/0/count": ("int32", (), "other"),
            "opt_state/0/mu/dense/kernel": ("float32", (32, 16), "other"),
            "opt_state/0/nu/dense/kernel": ("float32", (32, 16), "other"),
        },
    )


def test_a_flax_array_cut_into_chunks_and_a_dtype_jabara_lacks_are_kept(tmp_path: Path) -> None:
    path = tmp_path / "flax_model.msgpack"
    chunks = {
        "__msgpack_chunked_array__": True,
        "shape": {"0": 32, "1": 16},
        "chunks": {"0": W.ravel()[:300], "1": W.ravel()[300:]},
    }
    fp8 = ((4,), "float8_e4m3fn", bytes(4))
    path.write_bytes(ff.msgpack({"params": {"big": chunks, "fp8": fp8}}))
    assert round_trip(path) == (
        "flax-msgpack",
        {
            "params/big/chunks/0": ("float32", (300,), "weight"),
            "params/big/chunks/1": ("float32", (212,), "weight"),
            "params/fp8": ("uint8", (4,), "other"),
        },
    )


def test_optax_state_below_the_top_of_the_tree_gets_the_role_other(tmp_path: Path) -> None:
    path = tmp_path / "run.msgpack"
    path.write_bytes(ff.msgpack({"train": {"params": {"w": W}, "opt_state": {"mu": {"w": W}}}}))
    assert round_trip(path) == (
        "flax-msgpack",
        {"train/params/w": ("float32", (32, 16), "weight"), "train/opt_state/mu/w": ("float32", (32, 16), "other")},
    )


def test_a_lossy_flax_msgpack_file_keeps_its_layout(tmp_path: Path) -> None:
    path = tmp_path / "flax_model.msgpack"
    path.write_bytes(ff.msgpack({"params": {"kernel": W}}))
    assert_close(lossy_round_trip(path)["params/kernel"], W)


def test_a_directory_gives_its_flax_model_and_keeps_other_msgpack_files(tmp_path: Path) -> None:
    for name in ("flax_model.msgpack", "flax_model-00001-of-00002.msgpack", "data.msgpack"):
        (tmp_path / name).write_bytes(ff.msgpack({"params": {"kernel": W}}))
    compress_dir(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "data.msgpack",
        "flax_model-00001-of-00002.msgpack.jbr",
        "flax_model.msgpack.jbr",
    ]


def nested_arrays(depth: int) -> bytes:
    """An array whose one dimension is another array, and so on `depth` times."""
    out = b"\xc0"
    for _ in range(depth):
        payload = b"\x93\x91" + out
        out = b"\xc9" + len(payload).to_bytes(4, "big") + b"\x01" + payload
    return out


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b"\x91" * 100 + b"\xc0", "nests deeper than 64 levels"),
        (ff.msgpack({"w": W}) + b"\xc0", "bytes follow its msgpack object"),
        (b"\xdd\xff\xff\xff\xff\xc0", "runs past the end of the file"),
        (b"\xc1", "is not msgpack"),
        # An array whose shape holds another array, and so on: refused at once, without recursing.
        (nested_arrays(2000), "a dimension of array '' is not a size"),
        (ff.msgpack(((1,) * 65, "float32", bytes(4))), "more than 64 dimensions"),
        # One long key over thousands of the smallest arrays: their names would spell out L x N bytes.
        (ff.msgpack({"k" * 10_000: [((0,), "uint8", b"")] * 8_000}), "spell out more bytes"),
    ],
    ids=["deep", "trailing", "huge count", "reserved type", "array in a shape", "many dimensions", "long names"],
)
def test_a_hostile_msgpack_file_is_refused(raw: bytes, message: str, tmp_path: Path) -> None:
    path = tmp_path / "flax_model.msgpack"
    path.write_bytes(raw)
    with pytest.raises(ArchiveFormatError, match=message):
        compress_file(path)
    assert path.read_bytes() == raw


# ---- damaged and hostile files


def tf_shard(directory: Path) -> tuple[Path, Path]:
    tf_checkpoint(directory)
    return directory / "ckpt-1.data-00001-of-00002", directory / "ckpt-1.index"


def onnx_data(directory: Path) -> tuple[Path, Path]:
    ff.onnx_model(directory / "m.onnx", [ff.onnx_tensor("w", W, external=("m.onnx.data", 0))])
    (directory / "m.onnx.data").write_bytes(W.tobytes())
    return directory / "m.onnx.data", directory / "m.onnx"


def one_file(name: str, write: Callable[[Path], object]) -> Callable[[Path], tuple[Path, Path]]:
    def make(directory: Path) -> tuple[Path, Path]:
        write(directory / name)
        return directory / name, directory / name

    return make


#: Per format: write a file in a directory, and return the file to compress and the file to damage (for a TensorFlow
#: shard and an ONNX data file, the index or the model that says where its tensors sit).
FILES: dict[str, Callable[[Path], tuple[Path, Path]]] = {
    "onnx": one_file("model.onnx", onnx_model),
    "onnx-data": onnx_data,
    "mindspore": one_file("net.ckpt", lambda p: ff.mindspore_checkpoint(p, {"w": W, "moment1.w": H}, crc=True)),
    "tensorflow": tf_shard,
    "coreml-weights": one_file("weight.bin", lambda p: ff.coreml_weights(p, [W, H])),
    "flax-msgpack": one_file("flax_model.msgpack", lambda p: p.write_bytes(ff.msgpack(flax_state()))),
}
HOSTILE = [b"\xff" * 11, b"\x80" * 12, ff.varint(1 << 62), b"\x0a\xff\xff\xff\xff\x0f", b"\x12\x80\x80\x80\x80\x10"]


def damage(raw: bytes, seed: int) -> bytes:
    """`raw` with a few bytes changed, cut short, or with a hostile varint or length put in."""
    r = random.Random(seed)
    out = bytearray(raw)
    if seed % 3 == 0:
        for _ in range(r.randint(1, 6)):
            out[r.randrange(len(out))] = r.randrange(256)
    elif seed % 3 == 1:
        del out[r.randrange(1, len(out)) :]
    else:
        at = r.randrange(len(out))
        out[at:at] = r.choice(HOSTILE)
    return bytes(out)


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("fmt", sorted(FILES))
def test_a_damaged_file_is_refused_or_comes_back_as_it_was(fmt: str, seed: int, tmp_path: Path) -> None:
    target, damaged = FILES[fmt](tmp_path)
    damaged.write_bytes(damage(damaged.read_bytes(), seed))
    before = target.read_bytes()
    try:
        compress_file(target, keep=True)
    except ArchiveFormatError:
        assert target.read_bytes() == before
        return
    target.unlink()
    decompress_file(target.with_name(target.name + SUFFIX))
    assert target.read_bytes() == before


def test_two_tensors_of_one_name_among_many_are_refused(tmp_path: Path) -> None:
    # The names come from the file; finding the one named twice takes time linear in their number.
    path = tmp_path / "model.onnx"
    tensors = [ff.field(8, f"t{i}".encode()) + ff.field(9, b"") for i in range(40_000)]
    ff.onnx_model(path, [*tensors, ff.field(8, b"z") + ff.field(9, b""), ff.field(8, b"z") + ff.field(9, b"")])
    with pytest.raises(ArchiveFormatError, match="two tensors are named 'z'"):
        compress_file(path)


def test_a_tensor_of_many_dimensions_comes_back(tmp_path: Path) -> None:
    path = tmp_path / "model.onnx"
    shape = (32, 16) + (1,) * 98  # more than NumPy's 64
    dims = b"".join(ff.field(1, d) for d in shape)
    ff.onnx_model(path, [dims + ff.field(2, 1) + ff.field(8, b"w") + ff.field(9, W.tobytes())])
    assert round_trip(path) == ("onnx", {"w": ("float32", shape, "weight")})


def test_a_tensor_with_too_many_dimensions_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "model.onnx"
    packed = ff.field(1, b"".join(ff.varint(1) for _ in range(100_000)))
    ff.onnx_model(path, [packed + ff.field(2, 1) + ff.field(8, b"w") + ff.field(9, bytes(4))])
    with pytest.raises(ArchiveFormatError, match="more than 255 dimensions"):
        compress_file(path)
