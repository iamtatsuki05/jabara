from __future__ import annotations

import errno
import hashlib
import inspect
import io
import os
import re
import shutil
import warnings
import zlib
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, BinaryIO

import pytest
import torch
from pydantic import JsonValue
from safetensors.torch import load_file, save_file

import jabara._durable
import jabara.errors
from jabara.assign import CodecChoice, UniformAssigner
from jabara.codecs import Codec, register_codec
from jabara.container import Archive, BaseRef, write_archive
from jabara.errors import (
    ArchiveFormatError,
    BaseMismatchError,
    ChecksumError,
    JabaraError,
    LossyNotAllowedError,
    MissingBaseError,
)
from jabara.files import (
    Mismatch,
    archive_differs,
    checkpoint_dirs,
    checkpoint_files,
    compress_dir,
    compress_file,
    decompress_dir,
    decompress_file,
    export_weights,
    join_archive,
    load_records,
    split_archive,
)
from jabara.formats import CheckpointFormat, Split, TensorBytes, registry
from jabara.schemas import WeightsSchema
from jabara.torch import save_state
from jabara.types import TensorMeta, TensorRecord
from tests.jabara.statecmp import assert_same_state
from tests.jabara.test_torch import Versioned, adamw_pair, stepped, stepped_checkpoint


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_safetensors_file(path: Path) -> None:
    g = torch.Generator().manual_seed(0)
    save_file(
        {
            "w": torch.randn(64, 32, generator=g),
            "b": torch.randn(64, generator=g).to(torch.bfloat16),
            "e": torch.zeros(0, 3),
            "s": torch.tensor(1.5),
        },
        str(path),
        metadata={"format": "pt"},
    )


def test_safetensors_restores_identical_bytes(tmp_path: Path) -> None:
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    digest = sha(src)
    info = compress_file(src)
    archive = tmp_path / "model.safetensors.jbr"
    assert archive.exists()
    assert not src.exists()
    assert info.raw_bytes > 0
    assert info.path == str(archive)
    assert decompress_file(archive) == src
    assert sha(src) == digest
    assert not archive.exists()


def test_compress_and_decompress_read_exactness_from_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Archive.stats() builds a model per tensor: about 1 s at 100,000 tensors, to read one field of the index.
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    digest = sha(src)
    monkeypatch.setattr(Archive, "stats", lambda _: pytest.fail("Archive.stats() was built"))
    compress_file(src)
    decompress_file(tmp_path / "model.safetensors.jbr")
    assert sha(src) == digest


def write_metadata_named_data_offsets(path: Path) -> None:
    """A valid safetensors file whose `__metadata__` has a key named like a tensor entry's field."""
    save_file({"w": torch.arange(4, dtype=torch.float32)}, str(path), metadata={"data_offsets": "x"})


def test_safetensors_with_data_offsets_in_its_metadata_restores_identical_bytes(tmp_path: Path) -> None:
    src = tmp_path / "model.safetensors"
    write_metadata_named_data_offsets(src)
    want = src.read_bytes()
    compress_file(src)
    export_weights(tmp_path / "model.safetensors.jbr", tmp_path / "exported.safetensors")
    assert (tmp_path / "exported.safetensors").read_bytes() == want
    decompress_file(tmp_path / "model.safetensors.jbr")
    assert src.read_bytes() == want


def altered(data: bytes, how: str) -> bytes:
    """`data` as `Unrebuildable` gives it back: reversed, with one byte changed (the last of the first write, or the
    one at offset 1 or 1.5 MiB), one byte short, or one byte long."""
    if how == "other bytes":
        return data[::-1]
    if how in ("one byte", "at 1", "at 1.5 MiB"):
        at = {"one byte": len(data) // 2 - 1, "at 1": 1, "at 1.5 MiB": 3 << 19}[how]
        return data[:at] + bytes([data[at] ^ 1]) + data[at + 1 :]
    return data[:-1] if how == "shorter" else data + b"\x00"


class Unrebuildable(CheckpointFormat):
    """Takes a `*.broken` file as one float32 tensor and does not give it back: its `join` raises, or writes other
    bytes (`altered`) in two writes."""

    kind = "test-unrebuildable"
    names = ("*.broken",)
    in_directory = ("*.broken",)
    frameworks = ()

    def __init__(self, how: str) -> None:
        self.how = how

    def split(self, path: Path) -> Split:
        data = path.read_bytes()
        return Split([TensorRecord(TensorMeta(name="t", dtype="float32", shape=(len(data) // 4,)), data)], {})

    def join(
        self,
        source: dict[str, JsonValue],
        remainder: bytes,
        tensors: Iterable[TensorBytes],
        out: BinaryIO,
        *,
        exact: bool,
    ) -> None:
        if self.how == "raises":
            raise ArchiveFormatError("this format cannot rebuild its files")
        data = altered(b"".join(t.read() for t in tensors), self.how)
        out.write(data[: len(data) // 2])
        out.write(data[len(data) // 2 :])


LOSSY = UniformAssigner(CodecChoice(codec_id="quant8-linear/1"))


@pytest.mark.parametrize("lossy", [False, True])
@pytest.mark.parametrize("how", ["raises", "other bytes", "one byte", "shorter", "longer"])
def test_a_file_its_format_cannot_rebuild_is_kept_and_gets_no_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str, lossy: bool
) -> None:
    monkeypatch.setitem(registry._FORMATS, Unrebuildable.kind, Unrebuildable(how))
    src = tmp_path / "weights.broken"
    src.write_bytes(torch.linspace(-1, 1, 64).numpy().tobytes())
    before = src.read_bytes()
    with pytest.raises(ArchiveFormatError, match=r"weights\.broken"):
        compress_file(src, assign=LOSSY if lossy else None, allow_lossy=lossy)
    assert src.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["weights.broken"]


@pytest.mark.parametrize("size", [256, (3 << 20) + 4], ids=["small", "3MiB"])
@pytest.mark.parametrize("how", ["one byte", "shorter", "longer"])
def test_a_restore_that_differs_from_the_file_names_both_sizes_and_checksums(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str, size: int
) -> None:
    monkeypatch.setitem(registry._FORMATS, Unrebuildable.kind, Unrebuildable(how))
    src = tmp_path / "weights.broken"
    data = torch.randn(size // 4, generator=torch.Generator().manual_seed(0)).numpy().tobytes()
    src.write_bytes(data)
    restored = altered(data, how)
    with pytest.raises(ArchiveFormatError) as e:
        compress_file(src)
    assert str(e.value) == (
        f"{src}: its archive restores {len(restored)} bytes with CRC-32 {zlib.crc32(restored):08x}, "
        f"not the {size} bytes with CRC-32 {zlib.crc32(data):08x} of the file"
    )
    assert src.read_bytes() == data


@pytest.mark.parametrize("how", ["at 1", "at 1.5 MiB"])
def test_a_restore_that_differs_inside_a_whole_mib_of_a_long_write_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    # Each of the two writes is 4 MiB and 2 bytes: the byte changed is in its first whole MiB or in a middle one.
    monkeypatch.setitem(registry._FORMATS, Unrebuildable.kind, Unrebuildable(how))
    src = tmp_path / "weights.broken"
    data = torch.randn((8 << 20) // 4 + 1, generator=torch.Generator().manual_seed(0)).numpy().tobytes()
    src.write_bytes(data)
    with pytest.raises(ArchiveFormatError, match=r"weights\.broken: its archive restores"):
        compress_file(src)
    assert [p.name for p in tmp_path.iterdir()] == ["weights.broken"]
    assert src.read_bytes() == data


def test_a_mapped_file_changed_in_place_after_its_lossy_archive_is_written_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The lossy check rebuilds the file from the tensors `split` read, which for safetensors are views of a map of
    # the file: it must compare them with what the file held before the archive was written, not with the file now.
    src = tmp_path / "model.safetensors"
    save_file({"w": torch.randn(4096, generator=torch.Generator().manual_seed(0))}, str(src))

    def write_then_change(*args: Any, **kwargs: Any) -> object:  # noqa: ANN401 - write_archive's own arguments
        info = write_archive(*args, **kwargs)
        with src.open("r+b") as f:  # same size, as a writer that updates a tensor in place
            f.seek(-8, os.SEEK_END)
            byte = f.read(1)[0]
            f.seek(-8, os.SEEK_END)
            f.write(bytes([byte ^ 0x40]))
        return info

    monkeypatch.setattr("jabara.files.write_archive", write_then_change)
    with pytest.raises(ArchiveFormatError, match=r"model\.safetensors: its archive restores"):
        compress_file(src, assign=LOSSY, allow_lossy=True)
    assert [p.name for p in tmp_path.iterdir()] == ["model.safetensors"]


class Rewritten(CheckpointFormat):
    """Takes a `*.rewritten` file as one byte tensor and gives it back in two writes, but between them cuts the file
    itself short at that point, or changes its next byte, as `how` says."""

    kind = "test-rewritten"
    names = ("*.rewritten",)
    in_directory = ()
    frameworks = ()

    def __init__(self, how: str, path: Path) -> None:
        self.how = how
        self.path = path

    def split(self, path: Path) -> Split:
        data = path.read_bytes()
        return Split([TensorRecord(TensorMeta(name="t", dtype="uint8", shape=(len(data),), role="other"), data)], {})

    def join(
        self,
        source: dict[str, JsonValue],
        remainder: bytes,
        tensors: Iterable[TensorBytes],
        out: BinaryIO,
        *,
        exact: bool,
    ) -> None:
        data = b"".join(t.read() for t in tensors)
        half = len(data) // 2
        out.write(data[:half])
        with self.path.open("r+b") as f:
            if self.how == "cut short":
                f.truncate(half)
            else:
                f.seek(half)
                f.write(bytes([data[half] ^ 1]))
        out.write(data[half:])


@pytest.mark.parametrize("how", ["cut short", "changed"])
def test_a_file_that_changes_while_its_restore_is_checked_is_kept_and_gets_no_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    src = tmp_path / "data.rewritten"
    monkeypatch.setitem(registry._FORMATS, Rewritten.kind, Rewritten(how, src))
    src.write_bytes(bytes(range(256)) * 4)
    with pytest.raises(ArchiveFormatError, match=r"data\.rewritten: its archive restores 1024 bytes"):
        compress_file(src)
    assert [p.name for p in tmp_path.iterdir()] == ["data.rewritten"]


class WholeFile(CheckpointFormat):
    """Takes a `*.whole` file as one byte tensor and writes it back with `writelines`, after a `seek` if `how` says."""

    kind = "test-whole-file"
    names = ("*.whole",)
    in_directory = ()
    frameworks = ()

    def __init__(self, how: str) -> None:
        self.how = how

    def split(self, path: Path) -> Split:
        data = path.read_bytes()
        return Split([TensorRecord(TensorMeta(name="t", dtype="uint8", shape=(len(data),), role="other"), data)], {})

    def join(
        self,
        source: dict[str, JsonValue],
        remainder: bytes,
        tensors: Iterable[TensorBytes],
        out: BinaryIO,
        *,
        exact: bool,
    ) -> None:
        if self.how == "seek":
            out.seek(0)
        for t in tensors:
            out.writelines(t)


def test_a_format_that_writes_with_writelines_compresses_and_restores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(registry._FORMATS, WholeFile.kind, WholeFile("writelines"))
    src = tmp_path / "data.whole"
    src.write_bytes(bytes(range(256)) * 4)
    before = src.read_bytes()
    compress_file(src)
    decompress_file(tmp_path / "data.whole.jbr")
    assert src.read_bytes() == before


def test_a_format_that_seeks_on_a_lossless_restore_is_refused_and_the_file_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(registry._FORMATS, WholeFile.kind, WholeFile("seek"))
    src = tmp_path / "data.whole"
    src.write_bytes(bytes(range(256)) * 4)
    before = src.read_bytes()
    with pytest.raises(io.UnsupportedOperation):
        compress_file(src)
    assert src.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["data.whole"]


def test_a_directory_with_a_file_its_format_cannot_rebuild_is_left_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(registry._FORMATS, Unrebuildable.kind, Unrebuildable("other bytes"))
    write_safetensors_file(tmp_path / "model.safetensors")  # compressed first, by name
    (tmp_path / "weights.broken").write_bytes(torch.linspace(-1, 1, 64).numpy().tobytes())
    before = {p.name: sha(p) for p in tmp_path.iterdir()}
    with pytest.raises(ArchiveFormatError, match=r"weights\.broken"):
        compress_dir(tmp_path)
    assert {p.name: sha(p) for p in tmp_path.iterdir()} == before


def test_keep_leaves_the_source_in_place(tmp_path: Path) -> None:
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    compress_file(src, keep=True)
    archive = tmp_path / "model.safetensors.jbr"
    assert src.exists()
    assert archive.exists()
    src.unlink()
    decompress_file(archive, keep=True)
    assert src.exists()
    assert archive.exists()


def test_optimizer_file_restores_an_equal_state(tmp_path: Path) -> None:
    src = tmp_path / "optimizer.pt"
    state = stepped("adamw").state_dict()
    torch.save(state, src)
    compress_file(src)
    assert not src.exists()
    decompress_file(tmp_path / "optimizer.pt.jbr")
    assert_same_state(torch.load(src, weights_only=True), state)


@pytest.mark.parametrize("form", ["file", "dir"])
def test_torch_file_restores_ordered_dict_metadata(tmp_path: Path, form: str) -> None:
    src = tmp_path / "optimizer.pt"  # the one torch file name compress_dir takes
    torch.save(stepped_checkpoint(), src)
    want = torch.load(src, weights_only=True)
    if form == "file":
        compress_file(src)
        decompress_file(tmp_path / "optimizer.pt.jbr")
    else:
        compress_dir(tmp_path)
        decompress_dir(tmp_path)
    got = torch.load(src, weights_only=True)
    assert_same_state(got, want)
    assert got["state_dict"]._metadata
    Versioned().load_state_dict(got["state_dict"])


def test_directory_handles_known_files_and_leaves_the_rest(tmp_path: Path) -> None:
    write_safetensors_file(tmp_path / "model.safetensors")
    torch.save(stepped("sgd").state_dict(), tmp_path / "optimizer.pt")
    (tmp_path / "trainer_state.json").write_text('{"step": 3}')
    (tmp_path / "training_args.bin").write_bytes(b"\x00opaque")
    before = {n: sha(tmp_path / n) for n in ("model.safetensors", "trainer_state.json", "training_args.bin")}

    infos = compress_dir(tmp_path)
    assert len(infos) == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "model.safetensors.jbr",
        "optimizer.pt.jbr",
        "trainer_state.json",
        "training_args.bin",
    ]
    assert len(decompress_dir(tmp_path)) == 2
    assert {n: sha(tmp_path / n) for n in before} == before
    assert (tmp_path / "optimizer.pt").exists()


def test_directory_is_left_as_it_was_when_one_file_fails(tmp_path: Path) -> None:
    # A checkpoint directory must stay loadable by the plain Trainer when compression fails part way.
    write_safetensors_file(tmp_path / "model-00001-of-00002.safetensors")
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"\x08" + bytes(7))  # truncated: fails to parse
    (tmp_path / "trainer_state.json").write_text('{"step": 3}')
    before = {p.name: sha(p) for p in tmp_path.iterdir()}
    with pytest.raises(JabaraError, match="model-00002-of-00002"):
        compress_dir(tmp_path)
    assert {p.name: sha(p) for p in tmp_path.iterdir()} == before


@register_codec
class WrongDecode(Codec):
    """Stores the bytes as they are and decodes them inverted: an archive that only reading it back can expose."""

    id = "test-wrong-decode/1"
    lossless = True
    needs_ref = False

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        return bytes(b ^ 0xFF for b in payload)


def test_archive_that_does_not_decode_to_the_source_leaves_the_source_and_no_archive(tmp_path: Path) -> None:
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    before = src.read_bytes()
    with pytest.raises(ChecksumError):
        compress_file(src, assign=UniformAssigner(CodecChoice(codec_id=WrongDecode.id)))
    assert src.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["model.safetensors"]


INTERRUPTS = [RuntimeError, KeyboardInterrupt, SystemExit]


def raise_after_rename(monkeypatch: pytest.MonkeyPatch, interrupt: type, to: Callable[[str], bool]) -> list[str]:
    """Make the first `_durable.replace` whose destination matches `to` rename and then raise `interrupt`."""
    real_replace = jabara._durable.replace
    raised: list[str] = []

    def interrupted(tmp: str, final: str) -> None:
        real_replace(tmp, final)
        if not raised and to(os.fspath(final)):
            raised.append(os.fspath(final))
            raise interrupt

    monkeypatch.setattr(jabara._durable, "replace", interrupted)
    return raised


@pytest.mark.parametrize("interrupt", INTERRUPTS)
@pytest.mark.parametrize("name", ["model.safetensors", "optimizer.pt"])
def test_interrupt_after_the_archive_writer_renames_leaves_only_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, interrupt: type
) -> None:
    src = tmp_path / name
    if name == "optimizer.pt":
        torch.save(adamw_pair()[1]["optimizer"], src)
    else:
        write_safetensors_file(src)
    before = src.read_bytes()
    raised = raise_after_rename(monkeypatch, interrupt, lambda final: True)
    with pytest.raises(interrupt):
        compress_file(src)
    assert raised
    assert [p.name for p in tmp_path.iterdir()] == [name]
    assert src.read_bytes() == before


@pytest.mark.parametrize("interrupt", INTERRUPTS)
@pytest.mark.parametrize("failing", ["model.safetensors", "optimizer.pt"])
def test_directory_interrupted_once_an_archive_has_its_name_removes_only_the_archives_it_wrote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str, interrupt: type
) -> None:
    write_safetensors_file(tmp_path / "model.safetensors")
    torch.save(adamw_pair()[1]["optimizer"], tmp_path / "optimizer.pt")
    (tmp_path / "trainer_state.json").write_text('{"step": 3}')
    # An archive this call does not replace may be the only copy of older tensors, so a failure must keep it.
    (tmp_path / "optimizer.pt.jbr").write_bytes(b"older")
    before = {p.name: sha(p) for p in tmp_path.iterdir()}
    raised = raise_after_rename(monkeypatch, interrupt, lambda final: final == str(tmp_path / f"{failing}.jbr"))
    with pytest.raises(interrupt):
        compress_dir(tmp_path)
    assert raised
    if failing == "optimizer.pt":  # replaced by this call, so removed with the call's other archives
        del before["optimizer.pt.jbr"]
    assert {p.name: sha(p) for p in tmp_path.iterdir()} == before


def test_unrecognised_file_is_refused_and_untouched(tmp_path: Path) -> None:
    f = tmp_path / "notes.txt"
    f.write_text("hello")
    with pytest.raises(ValueError, match=r"notes\.txt"):
        compress_file(f)
    assert f.read_text() == "hello"
    assert list(tmp_path.iterdir()) == [f]


def test_corrupted_archive_is_rejected_and_kept(tmp_path: Path) -> None:
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    compress_file(src)
    archive = tmp_path / "model.safetensors.jbr"
    blob = bytearray(archive.read_bytes())
    blob[20] ^= 0xFF
    archive.write_bytes(blob)
    with pytest.raises(JabaraError):
        decompress_file(archive)
    assert archive.read_bytes() == bytes(blob)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.safetensors.jbr"]


def test_decompress_does_not_overwrite_an_existing_file(tmp_path: Path) -> None:
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    compress_file(src, keep=True)
    with pytest.raises(FileExistsError):
        decompress_file(tmp_path / "model.safetensors.jbr")


def test_export_weights_from_a_torch_archive(tmp_path: Path) -> None:
    weights = {"layer": {"w": torch.randn(3, 4), "b": torch.randn(3).to(torch.bfloat16)}}
    save_state(weights, tmp_path / "w.jbr", schema=WeightsSchema())
    export_weights(tmp_path / "w.jbr", tmp_path / "w.safetensors")
    loaded = load_file(str(tmp_path / "w.safetensors"))
    assert set(loaded) == {"layer/w", "layer/b"}
    assert torch.equal(loaded["layer/w"], weights["layer"]["w"])
    assert loaded["layer/b"].dtype == torch.bfloat16


def test_load_records_names_an_archive_after_the_file_it_restores(tmp_path: Path) -> None:
    plain, packed = tmp_path / "plain", tmp_path / "packed"
    for folder in (plain, packed):
        folder.mkdir()
        write_safetensors_file(folder / "model.safetensors")
    compress_file(packed / "model.safetensors")
    names = [r.meta.name for r in load_records(packed)]
    assert names == [r.meta.name for r in load_records(plain)]
    assert names[0].startswith("model.safetensors/")


def test_load_records_refuses_a_file_next_to_its_archive(tmp_path: Path) -> None:
    write_safetensors_file(tmp_path / "model.safetensors")
    compress_file(tmp_path / "model.safetensors", keep=True)
    with pytest.raises(ValueError, match=r"model\.safetensors"):
        load_records(tmp_path)


@pytest.fixture(params=["garbage", "truncated", "empty"])
def bad_torch_file(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    path = tmp_path / "optimizer.pt"
    if request.param == "empty":
        path.write_bytes(b"")
    elif request.param == "garbage":
        path.write_bytes(b"this is not a torch file" * 8)
    elif request.param == "truncated":
        torch.save({"w": torch.ones(64)}, path)
        path.write_bytes(path.read_bytes()[:100])
    return path


def test_malformed_torch_file_raises_archive_format_error_and_stays(bad_torch_file: Path) -> None:
    before = bad_torch_file.read_bytes()
    with pytest.raises(ArchiveFormatError, match=r"optimizer\.pt"):
        compress_file(bad_torch_file)
    assert bad_torch_file.read_bytes() == before
    assert [p.name for p in bad_torch_file.parent.iterdir()] == ["optimizer.pt"]


def test_malformed_torch_file_fails_load_records_the_same_way(bad_torch_file: Path) -> None:
    with pytest.raises(ArchiveFormatError):
        load_records(bad_torch_file)
    with pytest.raises(ArchiveFormatError):
        load_records(bad_torch_file.parent)


def test_directory_with_a_malformed_torch_file_is_left_as_it_was(tmp_path: Path) -> None:
    write_safetensors_file(tmp_path / "model.safetensors")
    (tmp_path / "optimizer.pt").write_bytes(b"junk")
    before = {p.name: sha(p) for p in tmp_path.iterdir()}
    with pytest.raises(ArchiveFormatError):
        compress_dir(tmp_path)
    assert {p.name: sha(p) for p in tmp_path.iterdir()} == before


def archive_with_source(path: Path, source: object, records: list[TensorRecord] | None = None) -> None:
    write_archive(path, records or [], source=source)  # type: ignore[arg-type]  # sources the writer must refuse


@pytest.mark.parametrize(
    "source",
    [
        {"kind": "safetensors"},
        {"kind": "safetensors", "header": 5},
        {"kind": "safetensors", "header": "not json"},
        {"kind": "safetensors", "header": "[]"},
        {"kind": "safetensors", "header": '{"w":5}'},
        {"kind": "safetensors", "header": '{"w":{"data_offsets":[0,8]}}'},
        {"kind": "tensors"},
        {"kind": "unknown"},
        None,
        "text",
    ],
)
def test_crafted_source_raises_archive_format_error_and_keeps_the_archive(tmp_path: Path, source: object) -> None:
    archive = tmp_path / "model.safetensors.jbr"
    archive_with_source(archive, source)
    with pytest.raises(ArchiveFormatError):
        decompress_file(archive)
    assert archive.exists()
    assert [p.name for p in tmp_path.iterdir()] == ["model.safetensors.jbr"]


def test_spliced_source_with_a_key_join_does_not_know_raises_archive_format_error(tmp_path: Path) -> None:
    torch.save({"w": torch.arange(6, dtype=torch.float32)}, tmp_path / "model.pt")
    compress_file(tmp_path / "model.pt")
    archive = tmp_path / "model.pt.jbr"
    with Archive.open(archive) as a:
        source, records = a.index.source, [TensorRecord(a.meta(n), a.read(n)) for n in a.names()]
    assert isinstance(source, dict)
    archive.unlink()
    write_archive(archive, records, source={**source, "holes": [[0, 4]]})
    with pytest.raises(ArchiveFormatError) as raised:
        decompress_file(archive)
    assert "the archive's source has keys this version of Jabara does not read ('holes')" in str(raised.value)
    assert "a newer Jabara may have written it" in str(raised.value)
    assert "pydantic" not in str(raised.value)
    assert [p.name for p in tmp_path.iterdir()] == ["model.pt.jbr"]


def test_the_source_keeps_its_keys_in_the_order_every_release_wrote(tmp_path: Path) -> None:
    torch.save({"w": torch.arange(6, dtype=torch.float32)}, tmp_path / "model.pt")
    write_safetensors_file(tmp_path / "model.safetensors")
    orders = {}
    for name in ("model.pt", "model.safetensors"):
        compress_file(tmp_path / name)
        with Archive.open(tmp_path / f"{name}.jbr") as a:
            assert isinstance(a.index.source, dict)
            orders[name] = list(a.index.source)  # the order of the index JSON, which the parser keeps
    assert orders == {
        "model.pt": ["kind", "size", "crc32", "storages", "members", "remainder"],
        "model.safetensors": ["kind", "header"],
    }


class ReservedKey(CheckpointFormat):
    """Takes a `*.reserved` file as one byte tensor, with a `source` that uses the key `key`."""

    kind = "test-reserved-key"
    names = ("*.reserved",)
    in_directory = ()
    frameworks = ()

    def __init__(self, key: str) -> None:
        self.key = key

    def split(self, path: Path) -> Split:
        data = path.read_bytes()
        meta = TensorMeta(name="t", dtype="uint8", shape=(len(data),), role="other")
        return Split([TensorRecord(meta, data)], {self.key: "x"})

    def join(
        self,
        source: dict[str, JsonValue],
        remainder: bytes,
        tensors: Iterable[TensorBytes],
        out: BinaryIO,
        *,
        exact: bool,
    ) -> None:
        for t in tensors:
            out.writelines(t)


@pytest.mark.parametrize("key", ["kind", "remainder"])
def test_a_format_whose_source_uses_a_key_of_the_envelope_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    monkeypatch.setitem(registry._FORMATS, ReservedKey.kind, ReservedKey(key))
    src = tmp_path / "data.reserved"
    src.write_bytes(bytes(range(16)))
    with pytest.raises(ValueError, match=f"^format 'test-reserved-key': its source uses the reserved key '{key}'$"):
        compress_file(src)
    assert [p.name for p in tmp_path.iterdir()] == ["data.reserved"]


def test_garbage_archive_raises_archive_format_error(tmp_path: Path) -> None:
    archive = tmp_path / "x.pt.jbr"
    archive.write_bytes(b"not an archive at all, but longer than a header" * 4)
    with pytest.raises(ArchiveFormatError):
        decompress_file(archive)
    with pytest.raises(ArchiveFormatError):
        load_records(archive)
    with pytest.raises(ArchiveFormatError):
        export_weights(archive, tmp_path / "w.safetensors")
    assert not (tmp_path / "w.safetensors").exists()


def test_crafted_torch_skeleton_raises_archive_format_error(tmp_path: Path) -> None:
    archive = tmp_path / "optimizer.pt.jbr"
    meta = TensorMeta(name="w", dtype="int64", shape=(1,))
    write_archive(
        archive,
        [TensorRecord(meta, bytes(8))],
        skeleton={"$t": ["w", {"requires_grad": True}]},
        source={"kind": "torch"},
    )
    with pytest.raises(ArchiveFormatError):
        decompress_file(archive)
    assert [p.name for p in tmp_path.iterdir()] == ["optimizer.pt.jbr"]


def test_decompress_dir_skips_a_directory_named_like_an_archive(tmp_path: Path) -> None:
    write_safetensors_file(tmp_path / "model.safetensors")
    compress_file(tmp_path / "model.safetensors")
    (tmp_path / "stale.jbr").mkdir()
    assert [p.name for p in decompress_dir(tmp_path)] == ["model.safetensors"]


@pytest.mark.parametrize("bad", ["a", "b", "c"])
def test_decompress_dir_is_all_or_nothing(tmp_path: Path, bad: str) -> None:
    for name in ("a", "b", "c"):
        write_safetensors_file(tmp_path / f"{name}.safetensors")
    compress_dir(tmp_path)
    archive = tmp_path / f"{bad}.safetensors.jbr"
    blob = bytearray(archive.read_bytes())
    blob[200] ^= 0xFF
    archive.write_bytes(blob)
    before = {p.name: sha(p) for p in tmp_path.iterdir()}
    with pytest.raises(ChecksumError):
        decompress_dir(tmp_path)
    assert {p.name: sha(p) for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("spelling", ["same", "relative", "symlink", "hardlink"])
def test_compressing_onto_its_own_base_is_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spelling: str
) -> None:
    # A training loop that compresses last.safetensors against the previous last.safetensors.jbr would replace the
    # base with a delta that needs it, then delete the source: nothing could be restored.
    src = tmp_path / "m.safetensors"
    write_safetensors_file(src)
    compress_file(src)
    archive = tmp_path / "m.safetensors.jbr"
    write_safetensors_file(src)
    base: Path = archive
    if spelling == "relative":
        monkeypatch.chdir(tmp_path)
        base = Path("m.safetensors.jbr")
    elif spelling == "symlink":
        base = tmp_path / "link.jbr"
        base.symlink_to(archive)
    elif spelling == "hardlink":
        base = tmp_path / "link.jbr"
        base.hardlink_to(archive)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="base"):
        compress_file(src, base=base)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_export_weights_of_an_archive_without_weights_is_refused(tmp_path: Path) -> None:
    save_state({"w": torch.ones(2)}, tmp_path / "o.jbr")  # optimizer roles: nothing is a weight
    with pytest.raises(ArchiveFormatError, match="weight"):
        export_weights(tmp_path / "o.jbr", tmp_path / "w.safetensors")


def two_checkpoints(tmp_path: Path) -> tuple[Path, Path]:
    """step1/model.safetensors compressed to a full archive, and step2/model.safetensors, the next checkpoint."""
    g = torch.Generator().manual_seed(0)
    w = torch.randn(64, 32, generator=g)
    b = torch.randn(64, generator=g).to(torch.bfloat16)
    old = {"w": w, "b": b, "steps": torch.arange(4), "reshaped": torch.randn(4, 4, generator=g)}
    new = {
        "w": w + 1e-3 * torch.randn(64, 32, generator=g),
        "b": (b.float() + 1e-2).to(torch.bfloat16),
        "steps": torch.arange(4) + 1,
        "reshaped": torch.randn(2, 8, generator=g),
        "added": torch.randn(8, generator=g),
    }
    for step, tensors in (("step1", old), ("step2", new)):
        (tmp_path / step).mkdir()
        save_file(tensors, str(tmp_path / step / "model.safetensors"))
    compress_file(tmp_path / "step1" / "model.safetensors")
    return tmp_path / "step1" / "model.safetensors.jbr", tmp_path / "step2" / "model.safetensors"


def test_safetensors_delta_round_trips_through_its_base(tmp_path: Path) -> None:
    base, src = two_checkpoints(tmp_path)
    digest = sha(src)
    compress_file(src, base=base)
    with Archive.open(src.parent / "model.safetensors.jbr") as archive:
        assert isinstance(archive.index.base, BaseRef)  # one base: format 1, as 0.1.0 writes it
        assert archive.index.base.name == base.name
    assert decompress_file(src.parent / "model.safetensors.jbr", base=base) == src
    assert sha(src) == digest
    assert base.exists()


def test_torch_delta_round_trips_through_its_base(tmp_path: Path) -> None:
    old, new = adamw_pair()
    torch.save(old, tmp_path / "old.pt")
    torch.save(new, tmp_path / "optimizer.pt")
    compress_file(tmp_path / "old.pt")
    compress_file(tmp_path / "optimizer.pt", base=tmp_path / "old.pt.jbr")
    decompress_file(tmp_path / "optimizer.pt.jbr", base=tmp_path / "old.pt.jbr")
    assert_same_state(torch.load(tmp_path / "optimizer.pt", weights_only=True), new)


def test_default_delta_choice_falls_back_where_the_base_has_no_match(tmp_path: Path) -> None:
    base, src = two_checkpoints(tmp_path)
    compress_file(src, base=base)
    with Archive.open(src.parent / "model.safetensors.jbr") as archive:
        codecs = {s.meta.name: s.codec for s in archive.stats()}
    assert codecs == {
        "w": "xor-delta/1",
        "b": "xor-delta/1",
        "steps": "zstd/1",  # not a float tensor
        "reshaped": "bytegroup-zstd/1",  # the base tensor has another shape
        "added": "bytegroup-zstd/1",  # not in the base
    }


def test_delta_archive_is_kept_when_its_base_is_missing_or_wrong(tmp_path: Path) -> None:
    base, src = two_checkpoints(tmp_path)
    compress_file(src, base=base)
    archive = src.parent / "model.safetensors.jbr"
    write_safetensors_file(tmp_path / "other.safetensors")
    compress_file(tmp_path / "other.safetensors")
    before = sha(archive)
    with pytest.raises(MissingBaseError):
        decompress_file(archive)
    with pytest.raises(BaseMismatchError):
        decompress_file(archive, base=tmp_path / "other.safetensors.jbr")
    with pytest.raises(FileNotFoundError):
        decompress_file(archive, base=tmp_path / "absent.jbr")
    assert sha(archive) == before
    assert [p.name for p in src.parent.iterdir()] == ["model.safetensors.jbr"]


def test_source_is_kept_when_the_base_is_missing_or_a_delta_archive_without_its_own_base(tmp_path: Path) -> None:
    base, src = two_checkpoints(tmp_path)
    compress_file(src, base=base)
    delta = src.parent / "model.safetensors.jbr"
    (tmp_path / "step3").mkdir()
    nxt = tmp_path / "step3" / "model.safetensors"
    write_safetensors_file(nxt)
    before = sha(nxt)
    with pytest.raises(FileNotFoundError):
        compress_file(nxt, base=tmp_path / "absent.jbr")
    lonely = tmp_path / "x" / "y" / delta.name  # no archive of its own base lies beside it
    lonely.parent.mkdir(parents=True)
    shutil.copy(delta, lonely)
    with pytest.raises(BaseMismatchError, match="is missing or changed"):
        compress_file(nxt, base=lonely)
    assert sha(nxt) == before
    assert [p.name for p in nxt.parent.iterdir()] == ["model.safetensors"]


def restorable_archive(tmp_path: Path, name: str) -> Path:
    src = tmp_path / name
    if name.endswith(".pt"):
        torch.save({"w": torch.ones(3)}, src)
    else:
        write_safetensors_file(src)
    compress_file(src)
    return tmp_path / (name + ".jbr")


def archive_that_fails_to_restore(tmp_path: Path, name: str) -> Path:
    archive = tmp_path / (name + ".jbr")
    if name.endswith(".pt"):
        record = TensorRecord(TensorMeta(name="w", dtype="int64", shape=(1,)), bytes(8))
        write_archive(archive, [record], skeleton={"$t": ["w", {"requires_grad": True}]}, source={"kind": "torch"})
    else:
        archive_with_source(archive, {"kind": "safetensors", "header": '{"w":{"data_offsets":[0,8]}}'})
    return archive


@pytest.mark.parametrize("name", ["optimizer.pt", "model.safetensors"])
@pytest.mark.parametrize("make", [restorable_archive, archive_that_fails_to_restore])
def test_decompress_leaves_a_users_file_named_like_a_temporary(
    tmp_path: Path, name: str, make: Callable[[Path, str], Path]
) -> None:
    archive = make(tmp_path, name)
    user = tmp_path / (name + ".tmp")
    user.write_bytes(b"mine")
    fails = make is archive_that_fails_to_restore
    expect: AbstractContextManager[object] = pytest.raises(ArchiveFormatError) if fails else nullcontext()
    with expect:
        decompress_file(archive)
    assert user.read_bytes() == b"mine"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([user.name, archive.name if fails else name])


@pytest.mark.parametrize("fails", [False, True])
def test_compress_leaves_a_users_file_named_like_a_temporary(tmp_path: Path, fails: bool) -> None:
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    user = tmp_path / "model.safetensors.jbr.tmp"
    user.write_bytes(b"mine")
    if fails:
        with pytest.raises(LossyNotAllowedError):
            compress_file(src, assign=UniformAssigner(CodecChoice(codec_id="quant8-linear/1")))
    else:
        compress_file(src)
    assert user.read_bytes() == b"mine"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([user.name, src.name if fails else src.name + ".jbr"])


@pytest.fixture
def umask_022() -> Iterator[None]:
    old = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(old)


def bits(path: Path) -> int:
    return path.stat().st_mode & 0o777


posix_only = pytest.mark.skipif(os.name != "posix", reason="Windows files have no permission bits")


@posix_only
@pytest.mark.usefixtures("umask_022")
@pytest.mark.parametrize("parts", [None, 2], ids=["one file", "2 parts"])
def test_an_archive_takes_the_bits_of_its_file_and_a_restored_file_those_of_its_archive(
    tmp_path: Path, parts: int | None
) -> None:
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    src.chmod(0o600)
    compress_file(src, parts=parts)
    made = sorted(tmp_path.iterdir())
    assert len(made) == (parts or 1)
    assert {p.name: bits(p) for p in made} == {p.name: 0o600 for p in made}
    (tmp_path / "model.safetensors.jbr").chmod(0o640)
    decompress_file(tmp_path / "model.safetensors.jbr")
    assert bits(src) == 0o640


@posix_only
@pytest.mark.usefixtures("umask_022")
def test_directories_split_and_join_keep_the_bits_and_new_files_get_what_open_gives(tmp_path: Path) -> None:
    (ckpt := tmp_path / "ckpt").mkdir()
    write_safetensors_file(ckpt / "model.safetensors")
    torch.save({"w": torch.ones(3)}, ckpt / "optimizer.pt")
    (ckpt / "model.safetensors").chmod(0o600)
    (ckpt / "optimizer.pt").chmod(0o640)
    compress_dir(ckpt)
    archive = ckpt / "model.safetensors.jbr"
    assert (bits(archive), bits(ckpt / "optimizer.pt.jbr")) == (0o600, 0o640)
    assert [bits(p) for p in split_archive(archive, parts=2)] == [0o600, 0o600]
    join_archive(archive)
    assert bits(archive) == 0o600
    decompress_dir(ckpt)
    assert (bits(ckpt / "model.safetensors"), bits(ckpt / "optimizer.pt")) == (0o600, 0o640)
    # A file with no file before it gets the mode open gives, not the 0o600 of a mkstemp temporary file.
    (tmp_path / "plain").write_bytes(b"")
    write_archive(tmp_path / "new.jbr", [TensorRecord(TensorMeta(name="w", dtype="uint8", shape=(3,)), b"abc")])
    assert bits(tmp_path / "new.jbr") == bits(tmp_path / "plain") == 0o644


def looser_than(allowed: int, seen: dict[str, set[int]]) -> dict[str, list[str]]:
    """The modes seen for each name that let more users read than `allowed` does."""
    return {name: bad for name, found in seen.items() if (bad := sorted(oct(b) for b in found if b & ~allowed))}


@posix_only
@pytest.mark.usefixtures("umask_022")
@pytest.mark.parametrize("parts", [None, 2], ids=["one file", "2 parts"])
def test_no_file_is_ever_more_readable_than_the_file_its_bytes_come_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parts: int | None
) -> None:
    # Every file in the directory, at each rename: a temporary file then holds all its bytes.
    seen: dict[str, set[int]] = {}
    rename = os.replace

    def watched(a: str | os.PathLike[str], b: str | os.PathLike[str]) -> None:
        for p in tmp_path.iterdir():
            seen.setdefault("tmp" if p.name.endswith(".tmp") else p.name, set()).add(bits(p))
        rename(a, b)

    monkeypatch.setattr(os, "replace", watched)
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    src.chmod(0o600)
    compress_file(src, parts=parts)
    assert seen.keys() >= {"tmp", "model.safetensors"}
    assert looser_than(0o600, seen) == {}
    seen.clear()
    decompress_file(tmp_path / "model.safetensors.jbr")
    assert looser_than(0o600, seen) == {}
    assert bits(src) == 0o600


@posix_only
def test_a_file_written_over_one_without_write_bits_keeps_them(tmp_path: Path) -> None:
    final = tmp_path / "new.jbr"
    record = [TensorRecord(TensorMeta(name="w", dtype="uint8", shape=(3,)), b"abc")]
    write_archive(final, record)
    final.chmod(0o444)
    write_archive(final, record)
    assert bits(final) == 0o444


@posix_only
@pytest.mark.parametrize("error", [errno.EPERM, errno.ENOTSUP], ids=["EPERM", "ENOTSUP"])
def test_a_file_system_that_refuses_chmod_compresses_and_restores_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: int
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError(error, os.strerror(error))

    monkeypatch.setattr(os, "chmod", refuse)
    (ckpt := tmp_path / "ckpt").mkdir()
    write_safetensors_file(ckpt / "model.safetensors")
    torch.save({"w": torch.ones(3)}, ckpt / "optimizer.pt")
    digests = {p.name: sha(p) for p in ckpt.iterdir()}
    compress_file(ckpt / "model.safetensors", parts=2)
    decompress_file(ckpt / "model.safetensors.jbr")
    compress_dir(ckpt)
    assert sorted(p.name for p in ckpt.iterdir()) == ["model.safetensors.jbr", "optimizer.pt.jbr"]
    decompress_dir(ckpt)
    assert {p.name: sha(p) for p in ckpt.iterdir()} == digests


# --- linked files ---

LINKS = ["symbolic", "hard"]


def link(target: Path, name: Path, kind: str) -> Path:
    if kind == "symbolic":
        name.symlink_to(target)
    else:
        os.link(target, name)
    return name


def linked_checkpoint(tmp_path: Path, kind: str = "symbolic") -> tuple[Path, Path, Path]:
    """A directory laid out as a Hugging Face hub snapshot: `model.safetensors` is a link (symbolic by default) to a
    blob in another directory. A regular `optimizer.pt` sits beside it. Returns the directory, the link, and the
    blob."""
    (tmp_path / "blobs").mkdir()
    blob = tmp_path / "blobs" / "abc123"
    write_safetensors_file(blob)
    (snapshot := tmp_path / "snapshot").mkdir()
    torch.save({"w": torch.ones(3)}, snapshot / "optimizer.pt")
    return snapshot, link(blob, snapshot / "model.safetensors", kind), blob


def left_alone(path: Path) -> str:
    """The message of the warning for a linked file in a directory."""
    return re.escape(f"{path}: is ") + ".*; left alone"


@pytest.mark.parametrize("kind", LINKS)
def test_compress_dir_leaves_a_linked_file_and_its_target_alone_and_says_so(tmp_path: Path, kind: str) -> None:
    snapshot, linked, blob = linked_checkpoint(tmp_path, kind)
    digest = sha(blob)
    assert checkpoint_files(snapshot) == [snapshot / "optimizer.pt"]
    assert checkpoint_files(snapshot, links=True) == [linked, snapshot / "optimizer.pt"]
    with pytest.warns(jabara.errors.LinkLeftAloneWarning, match=left_alone(linked)):
        infos = compress_dir(snapshot)
    assert [Path(i.path).name for i in infos] == ["optimizer.pt.jbr"]
    assert sorted(p.name for p in snapshot.iterdir()) == ["model.safetensors", "optimizer.pt.jbr"]
    assert linked.is_symlink() == (kind == "symbolic")
    assert linked.samefile(blob)
    assert sha(blob) == digest


def test_a_directory_that_holds_only_links_is_no_checkpoint_directory(tmp_path: Path) -> None:
    snapshot, _, _ = linked_checkpoint(tmp_path)
    (snapshot / "optimizer.pt").unlink()
    assert checkpoint_files(snapshot) == []
    assert checkpoint_dirs(tmp_path) == []
    assert checkpoint_dirs(tmp_path, links=True) == [snapshot]


@pytest.mark.parametrize("kind", LINKS)
def test_compress_file_refuses_a_linked_file(tmp_path: Path, kind: str) -> None:
    _, linked, blob = linked_checkpoint(tmp_path, kind)
    digest = sha(blob)
    with pytest.raises(ValueError, match="compress and decompress leave such a file alone"):
        compress_file(linked)
    assert linked.is_symlink() == (kind == "symbolic")
    assert sha(blob) == digest
    assert not linked.with_name(linked.name + ".jbr").exists()


@pytest.mark.parametrize("kind", LINKS)
def test_decompress_leaves_a_linked_archive_and_its_target_alone(tmp_path: Path, kind: str) -> None:
    (blobs := tmp_path / "blobs").mkdir()
    write_safetensors_file(blobs / "model.safetensors")
    compress_file(blobs / "model.safetensors")
    archive = blobs / "model.safetensors.jbr"
    digest = sha(archive)
    (snapshot := tmp_path / "snapshot").mkdir()
    linked = link(archive, snapshot / archive.name, kind)
    with pytest.raises(ValueError, match="compress and decompress leave such a file alone"):
        decompress_file(linked)
    with pytest.warns(jabara.errors.LinkLeftAloneWarning, match=left_alone(linked)):
        assert decompress_dir(snapshot) == []
    assert sorted(p.name for p in snapshot.iterdir()) == [archive.name]
    assert linked.samefile(archive)
    assert sha(archive) == digest


@posix_only
@pytest.mark.usefixtures("umask_022")
@pytest.mark.parametrize("kind", LINKS)
def test_decompress_with_keep_restores_through_a_linked_archive(tmp_path: Path, kind: str) -> None:
    # Restoring with keep only reads the archive, as jabara.hf does on resume, so a link changes nothing.
    (blobs := tmp_path / "blobs").mkdir()
    write_safetensors_file(blobs / "model.safetensors")
    digest = sha(blobs / "model.safetensors")
    compress_file(blobs / "model.safetensors")
    archive = blobs / "model.safetensors.jbr"
    archive.chmod(0o640)
    (snapshot := tmp_path / "snapshot").mkdir()
    linked = link(archive, snapshot / archive.name, kind)
    assert decompress_file(linked, keep=True) == snapshot / "model.safetensors"
    assert sha(snapshot / "model.safetensors") == digest
    assert bits(snapshot / "model.safetensors") == 0o640
    (snapshot / "model.safetensors").unlink()
    assert decompress_dir(snapshot, keep=True) == [snapshot / "model.safetensors"]
    assert sha(snapshot / "model.safetensors") == digest
    assert linked.samefile(archive)


@pytest.mark.parametrize("renamed", [False, True], ids=["base", "renamed base"])
def test_decompress_dir_refuses_to_delete_the_base_of_a_linked_delta_archive_it_leaves_alone(
    tmp_path: Path, renamed: bool
) -> None:
    (d := tmp_path / "ckpt").mkdir()
    write_safetensors_file(d / "a.safetensors")
    write_safetensors_file(d / "b.safetensors")
    compress_file(d / "a.safetensors")
    compress_file(d / "b.safetensors", base=d / "a.safetensors.jbr")
    if renamed:  # a base is found by its index CRC-32 alone, so the delta archive still reads it under a new name
        (d / "a.safetensors.jbr").rename(d / "c.safetensors.jbr")
    (tmp_path / "backup").mkdir()
    link(d / "b.safetensors.jbr", tmp_path / "backup" / "b.safetensors.jbr", "hard")
    before = {p.name: sha(p) for p in d.iterdir()}
    with pytest.raises(ValueError, match=re.escape("b.safetensors.jbr")):
        decompress_dir(d)
    assert {p.name: sha(p) for p in d.iterdir()} == before


@pytest.mark.parametrize("kind", ["symbolic", "hard"])
def test_decompress_dir_deletes_nothing_beside_a_linked_archive_it_leaves_alone_whose_index_does_not_open(
    tmp_path: Path, kind: str
) -> None:
    """The linked archive might be written against the archives this call would delete, and nothing tells: its
    error is raised before anything changes."""
    (d := tmp_path / "ckpt").mkdir()
    (store := tmp_path / "store").mkdir()
    write_safetensors_file(d / "a.safetensors")
    write_safetensors_file(store / "b.safetensors")
    compress_file(d / "a.safetensors")
    compress_file(store / "b.safetensors", base=d / "a.safetensors.jbr")
    delta = store / "b.safetensors.jbr"
    os.truncate(delta, delta.stat().st_size // 2)
    link(delta, d / "b.safetensors.jbr", kind)
    before = on_disk(tmp_path)
    with pytest.raises(ArchiveFormatError, match=re.escape("b.safetensors.jbr")):
        decompress_dir(d)
    assert on_disk(tmp_path) == before


def on_disk(root: Path) -> dict[Path, tuple[str, str]]:
    """Every file and link under `root`: a link by its target, a file by its digest."""
    return {
        p: ("link", str(p.readlink())) if p.is_symlink() else ("file", sha(p))
        for p in root.rglob("*")
        if p.is_symlink() or p.is_file()
    }


@pytest.mark.parametrize("alias", ["link", "link to a link", "link to a copy elsewhere"])
def test_decompress_dir_keeps_a_base_whose_other_name_is_a_link_to_it(tmp_path: Path, alias: str) -> None:
    # A link that stays is a copy of a base only when it reaches another file than the archive that goes.
    (d := tmp_path / "ckpt").mkdir()
    (store := tmp_path / "store").mkdir()
    write_safetensors_file(d / "a.safetensors")
    write_safetensors_file(d / "b.safetensors")
    base = compress_file(d / "a.safetensors").path
    compress_file(d / "b.safetensors", base=base)
    delta = (d / "b.safetensors.jbr").rename(store / "b.safetensors.jbr")
    link(delta, d / "b.safetensors.jbr", "symbolic")
    if alias == "link":
        link(Path("a.safetensors.jbr"), d / "alias.safetensors.jbr", "symbolic")
    elif alias == "link to a link":
        link(Path("a.safetensors.jbr"), d / "alias.safetensors.jbr", "symbolic")
        link(Path("alias.safetensors.jbr"), d / "alias2.safetensors.jbr", "symbolic")
    else:
        shutil.copyfile(base, copy := store / "a-copy.safetensors.jbr")
        link(copy, d / "alias.safetensors.jbr", "symbolic")
    before = on_disk(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", jabara.errors.LinkLeftAloneWarning)
        if alias == "link to a copy elsewhere":
            assert decompress_dir(d) == [d / "a.safetensors"]
        else:
            with pytest.raises(ValueError, match=re.escape("b.safetensors.jbr")):
                decompress_dir(d)
            assert on_disk(tmp_path) == before
    # Every archive left behind still restores.
    bases = [p for p in d.glob("*.jbr") if p.exists() and not p.samefile(delta)]
    assert decompress_file(delta, keep=True, base=bases) == store / "b.safetensors"


@posix_only
@pytest.mark.parametrize(("mode", "parts"), [(0o640, None), (0o640, 2), (0o444, None)])
def test_an_archive_has_its_bits_on_disk_before_its_source_is_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: int, parts: int | None
) -> None:
    # A power loss after the delete must not leave the archive at 0o600: its bits are synced first.
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    src.chmod(mode)
    events: list[str] = []
    chmod, fsync, unlink = os.chmod, os.fsync, Path.unlink

    def chmodded(path: str | os.PathLike[str], m: int, **kwargs: object) -> None:
        events.append("chmod" if m == mode else "other")
        chmod(path, m, **kwargs)  # type: ignore[arg-type]

    def synced(fd: int) -> None:
        events.append("fsync")
        fsync(fd)

    def unlinked(self: Path, missing_ok: bool = False) -> None:
        if self == src:
            events.append("delete")
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(os, "chmod", chmodded)
    monkeypatch.setattr(os, "fsync", synced)
    monkeypatch.setattr(Path, "unlink", unlinked)
    compress_file(src, parts=parts)
    last_chmod = max(i for i, e in enumerate(events) if e == "chmod")
    assert "fsync" in events[last_chmod : events.index("delete")]
    assert all(bits(p) == mode for p in tmp_path.iterdir())


@posix_only
@pytest.mark.parametrize("mode", [0o644, 0o400], ids=["0644", "0400"])
@pytest.mark.parametrize("step", ["compress", "compress in parts", "split", "decompress"])
def test_every_file_has_its_bits_before_it_takes_its_final_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: int, step: str
) -> None:
    # A file under its final name is never at 0o600 when its bits are something else, not even until a crash.
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    src.chmod(mode)
    if step in ("split", "decompress"):
        compress_file(src)
    renamed: list[tuple[str, int]] = []
    real = os.replace

    def replaced(a: str | os.PathLike[str], b: str | os.PathLike[str], **kwargs: object) -> None:
        if not os.fspath(b).endswith(".tmp"):  # not an old part set aside
            renamed.append((Path(b).name, bits(Path(a))))
        real(a, b, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "replace", replaced)
    archive = src.with_name(src.name + ".jbr")
    if step == "compress":
        compress_file(src)
    elif step == "compress in parts":
        compress_file(src, parts=2)
    elif step == "split":
        split_archive(archive, parts=2)
    else:
        decompress_file(archive)
    assert len(renamed) == (1 if step in ("compress", "decompress") else 2)
    assert all(m == mode for _, m in renamed), [(n, oct(m)) for n, m in renamed]


@pytest.mark.parametrize("kind", LINKS)
def test_a_base_directory_with_a_linked_file_and_no_archive_of_it_is_refused(tmp_path: Path, kind: str) -> None:
    snapshot, linked, _ = linked_checkpoint(tmp_path, kind)
    (snapshot / "optimizer.pt").unlink()
    write_safetensors_file(snapshot / "other.safetensors")
    with pytest.warns(jabara.errors.LinkLeftAloneWarning):
        compress_dir(snapshot)
    src = tmp_path / "next" / "other.safetensors"
    src.parent.mkdir()
    write_safetensors_file(src)
    with pytest.raises(ValueError, match=f"holds {linked.name} without an archive"):
        compress_file(src, base=snapshot)
    assert sorted(p.name for p in src.parent.iterdir()) == [src.name]


def test_load_records_still_reads_a_linked_checkpoint_file(tmp_path: Path) -> None:
    # Reading follows links: comparing two hub snapshots changes nothing on disk.
    snapshot, _, _ = linked_checkpoint(tmp_path)
    assert "model.safetensors/w" in {r.meta.name for r in load_records(snapshot)}


def test_archive_differs_restores_the_archive(tmp_path: Path) -> None:
    src = tmp_path / "model.safetensors"
    write_safetensors_file(src)
    archive = Path(compress_file(src, keep=True).path)
    assert archive_differs(src, archive) is None
    tensors = load_file(src)
    tensors["w"][3, 4] += 1
    save_file(tensors, str(src), metadata={"format": "pt"})
    changed = archive_differs(src, archive)
    assert changed is not None
    assert changed.side == "file"
    assert re.fullmatch(
        r"the archive restores \d+ bytes with CRC-32 \w{8}, not the \d+ bytes with CRC-32 \w{8} of the file",
        changed.reason,
    )
    # A delta archive restores only with its base, and the reason names the base.
    other = tmp_path / "other" / "model.safetensors"
    other.parent.mkdir()
    shutil.copyfile(src, other)
    delta = Path(compress_file(other, keep=True, base=archive).path)
    assert archive_differs(other, delta, base=archive) is None
    with Archive.open(archive) as a:
        crc = a.index_crc
    assert archive_differs(other, delta) == Mismatch(
        side="base", reason=f"base {archive.name} (index crc {crc}) is missing or changed"
    )
    lossy = UniformAssigner(CodecChoice(codec_id="quant8-linear/1"))
    delta.unlink()  # it needs the archive that the next line replaces, which compress_file would refuse
    compress_file(src, keep=True, assign=lossy, allow_lossy=True)
    found = archive_differs(src, archive)
    assert found is not None
    # Its index records the CRC-32s of the lossy bytes, so the file cannot be compared with what was compressed.
    assert found.side == "unchecked"
    assert found.reason.endswith(
        f" is stored lossy, so the archive cannot give the file back, and {src} cannot be compared with a lossy archive"
    )


def test_compress_dir_publishes_no_way_to_leave_files_out() -> None:
    # Only the command leaves the files of a --keep rerun alone; the library takes every checkpoint file.
    assert list(inspect.signature(compress_dir).parameters) == [
        "path",
        "keep",
        "threads",
        "assign",
        "allow_lossy",
        "base",
        "part_size",
        "parts",
    ]


@pytest.mark.parametrize(
    ("name", "change"),
    [("optimizer.pt", "no remainder"), ("optimizer.pt", "a longer remainder"), ("model.safetensors", "a remainder")],
)
def test_a_remainder_on_one_side_only_differs_and_raises_nothing(tmp_path: Path, name: str, change: str) -> None:
    # No format makes this today (a torch zip always has a remainder, a safetensors file never has one), so the
    # comparison is given the state directly: a missing or grown remainder must read as a difference, not a KeyError.
    from jabara.files import _differs
    from jabara.formats import format_of_file

    src = tmp_path / name
    if name == "optimizer.pt":
        torch.save({"state": {0: {"m": torch.arange(64, dtype=torch.float32)}}}, src)
    else:
        write_safetensors_file(src)
    compress_file(src, keep=True)
    fmt = format_of_file(src)
    split = fmt.split(src)
    with Archive.open(f"{src}.jbr") as a:
        index = a.index
    assert _differs(fmt.kind, split, index) is None
    remainder = {"no remainder": b"", "a longer remainder": split.remainder + b"\0", "a remainder": b"\0"}[change]
    assert _differs(fmt.kind, split._replace(remainder=remainder), index) == "it differs outside its tensors"
