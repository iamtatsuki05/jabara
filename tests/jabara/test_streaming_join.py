"""What `CheckpointFormat.join` receives, `TensorBytes`: its rules, formats that take the tensors in other orders, and
a restore that fails part way through a tensor."""

from __future__ import annotations

import io
import json
import re
import threading
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import BinaryIO, ClassVar

import numpy as np
import pytest
import torch
from pydantic import JsonValue

from jabara.assign import CodecChoice, UniformAssigner
from jabara.codecs import Codec, register_codec
from jabara.container import CHUNK_SIZE, Archive, write_archive
from jabara.errors import ChecksumError
from jabara.files import compress_file, decompress_file, export_weights
from jabara.formats import Safetensors, TensorBytes, registry
from jabara.schemas import WeightsSchema
from jabara.torch import load_state, save_state
from jabara.types import TensorMeta, TensorRecord

# --- the rules of TensorBytes


def test_its_length_is_known_without_reading_it() -> None:
    tensor = TensorBytes(np.arange(6, dtype="<f4"))
    assert len(tensor) == 24
    assert b"".join(tensor) == np.arange(6, dtype="<f4").tobytes()


def test_it_is_iterated_once() -> None:
    tensor = TensorBytes(b"abcd")
    assert b"".join(tensor) == b"abcd"
    with pytest.raises(RuntimeError, match="iterated once"):
        iter(tensor)
    with pytest.raises(RuntimeError, match="iterated once"):
        tensor.read()


def test_read_gives_it_whole() -> None:
    tensor = TensorBytes(memoryview(b"abcd"))
    assert tensor.read() == b"abcd"
    with pytest.raises(RuntimeError, match="iterated once"):
        list(tensor)


def test_a_tensor_of_no_bytes() -> None:
    assert len(TensorBytes(b"")) == 0
    assert TensorBytes(b"").read() == b""
    assert b"".join(TensorBytes(np.zeros(0, "<f4"))) == b""


@pytest.mark.parametrize(
    "use",
    [bytes, lambda t: io.BytesIO().write(t), lambda t: b"".join([t]), lambda t: io.BytesIO().writelines([t])],
    ids=["bytes", "write", "join", "writelines"],
)
def test_used_as_bytes_it_raises_type_error_and_gives_up_none_of_its_bytes(
    use: Callable[[TensorBytes], object],
) -> None:
    tensor = TensorBytes(b"abcd")
    with pytest.raises(TypeError, match="TensorBytes"):
        use(tensor)
    assert tensor.read() == b"abcd"


def test_bytes_of_it_says_what_to_do_instead() -> None:
    with pytest.raises(TypeError, match=re.escape("write its buffers in order (out.writelines(tensor))")):
        bytes(TensorBytes(b"abcd"))  # type: ignore[arg-type]


# --- formats that take the tensors in other orders, on a restore that streams

CHUNK = 4 << 10


def _safetensors(directory: Path, sizes: list[int]) -> tuple[Path, Path]:
    """A safetensors file of float32 tensors of `sizes` bytes and its archive in chunks of `CHUNK` bytes, so a tensor
    of more than `CHUNK` bytes comes back in several buffers."""
    rng = np.random.default_rng(len(sizes))
    records = [
        TensorRecord(TensorMeta(name=f"t{i}", dtype="float32", shape=(n // 4,)), rng.bytes(n))
        for i, n in enumerate(sizes)
    ]
    header, at = {}, 0
    for r in records:
        header[r.meta.name] = {"dtype": "F32", "shape": list(r.meta.shape), "data_offsets": [at, at + r.meta.nbytes]}
        at += r.meta.nbytes
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    src = directory / "model.safetensors"
    src.write_bytes(len(blob).to_bytes(8, "little") + blob + b"".join(bytes(r.data) for r in records))
    archive = directory / "model.safetensors.jbr"
    write_archive(archive, records, source={"kind": "safetensors", "header": blob.decode()}, chunk_size=CHUNK)
    return src, archive


class Collects(Safetensors):
    """Takes every tensor before it writes any (`list`), or one buffer of each before the rest (`first-buffers`)."""

    def __init__(self, how: str) -> None:
        self.how = how

    def join(
        self,
        source: dict[str, JsonValue],
        remainder: bytes,
        tensors: Iterable[TensorBytes],
        out: BinaryIO,
        *,
        exact: bool,
    ) -> None:
        if self.how == "list":
            super().join(source, remainder, list(tensors), out, exact=exact)
            return
        started = []
        for tensor in tensors:
            buffers = iter(tensor)
            started.append((bytes(next(buffers, b"")), buffers))
        whole = [TensorBytes(b"".join([first, *rest])) for first, rest in started]
        super().join(source, remainder, whole, out, exact=exact)


class UsesBytes(Safetensors):
    """The `join` of a format written for 0.2.1, which took each tensor as `bytes`."""

    def join(
        self,
        source: dict[str, JsonValue],
        remainder: bytes,
        tensors: Iterable[TensorBytes],
        out: BinaryIO,
        *,
        exact: bool,
    ) -> None:
        out.writelines(tensors)  # type: ignore[arg-type]


SIZES = [CHUNK * 5 + 4, 0, CHUNK, 8, CHUNK * 3]  # several buffers, none, exactly one, less than one, several


@pytest.mark.parametrize("threads", [1, 8])
@pytest.mark.parametrize("how", ["list", "first-buffers"])
def test_a_format_that_takes_the_next_tensor_before_this_one_is_written_restores_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str, threads: int
) -> None:
    src, archive = _safetensors(tmp_path, SIZES)
    before = src.read_bytes()
    src.unlink()
    monkeypatch.setitem(registry._FORMATS, "safetensors", Collects(how))
    decompress_file(archive, threads=threads)
    assert src.read_bytes() == before


class ReadsOnAnotherThread(Safetensors):
    """Reads every tensor, one after another, on one thread that is not the one that called `join`."""

    def join(
        self,
        source: dict[str, JsonValue],
        remainder: bytes,
        tensors: Iterable[TensorBytes],
        out: BinaryIO,
        *,
        exact: bool,
    ) -> None:
        whole: list[TensorBytes] = []
        worker = threading.Thread(target=lambda: whole.extend(TensorBytes(t.read()) for t in tensors))
        worker.start()
        worker.join()
        super().join(source, remainder, whole, out, exact=exact)


@pytest.mark.parametrize("threads", [1, 4])
def test_a_format_that_reads_the_tensors_on_one_other_thread_restores_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threads: int
) -> None:
    src, archive = _safetensors(tmp_path, SIZES)
    before = src.read_bytes()
    src.unlink()
    monkeypatch.setitem(registry._FORMATS, "safetensors", ReadsOnAnotherThread())
    decompress_file(archive, threads=threads)
    assert src.read_bytes() == before


def test_a_format_that_writes_a_tensor_as_bytes_fails_on_the_first_and_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, archive = _safetensors(tmp_path, SIZES)
    src.unlink()
    monkeypatch.setitem(registry._FORMATS, "safetensors", UsesBytes())
    with pytest.raises(TypeError, match="TensorBytes"):
        decompress_file(archive)
    assert [p.name for p in tmp_path.iterdir()] == [archive.name]


# --- a chunk that fails part way through a tensor, after earlier chunks reached the file

MARK = b"jabara test: fail at this chunk"


@register_codec
class FailsAtMark(Codec):
    """Stores the bytes as they are. While `raises` is set, decoding a chunk that starts with `MARK` raises it."""

    id = "test-fails-at-mark/1"
    lossless = True
    needs_ref = False
    raises: ClassVar[type[BaseException] | None] = None

    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes:
        return bytes(data)

    def decode(self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None) -> bytes:
        if FailsAtMark.raises is not None and bytes(payload[: len(MARK)]) == MARK:
            raise FailsAtMark.raises("injected")
        return bytes(payload)


ASSIGN = UniformAssigner(CodecChoice(codec_id=FailsAtMark.id))
#: The chunk of the first tensor (of three) that fails: one in the middle, and its last, before the next tensor.
AT = {"middle": 1, "end": 2}


def _big(at: int) -> np.ndarray[tuple[int], np.dtype[np.float32]]:
    """A float32 tensor of three chunks whose chunk `at` starts with `MARK`."""
    raw = np.zeros(3 * CHUNK_SIZE, np.uint8)
    raw[at * CHUNK_SIZE : at * CHUNK_SIZE + len(MARK)] = np.frombuffer(MARK, np.uint8)
    return raw.view("<f4")


def _checkpoint(directory: Path, kind: str, at: int) -> Path:
    """A checkpoint of a three-chunk tensor `big.weight` and a small one after it, as a safetensors or torch file."""
    directory.mkdir()
    tensors = {"big.weight": torch.from_numpy(_big(at)), "small.weight": torch.ones(4)}
    if kind == "torch":
        src = directory / "model.pt"
        torch.save(tensors, src)
    else:
        from safetensors.torch import save_file

        src = directory / "model.safetensors"
        save_file(tensors, src)
    return src


def _pool_threads() -> list[str]:
    return sorted(t.name for t in threading.enumerate() if t.name.startswith("ThreadPoolExecutor"))


@pytest.fixture(params=[ValueError, KeyboardInterrupt], ids=["error", "interrupt"])
def raises(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[type[BaseException]]:
    monkeypatch.setattr(FailsAtMark, "raises", None)
    yield request.param
    assert _pool_threads() == []


def _arm(monkeypatch: pytest.MonkeyPatch, raises: type[BaseException]) -> type[BaseException]:
    monkeypatch.setattr(FailsAtMark, "raises", raises)
    return ChecksumError if raises is ValueError else KeyboardInterrupt


def _message(archive: str, at: int) -> str:
    return rf"{archive}: tensor '[^']+' chunk {at}: "


@pytest.mark.parametrize("where", list(AT))
@pytest.mark.parametrize("kind", ["safetensors", "torch"])
@pytest.mark.parametrize("threads", [1, 4])
def test_decompress_that_fails_in_a_tensor_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raises: type[BaseException], where: str, kind: str, threads: int
) -> None:
    src = _checkpoint(tmp_path / "c", kind, AT[where])
    compress_file(src, assign=ASSIGN)
    archive = src.with_name(src.name + ".jbr")
    expected = _arm(monkeypatch, raises)
    with pytest.raises(
        expected, match=_message(re.escape(str(archive)), AT[where]) if expected is ChecksumError else None
    ):
        decompress_file(archive, threads=threads)
    assert [p.name for p in src.parent.iterdir()] == [archive.name]


@pytest.mark.parametrize("where", list(AT))
@pytest.mark.parametrize("kind", ["safetensors", "torch"])
def test_a_restore_check_that_fails_in_a_tensor_keeps_the_original_and_leaves_no_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raises: type[BaseException], where: str, kind: str
) -> None:
    src = _checkpoint(tmp_path / "c", kind, AT[where])
    before = src.read_bytes()
    expected = _arm(monkeypatch, raises)
    with pytest.raises(expected, match=_message(r".*\.jbr\S*", AT[where]) if expected is ChecksumError else None):
        compress_file(src, assign=ASSIGN)
    assert [p.name for p in src.parent.iterdir()] == [src.name]
    assert src.read_bytes() == before


@pytest.mark.parametrize("where", list(AT))
@pytest.mark.parametrize("kind", ["safetensors", "state"])
def test_export_weights_that_fails_in_a_tensor_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raises: type[BaseException], where: str, kind: str
) -> None:
    """A safetensors archive gives its file back; any other, here one of `save_state`, a new file of its weights."""
    if kind == "state":
        archive = tmp_path / "state.jbr"
        save_state(
            {"big": torch.from_numpy(_big(AT[where])), "small": torch.ones(4)},
            archive,
            schema=WeightsSchema(),
            assign=ASSIGN,
        )
    else:
        src = _checkpoint(tmp_path / "c", kind, AT[where])
        compress_file(src, assign=ASSIGN)
        archive = src.with_name(src.name + ".jbr")
    out = tmp_path / "out"
    out.mkdir()
    expected = _arm(monkeypatch, raises)
    with pytest.raises(
        expected, match=_message(re.escape(str(archive)), AT[where]) if expected is ChecksumError else None
    ):
        export_weights(archive, out / "weights.safetensors")
    assert list(out.iterdir()) == []


@pytest.mark.parametrize("where", list(AT))
def test_load_state_of_a_torch_file_that_fails_in_a_tensor_raises_that(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raises: type[BaseException], where: str
) -> None:
    src = _checkpoint(tmp_path / "c", "torch", AT[where])
    compress_file(src, assign=ASSIGN)
    archive = src.with_name(src.name + ".jbr")
    expected = _arm(monkeypatch, raises)
    with pytest.raises(
        expected, match=_message(re.escape(str(archive)), AT[where]) if expected is ChecksumError else None
    ):
        load_state(archive)
    assert [p.name for p in src.parent.iterdir()] == [archive.name]


def test_the_failing_chunk_is_where_the_tests_say(tmp_path: Path) -> None:
    src = _checkpoint(tmp_path / "c", "safetensors", AT["end"])
    compress_file(src, assign=ASSIGN)
    with Archive.open(src.with_name(src.name + ".jbr")) as archive:
        assert archive.chunk_lengths("big.weight") == [CHUNK_SIZE] * 3
