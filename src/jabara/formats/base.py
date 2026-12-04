"""The interface of a checkpoint file format. See DESIGN.md, "Checkpoint file formats"."""

from __future__ import annotations

__all__ = [
    "HEAD",
    "CheckpointFormat",
    "Split",
    "TensorBytes",
]

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, ClassVar, NamedTuple

from pydantic import JsonValue

from jabara.types import Buffer, TensorRecord, as_memoryview

#: How many bytes of a file `CheckpointFormat.claims` sees.
HEAD = 128


_NOT_BYTES = (
    "a TensorBytes is not bytes: write its buffers in order (out.writelines(tensor)), or take the tensor whole "
    "with tensor.read()"
)


class TensorBytes:
    """The bytes of one tensor as `CheckpointFormat.join` receives them: its size, and its buffers in order.

    `len(tensor)` is the size in bytes, known before any byte is read. Iterating gives the bytes as bytes-like
    buffers in order, each `len(buffer)` bytes long; a tensor of no bytes may give none. A restore decodes the next
    buffers only as `join` takes them, so no tensor is held whole, and a tensor can be iterated once: a second
    iteration, or `read` after one, raises `RuntimeError`. A format that takes the next tensor before it took every
    buffer of this one stays correct: the rest of this one is kept in memory for it, which costs that tensor's size.

    A `join` reads the tensors from one thread at a time, one after another; taking the next before it finished this
    one is allowed and keeps the rest of this one. The thread may be another than the one that called `join`, but
    reading from two threads at once, such as one thread taking the next tensor while another still reads this one,
    is not supported and can raise `ValueError`.

    It is not `bytes`. `bytes(tensor)` raises `TypeError` and so does, from Python 3.12, any use of it as a buffer
    (`out.write(tensor)`, `zlib.crc32(tensor)`); before 3.12 those raise a `TypeError` from Python itself, and some,
    such as `bytearray(tensor)`, take its first buffer before they raise. A format that needs the tensor whole calls
    `read`.

    `TensorBytes(data)` holds a tensor that is already in memory, as one buffer, for a caller of `join` and for tests.
    """

    __slots__ = ("_buffers", "_nbytes")

    def __init__(self, data: Buffer) -> None:
        view = as_memoryview(data)
        self._nbytes = view.nbytes
        self._buffers: Iterator[bytes | bytearray | memoryview] | None = iter((view,))

    @classmethod
    def _streamed(cls, nbytes: int, buffers: Iterator[bytes | bytearray | memoryview]) -> TensorBytes:
        """A tensor of `nbytes` bytes whose buffers `buffers` gives as they are taken."""
        tensor = cls.__new__(cls)
        tensor._nbytes, tensor._buffers = nbytes, buffers  # noqa: SLF001 - the class's own constructor
        return tensor

    def __len__(self) -> int:
        return self._nbytes

    def __iter__(self) -> Iterator[bytes | bytearray | memoryview]:
        buffers, self._buffers = self._buffers, None
        if buffers is None:
            raise RuntimeError("the bytes of this tensor were already taken: a TensorBytes can be iterated once")
        return buffers

    def read(self) -> bytearray:
        """The whole tensor in one new buffer. It costs memory of the tensor's size, which a format that writes the
        buffers as they come does not spend."""
        whole = bytearray(self._nbytes)
        at = 0
        for part in self:
            whole[at : at + len(part)] = part
            at += len(part)
        return whole

    if not TYPE_CHECKING:  # at run time only, so that a type checker still rejects a TensorBytes used as bytes

        def __bytes__(self) -> bytes:
            raise TypeError(_NOT_BYTES)

        def __buffer__(self, flags: int, /) -> memoryview:
            raise TypeError(_NOT_BYTES)


class Split(NamedTuple):
    """A checkpoint file taken apart: its tensors, and what restores the file around them."""

    #: The tensors, in the order `join` takes their bytes back.
    records: list[TensorRecord]
    #: What `join` needs besides the bytes, as JSON. The archive index stores it with `kind`.
    source: dict[str, JsonValue]
    #: The bytes of the file that are not tensor data, if the format keeps any. The archive stores them as one more
    #: tensor of dtype `uint8` and role `other`, so a codec compresses them too.
    remainder: bytes = b""
    #: Why only a lossless archive gives back a file its framework reads, such as a checksum of the tensors that the
    #: file keeps where `join` cannot rewrite it; empty when a lossy codec may store the tensors.
    lossless_only: str = ""


class CheckpointFormat(ABC):
    """Base class of every checkpoint file format. A subclass sets `kind`, `names`, `in_directory`, and
    `frameworks`, implements `split` and `join`, and is registered with `@register_format`.

    `join(split(path))` must rebuild the file byte for byte when the tensors come back bit for bit. `split` only
    reads: it never runs code that the file holds. It takes a pickle apart from its opcodes without running it; the only
    unpickler it may call is PyTorch's restricted one, `torch.load(weights_only=True)`, and only under torch 2.10 or
    later on a file that starts with a zip header.

    A format may take a name pattern that another format takes too, such as `*.ckpt`, if one of the two overrides
    `claims`. For a file of such a name, the registry asks the formats that override it, in the order they were
    registered, and gives the file to the format that does not when none claims it.
    """

    #: Recorded in the archive index as `source["kind"]`; a reader finds the format by it, so it never changes.
    kind: ClassVar[str]
    #: `fnmatch` patterns of the file names this format takes when a file is named on its own.
    names: ClassVar[tuple[str, ...]]
    #: `fnmatch` patterns of the file names `compress_dir` takes from a checkpoint directory.
    in_directory: ClassVar[tuple[str, ...]]
    #: (framework, file names) pairs for the formats reference page.
    frameworks: ClassVar[tuple[tuple[str, str], ...]]

    def claims(self, head: bytes) -> bool:
        """Whether a file that begins with `head` (its first `HEAD` bytes, fewer in a shorter file) is one of this
        format's. Asked only when several formats take the file's name; a format that does not override it takes
        what the others do not claim, and reports what is wrong with a file that is not its own either."""
        del head
        return True

    @abstractmethod
    def split(self, path: Path) -> Split:
        """Take the file at `path` apart. Raises `ArchiveFormatError` for a file this format cannot take."""

    @abstractmethod
    def join(
        self,
        source: dict[str, JsonValue],
        remainder: bytes,
        tensors: Iterable[TensorBytes],
        out: BinaryIO,
        *,
        exact: bool,
    ) -> None:
        """Write the file to `out`, an empty file open for writing, from `source` (as `split` returned it, without the
        `kind` and `remainder` that the archive index adds), `remainder`, and the bytes of each record in the order
        `split` returned them, each a `TensorBytes`: its size, then its buffers as `join` takes them. A `join` that
        writes each tensor's buffers as they come holds no tensor whole. `exact` is true when every tensor came back bit for bit, so the file must come back byte
        for byte; a format that can check that does. When `exact` is true, `join` writes from the start to the end
        without seeking or reading, so `out` may be a sink that keeps only a checksum: `compress_file` checks the
        restore that way before it deletes the original. When it is false, `out` is also readable and seekable. Raises
        `ArchiveFormatError` for a `source` it cannot use; the message does not name the file, which the caller does."""
