"""Durable atomic replacement of a file. See DESIGN.md, "Archive format, version 1"."""

from __future__ import annotations

import os
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def writing(final: str | os.PathLike[str]) -> Iterator[Path]:
    """Create an empty file next to `final` under a name no existing file has and yield its path for the caller to
    write. Leaving the block `replace`s it onto `final`; an exception, from the block or from `replace`, deletes it
    instead. A fixed name such as `final + ".tmp"` could be a user's file.
    """
    tmp = _create(final)
    try:
        yield tmp
        replace(tmp, final)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


@contextmanager
def scratch(near: str | os.PathLike[str]) -> Iterator[Path]:
    """`writing` without the rename: an empty file next to `near`, under a name no existing file has, deleted when the
    block ends. For bytes that another file is made from."""
    tmp = _create(near)
    try:
        yield tmp
    finally:
        tmp.unlink(missing_ok=True)


def _create(final: str | os.PathLike[str]) -> Path:
    while True:
        tmp = Path(f"{os.fspath(final)}.{secrets.token_hex(4)}.tmp")
        try:
            # Not tempfile.mkstemp: its mode 0o600 would carry over to the finished file.
            os.close(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
        except FileExistsError:
            continue
        return tmp


def replace(tmp: str | os.PathLike[str], final: str | os.PathLike[str]) -> None:
    """Rename the finished file `tmp` to `final` so that, once this returns, a crash or power loss leaves `final`
    complete: the file's data reaches stable storage before the rename, and the rename itself after it, where the
    platform can sync a directory (POSIX). Callers delete the source a file was made from right after this.
    On macOS, `fsync` reaches the drive but not past its write cache, which takes `F_FULLFSYNC`; that is not done.
    """
    with Path(tmp).open("r+b") as f:
        os.fsync(f.fileno())
    # Python 3.10's Path.replace calls the os.replace pathlib bound at import, which a patched os.replace never sees.
    os.replace(tmp, final)  # noqa: PTH105 - see above
    if os.name == "posix":
        fd = os.open(Path(os.path.abspath(final)).parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
