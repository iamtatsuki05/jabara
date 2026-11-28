"""Durable atomic replacement of a file. See DESIGN.md, "Archive format, version 1"."""

from __future__ import annotations

import os
import secrets


def new_tmp(final: str | os.PathLike[str]) -> str:
    """Create an empty file next to `final` under a name no existing file has and return its path, for the caller
    to write and then `replace` onto `final`, or delete. A fixed name such as `final + ".tmp"` could be a user's file.
    """
    while True:
        tmp = f"{os.fspath(final)}.{secrets.token_hex(4)}.tmp"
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
    with open(tmp, "r+b") as f:
        os.fsync(f.fileno())
    os.replace(tmp, final)
    if os.name == "posix":
        fd = os.open(os.path.dirname(os.path.abspath(final)), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
