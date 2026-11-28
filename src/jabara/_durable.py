"""Durable atomic replacement of a file. See DESIGN.md, "Archive format, version 1"."""

from __future__ import annotations

import os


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
