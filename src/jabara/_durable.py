"""Durable atomic replacement of a file. See DESIGN.md, "Archive format, versions 1 and 2"."""

from __future__ import annotations

import errno
import os
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def writing(final: str | os.PathLike[str], *, like: str | os.PathLike[str] | None = None) -> Iterator[Path]:
    """Create an empty file next to `final` under a name no existing file has and yield its path for the caller to
    write. Leaving the block `replace`s it onto `final`; an exception, from the block or from `replace`, deletes it
    instead. A fixed name such as `final + ".tmp"` could be a user's file.

    The file is `0o600` while it is written, and gets its permission bits before the rename: those of `like`
    when given, else those of `final` when it exists, else the mode `open` gives under the umask. So its bytes are
    never readable by more users than the file they come from (DESIGN.md, "File modes").
    """
    tmp, default = _create(final)
    try:
        yield tmp
        source = Path(like if like is not None else final)
        set_bits(tmp, bits(source) if like is not None or source.exists() else default)
        replace(tmp, final)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


@contextmanager
def scratch(near: str | os.PathLike[str]) -> Iterator[Path]:
    """`writing` without the rename: an empty file next to `near`, under a name no existing file has, deleted when the
    block ends. For bytes that another file is made from."""
    tmp, _ = _create(near)
    try:
        yield tmp
    finally:
        tmp.unlink(missing_ok=True)


def _create(final: str | os.PathLike[str]) -> tuple[Path, int]:
    """An empty file of mode `0o600` next to `final`, and the bits that `open` gives a new file under the umask."""
    # A second empty file tells those bits: os.umask would change the umask for every thread while it reads it, and
    # creating the temporary file itself with them would let another user open it before a chmod.
    probe = _new(final, 0o666)
    try:
        default = bits(probe)
    finally:
        probe.unlink()
    return _new(final, 0o600), default


def _new(final: str | os.PathLike[str], mode: int) -> Path:
    while True:
        tmp = Path(f"{os.fspath(final)}.{secrets.token_hex(4)}.tmp")
        try:
            os.close(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode))
        except FileExistsError:
            continue
        return tmp


def bits(path: str | os.PathLike[str]) -> int:
    """The permission bits of `path`: its mode without the file type, setuid, setgid, and sticky."""
    return Path(path).stat().st_mode & 0o777


def set_bits(path: str | os.PathLike[str], mode: int) -> None:
    """Give `path` the permission bits `mode`, on POSIX. A file system that refuses with `EPERM` or `ENOTSUP` (FAT,
    SMB, some FUSE) shows every file with one mode, so there are no bits to keep, and it is not an error. On Windows a
    mode is only a read-only flag, which would stop a later delete, so nothing is done."""
    if os.name != "posix":
        return
    try:
        os.chmod(path, mode)  # noqa: PTH101 - tests make it fail as such a file system does
    except OSError as e:
        if e.errno not in {errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP}:
            raise


def replace(tmp: str | os.PathLike[str], final: str | os.PathLike[str]) -> None:
    """Rename the finished file `tmp` to `final` so that, once this returns, a crash or power loss leaves `final`
    complete: the file's data reaches stable storage before the rename, and the rename itself after it, where the
    platform can sync a directory (POSIX). Callers delete the source a file was made from right after this.
    On macOS, `fsync` reaches the drive but not past its write cache, which takes `F_FULLFSYNC`; that is not done.
    The sync also covers the file's permission bits, which callers give it before this.
    """
    # POSIX syncs through a read-only descriptor, which a file without the owner's write bit (0o400) still allows.
    # Windows flushes only a handle open for writing; it sets no bits (`set_bits`), so the file stays writable.
    with Path(tmp).open("rb" if os.name == "posix" else "r+b") as f:
        os.fsync(f.fileno())
    # Python 3.10's Path.replace calls the os.replace pathlib bound at import, which a patched os.replace never sees.
    os.replace(tmp, final)  # noqa: PTH105 - see above
    if os.name == "posix":
        fd = os.open(Path(os.path.abspath(final)).parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
