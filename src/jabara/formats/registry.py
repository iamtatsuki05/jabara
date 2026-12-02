"""The format registry: it maps a file name or an archive's source kind to a checkpoint file format."""

from __future__ import annotations

__all__ = [
    "directory_patterns",
    "file_patterns",
    "format_in_directory",
    "format_of_file",
    "format_of_kind",
    "formats",
    "register_format",
]

from fnmatch import fnmatchcase
from pathlib import Path
from typing import TypeVar

from jabara.formats.base import HEAD, CheckpointFormat

F = TypeVar("F", bound=type[CheckpointFormat])

_FORMATS: dict[str, CheckpointFormat] = {}


def _asks(fmt: CheckpointFormat | type[CheckpointFormat]) -> bool:
    """Whether the format overrides `claims`, so that it shares names with others."""
    return (fmt if isinstance(fmt, type) else type(fmt)).claims is not CheckpointFormat.claims


def register_format(cls: F) -> F:
    """Class decorator that registers a format under its `kind`. Raises `ValueError` if the kind is already
    registered, or a file-name pattern is taken by a format registered earlier and neither of the two overrides
    `claims` to tell its files apart."""
    if cls.kind in _FORMATS:
        raise ValueError(f"format {cls.kind!r} is already registered")
    for other in _FORMATS.values():
        if (taken := set(cls.names) & set(other.names)) and not (_asks(cls) or _asks(other)):
            raise ValueError(f"format {cls.kind!r}: {', '.join(sorted(taken))} already belongs to {other.kind!r}")
    _FORMATS[cls.kind] = cls()
    return cls


def formats() -> list[CheckpointFormat]:
    """The registered formats, in the order they were registered."""
    return list(_FORMATS.values())


def _by_content(path: Path, taking: list[CheckpointFormat]) -> CheckpointFormat:
    """Of the formats that take the name of `path`: the first that overrides `claims` and claims the file's first
    bytes; when none does, the first that does not override it (it reports what is wrong with the file), else the
    first."""
    if len(taking) == 1:
        return taking[0]
    try:
        with path.open("rb") as f:
            head = f.read(HEAD)
    except OSError:  # no such file, or a directory: the format that takes it reports that as it did before
        head = b""
    asking = [fmt for fmt in taking if _asks(fmt)]
    rest = [fmt for fmt in taking if not _asks(fmt)] or taking
    return next((fmt for fmt in asking if fmt.claims(head)), rest[0])


def format_of_file(path: Path) -> CheckpointFormat:
    """The format that takes a file of this name on its own; when several do, the one that claims its first bytes
    (`CheckpointFormat.claims`). Raises `ValueError` naming the patterns otherwise."""
    taking = [fmt for fmt in _FORMATS.values() if any(fnmatchcase(path.name, p) for p in fmt.names)]
    if not taking:
        raise ValueError(f"{path}: not a checkpoint file Jabara recognizes ({', '.join(file_patterns())})")
    return _by_content(path, taking)


def format_in_directory(path: Path) -> CheckpointFormat | None:
    """The format that `compress_dir` takes a file of this name with, or None to leave the file alone."""
    taking = [fmt for fmt in _FORMATS.values() if any(fnmatchcase(path.name, p) for p in fmt.in_directory)]
    return _by_content(path, taking) if taking else None


def format_of_kind(kind: object) -> CheckpointFormat | None:
    """The format whose archives record this source kind, or None."""
    return _FORMATS.get(kind) if isinstance(kind, str) else None


def file_patterns() -> list[str]:
    """Every pattern a file named on its own may match, each once, for messages."""
    return list(dict.fromkeys(p for fmt in _FORMATS.values() for p in fmt.names))


def directory_patterns() -> list[str]:
    """Every pattern `compress_dir` takes, each once, for messages."""
    return list(dict.fromkeys(p for fmt in _FORMATS.values() for p in fmt.in_directory))
