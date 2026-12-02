"""Exceptions raised by Jabara."""

__all__ = [
    "ArchiveFormatError",
    "BaseMismatchError",
    "ChecksumError",
    "JabaraError",
    "LinkLeftAloneWarning",
    "LossyNotAllowedError",
    "MissingBaseError",
    "MissingDependencyError",
    "NonFiniteError",
    "RolesUnknownWarning",
    "UnknownCodecError",
    "UnsupportedDtypeError",
    "UnsupportedStateError",
]


class JabaraError(Exception):
    """Base class for every error Jabara raises."""


class ArchiveFormatError(JabaraError):
    """The file is not a Jabara archive this version can read."""


class ChecksumError(JabaraError):
    """A decoded chunk does not match its recorded checksum."""


class UnknownCodecError(JabaraError):
    """An archive or an assigner names a codec that is not registered."""


class UnsupportedStateError(JabaraError):
    """A nested state holds a value Jabara cannot store without pickle."""


class MissingBaseError(JabaraError):
    """A delta codec needs a base tensor, but no base was supplied or the base has no matching tensor."""


class BaseMismatchError(JabaraError):
    """The base archives given cannot be used for this archive. Either they are not the ones it was written against:
    the message names the base it was written against and its index CRC-32, a tensor that the base lacks, or a delta
    archive among the bases that was opened without its own base; another base can help. Or the chain of archives
    behind it is too long: longer than Jabara writes (`write_archive`: "would have N archives behind it in its chain
    of bases, more than the 100 Jabara writes"; the command: "is more than 100 archives down a chain of bases"), or
    longer than the Python stack lets it read (an older chain: "the chain of N archives behind it is too long to read
    at this depth of the Python stack"); another base does not help."""


class LossyNotAllowedError(JabaraError):
    """The assigner chose a lossy codec but the caller did not opt in with `allow_lossy`."""


class UnsupportedDtypeError(JabaraError):
    """A codec cannot handle the tensor's dtype."""


class MissingDependencyError(JabaraError):
    """A codec needs an optional package that is not installed."""


class NonFiniteError(JabaraError):
    """A lossy codec was given NaN or an infinity, or a range it cannot represent."""


class RolesUnknownWarning(UserWarning):
    """A checkpoint file was compressed without the names and roles of its tensors, which only loading it gives."""


class LinkLeftAloneWarning(UserWarning):
    """`compress_dir` or `decompress_dir` left a file alone because another name reaches its data: a symbolic link, or
    a file with more than one hard link. Replacing it would free nothing and could break that name."""
