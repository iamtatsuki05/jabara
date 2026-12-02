### Fixed

- A split archive opened by a relative path reads all its parts after the process changes its current directory, and a write over one of its parts is refused while a delta archive needs it, also after a directory on its path is renamed or a part is replaced under its name; before, the read failed with `FileNotFoundError` and the write replaced the part.
- A part of a split archive that is moved or deleted after the archive was opened is reported as an `ArchiveFormatError` naming the part as given, not a raw `FileNotFoundError`.
