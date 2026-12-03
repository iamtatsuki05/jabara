### Fixed

- `jabara split` and `jabara join` (`split_archive`, `join_archive`) no longer replace a linked archive with a new file: an archive that is a symbolic link or has more than one hard link, or for `join` one with any such part, is refused when named (`split and join leave such a file alone`) and left alone with a `left alone` line in a directory, as `compress` does.
- A later part of a split archive that cannot be opened for a reason other than its absence (such as `PermissionError`) is named in the error by the path as given, not by its absolute path.
