### Fixed

- Opening an archive whose index has a `format` above 2 says that the format is newer than this version of Jabara reads and that a newer Jabara may have written it; before, `Archive.open` and every command called it a malformed index.
- `write_archive`, `save_state`, `compress_file` and `compress_dir` refuse to write over the file now at an open base archive's path when it is not the file that was opened, as they already did for the later parts of a split base: a base restored from a copy under its name, or joined and split again while open, was replaced by the new archive and its delta archives lost their base.
