### Changed

- A file beside its own archive is refused with a new line: `compress`, `decompress` (on a directory, with `--recursive`, and now on an archive named on its own, which said only `<file>: already exists`), `bench` and `jabara.files.load_records` say `<dir>: holds both X and X.jbr, which may differ; nothing was changed; to see which to keep, run jabara compress --dry-run --keep <path>, with --base for a delta archive` instead of `<dir>: holds both X and X.jbr; remove one`, with `<path>` quoted for the shell when it needs it and, when `--base B` was given, `--keep --base B <path>`. `decompress_file` and `decompress_dir` still raise `FileExistsError`, now `<file>: already exists beside its archive, which may differ; nothing was changed; archive_differs tells which to keep`. A script that matches the old text must change.

### Fixed

- The refusal of a file beside its own archive no longer says `remove one` without saying which: the file may be a later save and the archive may be damaged, and removing the wrong one lost the only good copy.
