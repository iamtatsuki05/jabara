### Fixed

- `jabara decompress` without `--keep` no longer deletes a later part of a split archive that is a symbolic link or has another hard link, which left its target behind: such an archive is a linked archive, refused when named and left alone with one line naming the part in a directory or with `--recursive`. `compress_file` and `compress_dir` refuse to replace it before anything is written.
