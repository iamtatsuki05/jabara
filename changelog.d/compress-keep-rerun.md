### Added

- `jabara.files.archive_differs(src, archive, base=..., threads=...)` tells whether an archive gives a file back: it restores the archive into a CRC-32 sink and compares the size and CRC-32 with the file, as `compress` does before it deletes an original. `compress_dir` takes `leave`, files of the directory to leave as they are with their archives.

### Fixed

- `jabara compress --keep`, with or without `--recursive`, can be run again after a stop: a checkpoint whose originals all sit beside archives that give them back prints `<dir>: skipped, already compressed` instead of refusing the whole run, and in a checkpoint where only some do, only the others are compressed. A file beside an archive that is damaged, a link, stored lossy, without its base, or of another version of the file is refused with the reason. To check, the rerun decodes every kept archive and reads every kept original.
