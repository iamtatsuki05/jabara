### Added

- `jabara.files.archive_differs(src, archive, base=..., threads=...)` tells whether an archive gives a file back: it restores the archive into a CRC-32 sink and compares the size and CRC-32 with the file, as `compress` does before it deletes an original. It returns None or a `Mismatch` that says whether the file, the archive, or its base is at fault.

### Fixed

- `jabara compress --keep`, with or without `--recursive`, can be run again after a stop: a checkpoint whose originals all sit beside archives that give them back prints `<dir>: skipped, already compressed` instead of refusing the whole run, and in a checkpoint where only some do, only the others are compressed. Any other file beside its archive is refused, and the message says which copy is good: a file that changed after it was compressed (the archive holds the earlier content), a base that is missing, or an archive that is damaged, a link, or stored lossy. To check, the rerun decodes every kept archive and reads every kept original.
