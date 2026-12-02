### Added

- `jabara.files.archive_differs(src, archive)` tells whether an archive already holds a file bit for bit, from the file and the CRC-32 checksums of the archive's index, without decoding the archive.

### Fixed

- `jabara compress --keep`, with or without `--recursive`, can be run again after a stop: a checkpoint whose originals all sit beside archives that hold them prints `<dir>: skipped, already compressed` instead of refusing the whole run, and a file beside an archive that does not hold it is refused with what differs. To check, the rerun reads every kept original in full.
