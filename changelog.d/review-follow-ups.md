### Changed

- `Mismatch.side` from `jabara.files.archive_differs` is `damaged-base` when a base archive is there but damaged, and `base` only when the bases are missing or not the ones the archive was written against.

### Fixed

- `jabara compress --keep` run again with a damaged `--base` says that the base is damaged and advises deleting nothing, instead of advising to pass `--base`, which the user already did.
- `write_archive` refuses a skeleton or source that is nested too deeply for the platform without claiming that it could not be read back: on Windows the limit is in the writer's own check, and Windows reads such an archive written elsewhere.
