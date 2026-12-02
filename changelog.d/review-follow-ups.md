### Fixed

- `write_archive` refuses a `skeleton` or `source` it cannot store with `skeleton or source cannot be stored in an archive: <reason>`, which no longer claims that the archive would not read back: on Windows the limit of 97 levels is in the writer's own check, and Windows reads deeper archives written elsewhere.
