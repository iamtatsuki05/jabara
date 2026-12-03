### Fixed

- A file beside its own archive is no longer refused with `holds both X and X.jbr; remove one`, which did not say which one: the file may be a later save and the archive may be damaged. `compress`, `decompress`, `bench` and `jabara.files.load_records` now say `<dir>: holds both X and X.jbr, which may differ; nothing was changed; to see which to keep, run jabara compress --dry-run --keep <path>, with --base for a delta archive`.
