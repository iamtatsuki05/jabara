### Fixed

- The library enforces the limit on chains of delta archives (`jabara.container.MAX_CHAIN`, 100 archives behind one) that the command already had: `write_archive` raises `BaseMismatchError` before it writes an archive with more behind it, and `Archive.open` raises it for such an archive. Before, `write_archive` wrote longer chains, and reading one failed near 250 archives with `RecursionError`, or with a `ChecksumError` that called the archive damaged.

### Changed

- `MAX_CHAIN` is documented in `jabara.container`, where the reader enforces it, instead of `jabara.files`.
