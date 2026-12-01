### Fixed

- Reading or verifying a `zipnn/1` archive without the `zipnn` package raises `MissingDependencyError`, which names the extra to install, as `DESIGN.md` promised. Before, it raised `ChecksumError`, which says that the archive is damaged.
