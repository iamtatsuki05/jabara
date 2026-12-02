### Fixed

- `jabara bench` and `jabara.bench.compare` no longer fail when a loaded `zipnn` or `torch` module has no package metadata: `BenchEnvironment.optional_packages` leaves such a module out, and `numpy` and `zstandard` are read from the loaded modules' `__version__`.
