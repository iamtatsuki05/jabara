### Added

- `jabara.errors.DamagedBaseWarning`: `jabara.hf` wrote a checkpoint in full because a chunk of the earlier checkpoint it would be a delta against does not decode.

### Fixed

- `jabara.hf` with `delta="first"` no longer stops training with `ChecksumError` when a chunk of the earlier checkpoint it writes against has rotted: it writes that checkpoint in full, warns once with `DamagedBaseWarning` naming the base, and writes later checkpoints against another base.
