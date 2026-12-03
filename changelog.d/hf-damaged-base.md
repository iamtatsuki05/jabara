### Added

- `jabara.errors.DamagedBaseWarning`: `jabara.hf` wrote a checkpoint in full because a chunk of the earlier checkpoint it would be a delta against does not decode.

### Fixed

- `jabara.hf` with `delta="first"` no longer stops training with `ChecksumError` when a chunk of the earlier checkpoint it writes against has rotted: it writes that checkpoint in full, warns with `DamagedBaseWarning` naming the base, and writes later checkpoints against another base. The warning comes once per training process: a resumed run tries that base once more at its first save, writes that checkpoint in full too, and warns again.
