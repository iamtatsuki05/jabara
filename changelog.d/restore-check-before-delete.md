### Changed

- `CheckpointFormat.join` writes the file to an open binary file (`out: BinaryIO`) instead of a path, and its errors no longer name the file. A format registered outside Jabara has to change its `join`.

### Fixed

- `compress` no longer deletes a file that its archive cannot restore. Before the original is deleted, the file is restored from the new archive into a CRC-32 and compared with the original; this replaces the check that only decoded the chunks. A safetensors file whose `__metadata__` has a key named `data_offsets` now restores, and so do the archives of such files that 0.2.1 wrote.
