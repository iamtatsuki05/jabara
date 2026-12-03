### Changed

- `CheckpointFormat.join` changed in two ways since 0.2.1, so a format registered outside Jabara changes its `join` once: it writes the file to an open binary file (`out: BinaryIO`) instead of a path, and its errors no longer name the file; and it receives each tensor as a `TensorBytes` (`len` is its size, and iterating it once gives its bytes in order as buffers) instead of `bytes`. A `join` that hands the tensors to `splice.join`, as the extend how-to shows, changes only its annotation; one that used a tensor as `bytes` now raises `TypeError` where it writes, joins or converts it, and calls `tensor.read()` there instead, or writes the buffers as they come (`out.writelines(tensor)`).

### Fixed

- `compress` no longer deletes a file that its archive cannot restore. Before the original is deleted, the file is restored from the new archive into a CRC-32 and compared with the original; this replaces the check that only decoded the chunks. A safetensors file whose `__metadata__` has a key named `data_offsets` now restores, and so do the archives of such files that 0.2.1 wrote.
