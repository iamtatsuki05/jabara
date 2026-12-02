### Fixed

- A `torch.save` file from a big-endian host (its `byteorder` record says `big`) keeps every storage as `uint8` bytes with the role `other`; a lossy codec used to quantize its storages as if little-endian, and record a `max_abs_err` computed on the swapped values. A `byteorder` record that is neither `little` nor `big` is refused, as `torch.load` refuses it.
- `write_archive` and `jabara.bench` raise `ValueError` for an ndarray or a memoryview that is not little-endian (such as dtype `>f4`), which they used to store as it was and read back as other numbers.
- A big-endian ndarray now raises `ValueError` even where its bytes used to come back as they were: a zero-size `>f4` array, and a big-endian structured array declared as `uint8` bytes. Pass its bytes (`arr.tobytes()`) or a little-endian copy instead.
