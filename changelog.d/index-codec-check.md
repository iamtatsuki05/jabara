### Fixed

- `Archive.open` checks the codec fields of the index: `params` the codec refuses (a delta codec's `inner` included), or a `lossless` or `max_abs_err` that contradicts the codec, raise `ArchiveFormatError` naming the tensor. Before, bad params surfaced only when a tensor was read, as a pydantic `ValidationError` or a bare `ValueError` rather than a `JabaraError`, and `stats()` and an exact restore believed an index that called a lossy tensor lossless. A codec that is not registered still opens and raises `UnknownCodecError` on read.
