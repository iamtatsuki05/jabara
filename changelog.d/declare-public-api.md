### Changed

- Every module in the Python API reference declares `__all__`, and the reference documents only those names. These are no longer documented; they stay importable under the same names, with no promise of compatibility: `jabara.codecs.quant.to_float64`; `jabara.container.is_reference` and `seal_chunks`; `jabara.files.REMAINDER`, `check_source`, `is_linked`, `missing_base`, `open_bases` and `skip_links`; `jabara.formats.safetensors.write_safetensors`; `jabara.formats.splice.Source` and `tensor_meta`; `jabara.parts.PartsFile`, `continuation_paths`, `copy_joined`, `describe`, `is_split`, `part_path`, `plan_cuts` and `write_parts`; `jabara.types.as_memoryview`.
- The reference text of `jabara.bench.compare` and `BenchRow` says what a real save or load adds as the archive writer and reader do it: a delta tensor decodes, in each chunk's task, the base chunk it refers to, not the whole base tensor first.

### Removed

- `jabara.files.ParentScan`, `dependants` and `refuse_to_orphan`, internal names that the 0.2.1 reference documented. The rule they applied to find and protect base archives is now private (DESIGN.md, "Files").
- `jabara.container.encode_chunks` and `decode_chunks`. Nothing in Jabara called them; to encode or decode tensors, write an archive with `write_archive` and read it with `Archive.read` or `Archive.verify`, which chunk, check, and use the thread pool in the same way.
