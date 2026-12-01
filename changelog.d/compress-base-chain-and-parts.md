### Fixed

- `compress_file` and `compress_dir` refuse to write over an archive behind the base (the base of a base, and so on), as `write_archive` does; before, `compress_file(run/model.safetensors, base=run/sub)` replaced `run/model.safetensors.jbr` when `run/sub` held a delta of it, and both archives became unreadable.
- `write_archive`, `save_state`, `compress_file` and `compress_dir` refuse to write over any part of a split base archive, not only its first part.
- `compress_file` and `compress_dir` without `part_size` or `parts`, when they replace a split archive, leave the old archive or the new one complete when it fails or is interrupted; before, a failed directory sync after the rename left the old `.002`, `.003` parts beside the new archive, and the next `split` stopped at them. The `jabara compress` command never replaces an archive, so it was not affected.
