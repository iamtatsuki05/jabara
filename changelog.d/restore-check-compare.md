### Changed

- The restore check of `compress` compares the restored bytes with the file as it restores them, instead of checksumming the file before the archive is written and the restored bytes after: it no longer reads the file a second time for a CRC-32 nor checksums the restore. On a 1.61 GB Trainer checkpoint, `compress_dir` at 8 threads took 0.07 s less at the minimum and 0.15 s less at the median of 6 runs (2.72 s and 2.74 s instead of 2.78 s and 2.89 s; macOS, Apple M1 Max). The message of a refusal is unchanged.

### Fixed

- `compress` keeps a file that is changed or cut short while its restore is checked, and puts no archive in place. It deleted such a file when the archive gave back what the file held before it was written.
