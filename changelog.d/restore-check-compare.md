### Changed

- The restore check of `compress` compares the restored bytes of a lossless archive with the file as it restores them, instead of checksumming the file before the archive is written and the restored bytes after: it no longer reads the file a second time for a CRC-32 nor checksums the restore. On a 1.61 GB Trainer checkpoint, `compress_dir` at 8 threads took 0.07 s less at the minimum and 0.15 s less at the median of 6 runs (2.72 s and 2.74 s instead of 2.78 s and 2.89 s; macOS, Apple M1 Max). The check of a lossy archive is as in 0.3.0. The message of a refusal is unchanged.

### Fixed

- `compress` of a lossless archive keeps a file, and puts no archive in place, when the file is changed or cut short in a part its restore check has not compared yet, grows during the check, or is replaced after the archive is written. A change to a part already compared, or a replacement by rename during the check, is not noticed, as in 0.3.0.
