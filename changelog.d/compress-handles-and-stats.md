### Fixed

- `compress` without `--keep` no longer deletes the original while it still maps the file, which Windows refuses (`PermissionError: [WinError 32]`, exit status 1 after the archive was written).
- `compress` and `decompress` read from the archive index whether every tensor is lossless, instead of building the statistics of every tensor: about 0.8 s less per archive of 100,000 tensors.
