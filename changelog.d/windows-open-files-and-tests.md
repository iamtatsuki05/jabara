### Changed

- Every command that finds standard output closed before it is done, as when it is piped into `head`, stops and exits with status 141 and no message, on every platform. Before, `jabara --help` exited 0, the other commands exited 120 with a traceback line, and on Windows `--help` did too.

### Fixed

- `jabara split` and `split_archive` work on Windows: the archive is no longer open for reading when its first part replaces it (`PermissionError: [WinError 5]`).
