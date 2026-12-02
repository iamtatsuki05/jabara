### Fixed

- `write_archive` and `save_state` refuse with `BaseMismatchError`, before writing anything, a base chain that would put more than 100 archives behind the new archive (`jabara.container.MAX_CHAIN`, the limit the command already had). Longer chains that earlier versions wrote still open and read through the library while the Python stack allows; beyond that, `read` and `verify` raise `BaseMismatchError` naming the chain instead of `RecursionError` or a `ChecksumError` that called a sound archive damaged, and no decode reports running out of stack as damage.

### Changed

- `BaseMismatchError` is documented for what it covers: bases that are not the ones an archive was written against, and a chain of bases longer than Jabara writes or can read.
