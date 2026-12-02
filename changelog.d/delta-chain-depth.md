### Fixed

- `write_archive` and `save_state` refuse with `BaseMismatchError`, before writing anything, a base chain that would put more than 100 archives behind the new archive (`jabara.container.MAX_CHAIN`, the limit the command already had). Longer chains that earlier versions wrote still open and read while the Python stack allows; beyond that, `read`, `verify` and writing against one raise `BaseMismatchError` naming the chain instead of `RecursionError` or a `ChecksumError` that called a sound archive damaged.
