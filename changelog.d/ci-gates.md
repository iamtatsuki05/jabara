### Changed

- The package metadata names Python 3.14, and Linux and macOS in place of `OS Independent`: the tests must pass on Linux with Python 3.10 to 3.14 and on macOS with Python 3.13. The installation pages list the platforms the tests run on, what fails on Windows (`jabara compress` without `--keep`, `jabara split`, and `--part-size` or `--parts` exit with status 1), and that the `zipnn` extra does not install there.
