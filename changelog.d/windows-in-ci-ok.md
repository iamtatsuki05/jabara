### Added

- Windows is a supported platform: its tests gate every change as those of Linux and macOS do, and the package names `Operating System :: Microsoft :: Windows`. The installation page lists what differs there.

### Fixed

- On Windows, an error with the system's "invalid argument" (EINVAL) that does not come from writing standard output, such as a bad file name, exits with status 1 and its message instead of being taken for a closed pipe (status 141, no message).
