### Fixed

- A split archive opened by a relative path reads all its parts after the process changes its current directory, and a write over one of its parts is still refused while a delta archive needs it; before, the read failed with `FileNotFoundError` and the write replaced the part.
