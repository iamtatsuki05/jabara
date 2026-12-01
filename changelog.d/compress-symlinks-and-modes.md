### Changed

- Change of behaviour: on Linux and macOS an archive now takes the permission bits of the file it replaces (every part of a split archive), and `decompress` gives the restored file the bits of its archive, as `gzip` does; `split` and `join` keep the bits of the archive. Before, every file got the mode that the umask gives, so a checkpoint with mode 0600 became readable by others under umask 022.

### Fixed

- `compress` on a directory leaves a symbolic link to a checkpoint file and its target as they are; before, it wrote an archive in place of the link and removed the link, so disk use grew and a Hugging Face hub snapshot broke. `compress` on a link named on its own is refused. `bench` still reads through links.
