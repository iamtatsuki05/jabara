### Changed

- Change of behaviour: on Linux and macOS an archive now takes the permission bits of the file it replaces (every part of a split archive), and `decompress` gives the restored file the bits of its archive, as `gzip` does; `split` and `join` keep the bits of the archive. Before, every file got the mode that the umask gives, so a checkpoint with mode 0600 became readable by others under umask 022. Temporary files are now readable only by their owner until they get their bits, and a file written over an existing one keeps that file's bits. A file system that refuses to change modes (EPERM or ENOTSUP) is not an error.
- Change of behaviour: `compress` and `decompress` leave a linked file alone, a symbolic link or a file with more than one hard link, and print one line for each, `jabara: <path>: is a symbolic link; left alone`, in a directory, with `--recursive`, and with `--dry-run`; the library warns with `LinkLeftAloneWarning`. A linked file named on its own is refused; `decompress --keep`, and `jabara.hf` on resume, still restore through a linked archive. A directory of links only says that links are the reason. `bench`, `ls`, `verify`, and `--base` still read through links.

### Fixed

- `compress` on a directory no longer replaces a symbolic link to a checkpoint file by an archive and removes the link, which grew disk use and broke a Hugging Face hub snapshot; `decompress` no longer replaces a linked archive by the restored file. A hard-linked file is no longer compressed, which removed one name and grew disk use.
