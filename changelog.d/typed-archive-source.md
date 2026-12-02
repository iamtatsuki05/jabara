### Changed

- `decompress`, `load_state` and `archive_differs` refuse an archive of a format with a remainder (every built-in format but `safetensors`) whose `source` holds a key the format does not know, with `ArchiveFormatError`, instead of ignoring the key. No release of Jabara writes such a key, so every archive it wrote reads as before.
