### Changed

- Internal: `DESIGN.md` and the docstring of `jabara.bench.compare` describe the chunk tasks that `write_archive`, `Archive.read`, `verify`, and `compare` run, in place of `encode_chunks` and `decode_chunks`, which none of them calls, and `compare` takes its thread count from its own thread budget instead of a private attribute of the thread pool. Behaviour and archive bytes are unchanged.
