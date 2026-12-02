### Changed

- `jabara bench` and `jabara.bench.compare` judge each candidate's output without joining the decoded chunks and without widening a bit-exact tensor to float64: the decoded bytes are compared as NumPy views, and `max_abs_err` is computed only for a tensor that did not decode exactly, over blocks of 256k items. The report is the same; a run takes less time and memory.
