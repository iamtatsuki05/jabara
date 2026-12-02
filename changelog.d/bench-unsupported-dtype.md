### Fixed

- `jabara bench` and `jabara.bench.compare` no longer fail as a whole when a candidate's codec does not take the dtype of a tensor, such as the default candidate `zipnn/1` on a safetensors file that holds a float64 tensor: that candidate has no row for the tensor's role, and the other rows are reported. Only a comparison in which no candidate takes any tensor fails, with `UnsupportedDtypeError`.

### Changed

- `jabara bench` names every left-out candidate in one line on stderr, whatever Python's warning filters are: `jabara: skipped <candidate> on role <role>: <reason>` for a candidate left out of a role, and `jabara: skipped <id>: <reason>` as before for a default codec whose package is missing. The library emits both as the new `jabara.bench.CandidateSkippedWarning`, a `UserWarning`; the message of a missing package no longer starts with `candidates_for `.
