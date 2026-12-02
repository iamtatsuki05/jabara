### Fixed

- `jabara bench` and `jabara.bench.compare` no longer fail as a whole when a candidate's codec does not take the dtype of a tensor, such as the default candidate `zipnn/1` on a float64 tensor: that candidate has no row for the tensor's role, a `UserWarning` names the candidate, the role, and the tensor, and the other rows are reported. A candidate that takes none of the tensors still fails with `UnsupportedDtypeError`.
