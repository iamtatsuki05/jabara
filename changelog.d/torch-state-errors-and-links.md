### Fixed

- `jabara.torch.load_state` on the archive of a torch file names the archive, never a temporary `state.pt`, when the restored file does not fit its record (a missing tensor or changed bytes).
