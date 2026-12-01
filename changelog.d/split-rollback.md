### Fixed

- `jabara split`, and `compress` with parts, no longer lose the archive when the directory sync after the first part's rename fails or Ctrl-C arrives there: they used to delete the new parts after the first, which left an archive with missing parts, the only copy after a split in place. A failure or Ctrl-C at any step now leaves the old archive as it was or the new one complete, with no stray part that stops the next `split`, unless a second failure or Ctrl-C arrives during that cleanup, which leaves what a kill leaves (see "Split an archive into parts and join it back").
