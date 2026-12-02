### Fixed

- The reference, the how-to guides, `jabara compress --help`, and the manual page now say what `compress --dry-run` checks: names, links, a file beside its archive, and the `--base` archives, not the contents of a file. A file that the real run cannot read, such as an `np.savez_compressed` file or a legacy `torch.save` file, is still listed as `would compress`; the output is unchanged.
