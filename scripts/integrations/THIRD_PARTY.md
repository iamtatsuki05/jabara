# Third-party code

Third-party files under Apache License 2.0: `transformers/run_clm.py` (the copied example, with Jabara's modifications fenced in blocks) and `transformers/LICENSE` (the upstream license text). Every other file in `scripts/integrations/` and its subdirectories, including `check_upstream.py`, `upstream.json`, the READMEs, and this file, is part of Jabara and under its MIT license ([`LICENSE`](../../LICENSE)).

## `transformers/run_clm.py`

- Source: [huggingface/transformers](https://github.com/huggingface/transformers), `examples/pytorch/language-modeling/run_clm.py`, tag `v5.19.0`, commit `c4c4605f961877852b89b97478536bb3a26b6fd1`
- Copyright 2020 The HuggingFace Inc. team. All rights reserved.
- License: Apache License, Version 2.0. Full text: [`transformers/LICENSE`](transformers/LICENSE), copied from the upstream repository's `LICENSE` at that commit.
- Licenses inside the file: the lines inside the Jabara blocks are under Jabara's MIT license. Every other line is under Apache License 2.0.
- Changes: the blocks between `# >>> jabara` and `# <<< jabara`, listed in [`transformers/README.md`](transformers/README.md). Run `uv run python scripts/integrations/check_upstream.py` to confirm that no line outside the blocks changed.
