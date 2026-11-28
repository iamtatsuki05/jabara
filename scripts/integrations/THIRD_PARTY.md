# Third-party code

The scripts below are copied from other projects and keep their original license. Jabara's own MIT license ([`LICENSE`](../../LICENSE)) covers the fenced Jabara blocks only.

## `transformers/run_clm.py`

- Source: [huggingface/transformers](https://github.com/huggingface/transformers), `examples/pytorch/language-modeling/run_clm.py`, tag `v5.19.0`, commit `c4c4605f961877852b89b97478536bb3a26b6fd1`
- Copyright 2020 The HuggingFace Inc. team. All rights reserved.
- License: Apache License, Version 2.0. Full text: <http://www.apache.org/licenses/LICENSE-2.0>, and [`LICENSE`](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/LICENSE) in the upstream repository at that commit.
- Changes: the blocks between `# >>> jabara` and `# <<< jabara`, listed in [`transformers/README.md`](transformers/README.md). Run `uv run python scripts/integrations/check_upstream.py` to confirm that nothing else changed.
