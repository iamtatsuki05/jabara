# Third-party code

Third-party files under Apache License 2.0: `transformers/run_clm.py` (the copied example, with Jabara's modifications fenced in blocks) and `transformers/LICENSE` (the upstream license text), and `pytorch_lightning/imagenet.py` and `pytorch_lightning/LICENSE` (likewise). Third-party files under the BSD 3-Clause License: `pytorch_imagenet/main.py` (likewise) and `pytorch_imagenet/LICENSE`. Every other file in `scripts/integrations/` and its subdirectories, including `check_upstream.py`, `upstream.json`, the READMEs, and this file, is part of Jabara and under its MIT license ([`LICENSE`](../../LICENSE)).

## `transformers/run_clm.py`

- Source: [huggingface/transformers](https://github.com/huggingface/transformers), `examples/pytorch/language-modeling/run_clm.py`, tag `v5.19.0`, commit `c4c4605f961877852b89b97478536bb3a26b6fd1`
- Copyright 2020 The HuggingFace Inc. team. All rights reserved.
- License: Apache License, Version 2.0. Full text: [`transformers/LICENSE`](transformers/LICENSE), copied from the upstream repository's `LICENSE` at that commit.
- Licenses inside the file: the lines inside the Jabara blocks are under Jabara's MIT license. Every other line is under Apache License 2.0.
- Changes: the blocks between `# >>> jabara` and `# <<< jabara`, listed in [`transformers/README.md`](transformers/README.md). Run `uv run python scripts/integrations/check_upstream.py` to confirm that no line outside the blocks changed.

## `pytorch_imagenet/main.py`

- Source: [pytorch/examples](https://github.com/pytorch/examples), `imagenet/main.py`, commit `42068585f7da9a2f8656f793d21c30ee6806c6b9` (the repository has no release tags)
- Copyright (c) 2017, Pytorch contributors. All rights reserved.
- License: BSD 3-Clause License. Full text: [`pytorch_imagenet/LICENSE`](pytorch_imagenet/LICENSE), copied from the upstream repository's `LICENSE` at that commit. The upstream file has no license header, so its first Jabara block states the copyright and the license.
- Licenses inside the file: the lines inside the Jabara blocks are under Jabara's MIT license. Every other line is under the BSD 3-Clause License.
- Changes: the blocks between `# >>> jabara` and `# <<< jabara`, listed in [`pytorch_imagenet/README.md`](pytorch_imagenet/README.md). Run `uv run python scripts/integrations/check_upstream.py` to confirm that no line outside the blocks changed.

## `pytorch_lightning/imagenet.py`

- Source: [Lightning-AI/pytorch-lightning](https://github.com/Lightning-AI/pytorch-lightning), `examples/pytorch/domain_templates/imagenet.py`, tag `2.6.6`, commit `771017e4f39b314b49abd4a1d65905c74268d248`
- Copyright The Lightning AI team (the upstream file's header). The upstream `LICENSE` also names Copyright 2018-2021 William Falcon.
- License: Apache License, Version 2.0. Full text: [`pytorch_lightning/LICENSE`](pytorch_lightning/LICENSE), copied from the upstream repository's `LICENSE` at that commit. The repository has no `NOTICE` file at that commit, so there is none to carry over.
- Licenses inside the file: the lines inside the Jabara blocks are under Jabara's MIT license. Every other line is under Apache License 2.0.
- Changes: the blocks between `# >>> jabara` and `# <<< jabara`, listed in [`pytorch_lightning/README.md`](pytorch_lightning/README.md). Run `uv run python scripts/integrations/check_upstream.py` to confirm that no line outside the blocks changed.
