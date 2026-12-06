# Integration scripts

English / [日本語](README_JA.md)

Each script in this directory is an unmodified copy of a framework's official example with Jabara lines added inside fenced blocks. Those blocks contain every change a training script needs to compress checkpoints. Each script adds a `--jabara` flag; without it, the script trains and saves checkpoints the same way upstream does. Each script's README documents any remaining differences.

## Scripts

| Script | Upstream file | Framework adapter |
| --- | --- | --- |
| [`transformers/run_clm.py`](transformers/README.md) | `huggingface/transformers` `examples/pytorch/language-modeling/run_clm.py` at `v5.19.0` | `jabara.hf.attach` |
| [`pytorch_imagenet/main.py`](pytorch_imagenet/README.md) | `pytorch/examples` `imagenet/main.py` at commit `42068585f7da` | `jabara.torch.save_state`, `jabara.torch.load_state` |
| [`pytorch_lightning/imagenet.py`](pytorch_lightning/README.md) | `Lightning-AI/pytorch-lightning` `examples/pytorch/domain_templates/imagenet.py` at `2.6.6` | `jabara.lightning.JabaraCheckpointIO` |

[`upstream.json`](upstream.json) records each script's upstream repository, path, release tag (`null` when the repository has no tags), commit SHA, and upstream file SHA-256. [`THIRD_PARTY.md`](THIRD_PARTY.md) summarizes the upstream licenses, and each script directory includes the full license text.

## Jabara blocks

Each block opens with a comment describing its purpose and closes with an end marker:

```python
# >>> jabara: <what this block does>
...
# <<< jabara
```

Every line outside a block matches the upstream file byte for byte, including line endings. When a block replaces an upstream line, it preserves the original line as a `# upstream: ` comment at the same indentation:

```python
    # >>> jabara: parse the Jabara options alongside the upstream ones
    # upstream: parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments, JabaraArguments))
    # <<< jabara
```

`ruff format` and mypy skip these scripts. `pyproject.toml` enables only ruff's pycodestyle (E) and Pyflakes (F) rules for them so repository lint rules never require edits outside a block.

## Check a script against its upstream file

[`check_upstream.py`](check_upstream.py) strips every block, restores each `# upstream: ` line, and compares the resulting SHA-256 against `upstream.json`. It prints each block with its line number:

```bash
uv run python scripts/integrations/check_upstream.py
```

```text
ok transformers/run_clm.py: huggingface/transformers@v5.19.0:examples/pytorch/language-modeling/run_clm.py plus 8 jabara blocks
  line 15: state that this copy is modified, as Apache License 2.0 section 4(b) requires
  line 70: import the Hugging Face Trainer adapter
  line 247: define the --jabara and --jabara_threads options
  line 307: parse the Jabara options alongside the upstream ones
  line 314: receive the Jabara options from a JSON file
  line 319: receive the Jabara options from the command line
  line 323: refuse unsupported options before the Trainer creates a Hub repository
  line 680: compress the checkpoints this Trainer saves, and restore them on resume
ok pytorch_imagenet/main.py: pytorch/examples@42068585f7da:imagenet/main.py plus 6 jabara blocks
  line 1: keep the upstream copyright notice, which BSD-3-Clause requires of a source redistribution
  line 27: import Jabara's torch layer, and give the model weights of a checkpoint the role "weight"
  line 95: define the --jabara option, which save_checkpoint reads through use_jabara
  line 126: refuse distributed training before anything is trained, and tell save_checkpoint that --jabara is on
  line 238: read a Jabara archive with load_state, mapped to the device torch.load maps to below
  line 461: write the checkpoint with save_state in place of torch.save, and copy that archive as the best model
ok pytorch_lightning/imagenet.py: Lightning-AI/pytorch-lightning@2.6.6:examples/pytorch/domain_templates/imagenet.py plus 4 jabara blocks
  line 14: state that this copy is modified, as Apache License 2.0 section 4(b) requires
  line 57: import the checkpoint IO plugin that writes and reads Jabara archives, and the reader of one, and the base class of checkpoint IO plugins
  line 186: define --jabara, put the Jabara checkpoint IO in the Trainer, and let ckpt_path name an archive
  line 235: run the CLI that understands --jabara
```

This check proves that no line outside the blocks changed. It does not verify the behavior inside the blocks. The checker rejects any fence line inside a multi-line string literal because such a string would turn upstream code into text. It runs offline, and `tests/integrations/test_check_upstream.py` runs it against every script in the manifest.

With `--fetch`, the checker downloads each upstream file at the recorded commit and verifies its SHA-256. It also verifies that a recorded tag points to that commit, or that the repository has no tags when the tag is `null`. On a mismatch, `--fetch` reports the first differing line; offline mode reports only the hash mismatch.

In CI, the job passes `GITHUB_TOKEN` as an environment variable, and the checker sends it only to `api.github.com` and `raw.githubusercontent.com`. Without a token, such as during a local run, requests are anonymous and limited to 60 API requests per hour per IP address. The checker rejects any `GITHUB_TOKEN` containing non-printable or non-ASCII characters without printing its value. It retries transient failures (network errors, broken connections mid-response, and HTTP 5xx responses) twice, and never retries rate limits or other 4xx responses.

Exit statuses 3 and 4 mean the comparison did not complete.

| Exit status | Meaning |
|---|---|
| 0 | Every script matches its upstream file. |
| 1 | A script differs from its upstream file or manifest, or an uncaught error occurred (such as an invalid manifest). A fetch failure after a mismatch still exits with 1. |
| 2 | Invalid command-line arguments (`argparse`). |
| 3 | `--fetch` could not get a valid response from upstream: a rate limit, a network error, broken connection, or HTTP 5xx that persisted across 3 attempts, unexpected API JSON, another 4xx response (such as 401 or 403 without a rate limit), or an invalid `GITHUB_TOKEN`. Retrying later may succeed. |
| 4 | The pinned upstream no longer exists at that address (HTTP 404 or 410 for the file at the recorded commit, the tag, or the repository). Not retried and not treated as a mismatch. Update the repository, tag, and path in `upstream.json`. |

## Run the scripts

Install the `integrations` dependency group on top of the default `dev` group:

```bash
uv sync --group integrations
```

Each script directory's README lists the commands to train with and without Jabara and to resume from a checkpoint. Always launch a script with `uv run python <script>`. Running `uv run <script>` directly reads the upstream inline script metadata (PEP 723) and creates a separate environment without Jabara.
