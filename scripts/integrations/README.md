# Integration scripts

English / [日本語](README_JA.md)

Each script in this directory is a framework's official example, copied unchanged, with the lines that Jabara needs added in fenced blocks. Read the blocks to see everything a training script has to change to compress its checkpoints with Jabara.

## Scripts

| Script | Upstream file | Framework adapter |
| --- | --- | --- |
| [`transformers/run_clm.py`](transformers/README.md) | `huggingface/transformers` `examples/pytorch/language-modeling/run_clm.py` at `v5.19.0` | `jabara.hf.attach` |
| [`pytorch_imagenet/main.py`](pytorch_imagenet/README.md) | `pytorch/examples` `imagenet/main.py` at commit `42068585f7da` | `jabara.torch.save_state`, `jabara.torch.load_state` |
| [`pytorch_lightning/imagenet.py`](pytorch_lightning/README.md) | `Lightning-AI/pytorch-lightning` `examples/pytorch/domain_templates/imagenet.py` at `2.6.6` | `jabara.lightning.JabaraCheckpointIO` |

[`upstream.json`](upstream.json) records, for each script, the upstream repository, path, release tag (`null` when the repository has no tags), commit SHA, and the SHA-256 of the upstream file. [`THIRD_PARTY.md`](THIRD_PARTY.md) lists the upstream licenses, and each script directory holds the full text of its upstream license.

## Jabara blocks

A block starts with a comment that says what it does and ends with a closing comment:

```python
# >>> jabara: <what this block does>
...
# <<< jabara
```

Every line outside a block is the upstream line, byte for byte, line ending included. When a block replaces an upstream line, the block keeps that line as a comment that starts with `# upstream: `, at the indentation of the line it replaces:

```python
    # >>> jabara: parse the Jabara options alongside the upstream ones
    # upstream: parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments, JabaraArguments))
    # <<< jabara
```

`ruff format` skips these scripts, and `pyproject.toml` names them to keep only ruff's pycodestyle (E) and Pyflakes (F) rules on them, so a rule the rest of the repository adopts never asks for an edit outside a block. mypy skips them too.

## Check a script against its upstream file

[`check_upstream.py`](check_upstream.py) removes every block, puts each `# upstream: ` line back, and compares the SHA-256 of the result with the one in `upstream.json`. It prints each block with its line number:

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
  line 57: import the checkpoint IO plugin that writes and reads Jabara archives
  line 183: define --jabara, put the Jabara checkpoint IO in the Trainer, and let ckpt_path name an archive
  line 203: run the CLI that understands --jabara
```

The check proves that no line outside the blocks changed. It does not judge what the blocks do, and it rejects a fence line inside a multi-line string literal, because such a string would turn upstream lines into text. The check runs offline, and `tests/integrations/test_check_upstream.py` runs it on every script in the manifest. With `--fetch`, the checker also downloads each upstream file at the recorded commit, confirms the recorded SHA-256 and, for an entry with a tag, that the tag points to the recorded commit, for an entry with a `null` tag, that the repository has no tags, and names the first line where a script differs from its upstream file. Offline, a mismatch reports only that the hashes differ. The exit status says what happened, and 3 and 4 both mean that the comparison was not made (table below). In CI the job passes its `GITHUB_TOKEN` as an environment variable, which the checker sends to `api.github.com` and `raw.githubusercontent.com` only; without it, as locally, the requests are anonymous and limited to 60 API requests an hour per IP address. A transient failure (a network failure, a connection that breaks mid-response, an HTTP 5xx) is retried twice; a rate limit and every other 4xx answer are not. A `GITHUB_TOKEN` that is not printable ASCII is refused without being printed.

| Exit status | Meaning |
|---|---|
| 0 | Every script matches its upstream file. |
| 1 | A script differs from its upstream file or from the manifest. Also an uncaught error, such as an invalid manifest. When one script differs, a later fetch failure does not change this. |
| 2 | Bad command line (argparse). |
| 3 | `--fetch` could not get an answer from the upstream, so the comparison was not made: a rate limit, a network failure or broken connection or an HTTP 5xx that persisted for 3 attempts, an API response that is not the JSON the checker expects, another 4xx answer (such as 401 or 403 without a rate limit), or an invalid `GITHUB_TOKEN`. Retrying later may help. |
| 4 | The pinned upstream no longer exists at that address: HTTP 404 or 410 for the file at the recorded commit, for the tag, or for the repository. Not retried, and not a mismatch. Check the repository, tag and path in `upstream.json` and update it. |

## Run the scripts

The scripts need the `integrations` dependency group on top of the default `dev` group:

```bash
uv sync --group integrations
```

Each script directory has a README with the commands to run the script with and without Jabara, and to resume. Start a script with `uv run python <script>`, not `uv run <script>`. A script keeps upstream's inline script metadata (PEP 723), so `uv run <script>` builds a separate environment from that metadata, without Jabara.
