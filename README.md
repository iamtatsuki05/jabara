<p align="center">
  <img alt="" src="web/public/icon-192.png" width="96" height="96">
</p>

<h1 align="center">Jabara</h1>

<p align="center">
  <a href="https://pypi.org/project/jabara/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/jabara"></a>
  <a href="https://pypi.org/project/jabara/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/jabara"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/github/license/iamtatsuki05/jabara"></a>
</p>

<p align="center">
  <a href="https://jabara.iamtatsuki05.com/demo/"><img alt="Live demo, runs in your browser" src="https://img.shields.io/badge/live%20demo-runs%20in%20your%20browser-cb3000"></a>
  <a href="https://www.youtube.com/watch?v=McntTeEFmKM"><img alt="Demo video on YouTube" src="https://img.shields.io/badge/demo%20video-YouTube-cb3000"></a>
  <a href="https://jabara.iamtatsuki05.com/docs/"><img alt="Documentation in English" src="https://img.shields.io/badge/docs-English-cb3000"></a>
  <a href="https://jabara.iamtatsuki05.com/docs/ja/"><img alt="Documentation in Japanese" src="https://img.shields.io/badge/docs-%E6%97%A5%E6%9C%AC%E8%AA%9E-cb3000"></a>
  <a href="https://jabara.iamtatsuki05.com/results/"><img alt="Results viewer" src="https://img.shields.io/badge/results-viewer-cb3000"></a>
  <a href="https://jabara.iamtatsuki05.com/"><img alt="Project page" src="https://img.shields.io/badge/project-page-cb3000"></a>
</p>

<h4 align="center">
  <p><b>English</b> | <a href="README_JA.md">日本語</a></p>
</h4>

Jabara compresses model weights and optimizer state so you can keep checkpoints for later analysis or resume training. By default, Jabara restores files byte for byte and checks each chunk's CRC-32 checksum on read.

[Try it in your browser](https://jabara.iamtatsuki05.com/demo/) without uploading files, or [watch the two-minute demo](https://www.youtube.com/watch?v=McntTeEFmKM).

## Install

Use Python 3.10 or later. For PyTorch checkpoints, run these commands on Linux or macOS.

```console
$ python -m venv .venv
$ source .venv/bin/activate
$ pip install "jabara[torch]"
```

In a uv project, run `uv add "jabara[torch]"`. See [installation instructions](https://jabara.iamtatsuki05.com/docs/getting-started/installation.html) for other frameworks and optional dependencies. The test suite runs on Linux, macOS, and Windows.

## Quickstart

### Compress and restore a directory

Use a copy of a checkpoint directory named `checkpoint-1000`. If you need a sample, [create one in the tutorial](https://jabara.iamtatsuki05.com/docs/getting-started/tutorial.html).

Check the target files first with `jabara compress --dry-run checkpoint-1000`. It changes nothing.

**By default, `compress` and `decompress` replace their input files.**

In this sample, `compress` replaces `model.safetensors` and `optimizer.pt` with verified `.jbr` archives. `trainer_state.json` stays untouched. Next, confirm that `verify` prints `ok` for both. Finally, run `decompress` to restore the original files. The archives are deleted after restoration.

```console
$ jabara compress checkpoint-1000
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
checkpoint-1000/optimizer.pt.jbr: ... -> ... bytes (...% of original)
$ jabara verify checkpoint-1000
ok checkpoint-1000/model.safetensors.jbr
ok checkpoint-1000/optimizer.pt.jbr
$ jabara decompress checkpoint-1000
checkpoint-1000/model.safetensors
checkpoint-1000/optimizer.pt
```

### Keep the originals

`decompress` refuses to overwrite existing files and has no output-path option. While the originals remain, restore the files in a separate directory.

1. Run `jabara compress --keep checkpoint-1000` instead of the compression step above.
2. Copy the two `.jbr` files into a new empty directory `restored`.
3. Run `jabara decompress --keep restored` to restore the files. The copied archives also remain.

### Save and load optimizer state in Python

This example trains a linear layer for one step, saves the AdamW state, and loads it back into the optimizer.

```python
import torch
from jabara.torch import load_state, save_state

model = torch.nn.Linear(16, 16)
optimizer = torch.optim.AdamW(model.parameters())
model(torch.randn(4, 16)).sum().backward()
optimizer.step()

save_state(optimizer.state_dict(), "optimizer.jbr")
optimizer.load_state_dict(load_state("optimizer.jbr"))
```

For automatic saves during training, see [Hugging Face Trainer](https://jabara.iamtatsuki05.com/docs/how-to/hugging-face-trainer.html) or [PyTorch Lightning](https://jabara.iamtatsuki05.com/docs/how-to/pytorch-lightning.html).

## When to use Jabara

Jabara saves disk space when you keep checkpoints across many runs. Saving and loading take longer, and frameworks cannot memory-map `.jbr` archives for model serving. See [measured costs](https://jabara.iamtatsuki05.com/docs/explanation/use-cases.html) and [comparisons with general-purpose archivers](https://jabara.iamtatsuki05.com/docs/explanation/archivers.html).

| Task | Guide |
| --- | --- |
| See which files `compress` takes in a directory | [Compress a directory](https://jabara.iamtatsuki05.com/docs/reference/cli.html#directory-patterns) |
| Compress all checkpoints in a run | [Preview and run a batch](https://jabara.iamtatsuki05.com/docs/how-to/compress-many-runs.html) |
| Store changes since an earlier checkpoint | [Keep and restore the base archive](https://jabara.iamtatsuki05.com/docs/how-to/delta-checkpoints.html) |
| Fit an archive into smaller files | [Split and join archives](https://jabara.iamtatsuki05.com/docs/how-to/split-archives.html) |
| Reuse options across commands | [JSON, YAML, and TOML settings](https://jabara.iamtatsuki05.com/docs/how-to/run-from-a-config-file.html) |

## Codecs

[Compare codecs on your checkpoints](https://jabara.iamtatsuki05.com/docs/how-to/compare-codecs.html) or [browse benchmark results](https://jabara.iamtatsuki05.com/results/). The [live demo](https://jabara.iamtatsuki05.com/demo/) shows how much space each codec uses for weights and optimizer state.

<p align="center">
  <img alt="The result of the live demo: for a small checkpoint, the stored size of each codec as a bar split into weights, first moment, and second moment, with five lossless codecs marked bit-exact and two lossy codecs marked with their largest error." src="docs/assets/readme-demo.png" width="840">
</p>

Delta codecs need the earlier archive to restore a checkpoint. Keep that base archive. Lossy codecs require `allow_lossy=True` in Python. See the [codec reference](https://jabara.iamtatsuki05.com/docs/reference/codecs.html) for supported data types and error bounds.

| Codec | Type | Needs a base |
| --- | --- | --- |
| `bytegroup-zstd/1` | lossless | no |
| `quant8-linear/1` | lossy | no |
| `quant8-log/1` | lossy | no |
| `raw/1` | lossless | no |
| `sub-delta/1` | lossless | yes |
| `xor-delta/1` | lossless | yes |
| `zipnn/1` | lossless | no |
| `zstd/1` | lossless | no |

## Extend Jabara

Each example implements one part of the compression process.

- `Codec` encodes and decodes a tensor chunk. Try a [basic codec](examples/extend/custom_codec.py) or [one with a parameter](examples/extend/codec_with_params.py).
- `Assigner` [selects a codec for each tensor](examples/extend/custom_assigner.py).
- `StateSchema` [identifies each tensor's role](examples/extend/custom_schema.py) from its path in the state.

To [add a file format](https://jabara.iamtatsuki05.com/docs/how-to/extend.html), subclass `CheckpointFormat` and locate the tensor bytes in the file. For comparison, each built-in format module is 97 to 340 lines.

## Documentation

[All guides](https://jabara.iamtatsuki05.com/docs/) · [Command line](https://jabara.iamtatsuki05.com/docs/reference/cli.html) · [Python API](https://jabara.iamtatsuki05.com/docs/reference/api.html) · [Archive format](https://jabara.iamtatsuki05.com/docs/reference/archive-format.html) · [JSON schemas](https://jabara.iamtatsuki05.com/docs/reference/schemas.html)

For an AI agent, follow the [setup guide](https://jabara.iamtatsuki05.com/docs/how-to/use-from-an-agent.html) and use the [Jabara skill](skills/jabara/SKILL.md).

For development, run `uv sync` and then `uv run tox` in the repository root. [DESIGN.md](DESIGN.md) defines the data structures and module boundaries. [docs/README.md](docs/README.md) explains how to build and test the documentation.

To preview the English site, run `uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html` and open `docs/_build/html/index.html`.

## License

[MIT](LICENSE)
