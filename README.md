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

<h3 align="center">
  <p>Compress LLM training checkpoints: weights and optimizer state</p>
</h3>

<p align="center">
  <img alt="The result of the live demo: for a small checkpoint, the stored size of each codec as a bar split into weights, first moment, and second moment, with five lossless codecs marked bit-exact and two lossy codecs marked with their largest error." src="docs/assets/readme-demo.png" width="840">
</p>

Jabara compresses model weights and optimizer state from training checkpoints. Lossless compression, delta encoding against an earlier checkpoint, and quantization all implement one codec interface. By default, Jabara restores every tensor bit for bit and verifies a CRC-32 checksum on every read. It writes a lossy codec only when you opt in.

The [live demo](https://jabara.iamtatsuki05.com/demo/) runs in your browser without uploading files. The [results viewer](https://jabara.iamtatsuki05.com/results/) shows benchmark measurements. The documentation is available in [English](https://jabara.iamtatsuki05.com/docs/) and [日本語](https://jabara.iamtatsuki05.com/docs/ja/). A two-minute [demo video](https://www.youtube.com/watch?v=McntTeEFmKM) covers the live demo, running the `jabara` command on a checkpoint directory, and the benchmark results.

## Who it is for

Jabara is designed for checkpoints you store and load later. Common cases include seed and hyperparameter sweeps, intermediate checkpoints saved for analysis, and training runs resumed after an interruption or shared with another engineer. Saving and loading take longer than with uncompressed files, and frameworks cannot memory-map a `.jbr` archive. Because of those trade-offs, Jabara is not suited for model serving. [Who Jabara is for](https://jabara.iamtatsuki05.com/docs/explanation/use-cases.html) reports measured sizes and time overhead. [Compress the checkpoints of many runs](https://jabara.iamtatsuki05.com/docs/how-to/compress-many-runs.html) shows commands for a finished sweep, and [Jabara and general-purpose archivers](https://jabara.iamtatsuki05.com/docs/explanation/archivers.html) compares Jabara with `tar`, `zip`, `gzip`, and `zstd`.

## What you can do

- **Compress many file formats through one registry.** `jabara compress` reads safetensors, `torch.save` files, NumPy, GGUF, Keras and HDF5, ONNX, TensorFlow and MindSpore checkpoints, Core ML weight files, and Flax msgpack files. For `torch.save` files, Jabara parses pickle opcodes without executing the pickle and reads tensor names through PyTorch's restricted unpickler. A lossless archive restores every supported file byte for byte. Adding a format takes one `CheckpointFormat` subclass plus code that locates tensor bytes in the file, and each built-in format module is 97 to 340 lines ([Checkpoint file formats](https://jabara.iamtatsuki05.com/docs/reference/formats.html)).
- **Split an archive by size or count, and join it back.** Pass `--part-size 2GB` or `--parts 4` to split archives during compression. To split or rejoin an existing archive without re-encoding, run `jabara split` and `jabara join` ([Split an archive into parts and join it back](https://jabara.iamtatsuki05.com/docs/how-to/split-archives.html)).
- **Compress an entire training run.** Pass `--recursive` to process every checkpoint directory under a run folder. Run `compress --dry-run` to preview the planned operations before modifying any files ([Compress the checkpoints of many runs](https://jabara.iamtatsuki05.com/docs/how-to/compress-many-runs.html)).
- **Store delta checkpoints.** `--delta first` encodes each later checkpoint as a difference from the first checkpoint. `--delta previous` encodes each checkpoint against the immediately preceding one, which saves only a few percentage points more space while slowing down restoration. `--base` also accepts a directory, and `jabara.hf.attach(trainer, delta="first")` writes deltas directly from a Hugging Face `Trainer` ([Delta checkpoints](https://jabara.iamtatsuki05.com/docs/how-to/delta-checkpoints.html)).
- **Read options from a config file.** `--config FILE` loads options from JSON, YAML, or TOML. `--show-config` prints the resolved settings without running the command ([Run from a config file](https://jabara.iamtatsuki05.com/docs/how-to/run-from-a-config-file.html)).
- **Inspect CLI help and codecs.** `-h` and `-H` print short and full help output. `jabara man COMMAND` displays the manual page, and `jabara codecs --long` lists each codec along with the references it builds on ([Command-line reference](https://jabara.iamtatsuki05.com/docs/reference/cli.html)).
- **Use Jabara from an AI agent.** The repository includes an agent skill for Claude Code, Codex CLI, GitHub Copilot CLI, Cursor, and Gemini CLI, an `AGENTS.md` guide, and a CLI contract test ([Use Jabara from an AI agent](https://jabara.iamtatsuki05.com/docs/how-to/use-from-an-agent.html)).

## Install

Jabara requires Python 3.10 or newer. The test suite runs on Linux, macOS, and Windows. Install Jabara from PyPI into a virtual environment:

```console
$ python -m venv .venv
$ source .venv/bin/activate
$ pip install "jabara[torch]"
```

In a uv project, run `uv add "jabara[torch]"` instead.

Optional extras add framework and format support. See [Installation](https://jabara.iamtatsuki05.com/docs/getting-started/installation.html) for details.

- `torch` adds PyTorch state support and reads tensor names and roles from `.pt` files.
- `hf` adds the Hugging Face `Trainer` adapter.
- `lightning` adds the PyTorch Lightning plugin.
- `zipnn` adds the `zipnn/1` codec. This extra does not install on Windows.
- `yaml` adds YAML config file support.
- `hdf5` adds HDF5 and Keras file support.

## Quickstart

Compress, verify, and restore a checkpoint directory with the `jabara` CLI. By default, `compress` replaces each `*.safetensors` file and `optimizer.pt` with a verified `.jbr` archive while leaving other files untouched.

Directory compression also handles `torch.save` files written by Accelerate, PyTorch Lightning, DeepSpeed, and Megatron-LM, along with TensorFlow data shards, MindSpore `.ckpt` files, and Flax `flax_model.msgpack` files. For `torch.save` files, Jabara parses pickle opcodes without executing the pickle and reads tensor names through PyTorch's restricted unpickler. When you pass an explicit file path, `compress` also supports NumPy `.npy` and `.npz`, GGUF, Keras `.keras` and HDF5 files, ONNX models with external data, Core ML `weight.bin` files, and any Flax `.msgpack` file. Each format is registered as a single class, and a lossless archive restores the original file byte for byte. See [Checkpoint file formats](https://jabara.iamtatsuki05.com/docs/reference/formats.html).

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

Save and load a PyTorch state from Python:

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

The [tutorial](https://jabara.iamtatsuki05.com/docs/getting-started/tutorial.html) explains both examples step by step. Any command with options can load them from a JSON, YAML, or TOML file through `--config FILE`. See [Run from a config file](https://jabara.iamtatsuki05.com/docs/how-to/run-from-a-config-file.html).

You can also split an archive across multiple files by maximum part size with `jabara compress --part-size 2GiB` or by part count with `--parts 4`. Every command reads split parts as a single archive, and `jabara join` reassembles the original archive byte for byte. See [Split an archive into parts and join it back](https://jabara.iamtatsuki05.com/docs/how-to/split-archives.html).

## Codecs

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

A codec that needs a base stores each tensor as its difference from the same tensor in an earlier archive. The [codec reference](https://jabara.iamtatsuki05.com/docs/reference/codecs.html) lists supported dtypes, parameters, and error bounds for lossy codecs.

## Extend Jabara

To extend Jabara, subclass one of the abstract base classes below without modifying any other code. Each linked example is a complete script verified by the test suite.

- `Codec` encodes and decodes one tensor chunk. See [examples/extend/custom_codec.py](examples/extend/custom_codec.py) for a basic codec and [examples/extend/codec_with_params.py](examples/extend/codec_with_params.py) for one with a validated parameter.
- `Assigner` selects the codec for each tensor. See [examples/extend/custom_assigner.py](examples/extend/custom_assigner.py).
- `StateSchema` assigns a role to each tensor based on its path in the nested state. See [examples/extend/custom_schema.py](examples/extend/custom_schema.py).

## Documentation

Read the documentation on the [published site](https://jabara.iamtatsuki05.com/docs/). GitHub displays its MyST sources as raw text.

- [Installation](https://jabara.iamtatsuki05.com/docs/getting-started/installation.html) and the [tutorial](https://jabara.iamtatsuki05.com/docs/getting-started/tutorial.html)
- [Command-line reference](https://jabara.iamtatsuki05.com/docs/reference/cli.html), and [Use Jabara from an AI agent](https://jabara.iamtatsuki05.com/docs/how-to/use-from-an-agent.html) with the agent skill in [skills/jabara/](skills/jabara/SKILL.md) for Claude Code, Codex, GitHub Copilot, Gemini CLI, Cursor, and other agents
- [Built-in codecs](https://jabara.iamtatsuki05.com/docs/reference/codecs.html)
- [Archive format](https://jabara.iamtatsuki05.com/docs/reference/archive-format.html) and [JSON schemas](https://jabara.iamtatsuki05.com/docs/reference/schemas.html)
- [Python API](https://jabara.iamtatsuki05.com/docs/reference/api.html)
- [DESIGN.md](DESIGN.md) defines the data shapes and module boundaries.

To build the site from a local clone, run `uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html` and open `docs/_build/html/index.html`. [docs/README.md](docs/README.md) documents the Japanese build and explains how the sources are tested.

To work on Jabara, run `uv sync` in the clone to install the locked `dev` group, then run `uv run tox` for tests, ruff, and mypy.

## License

MIT. See [LICENSE](LICENSE).
