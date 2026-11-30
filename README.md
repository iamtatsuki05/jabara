# Jabara

English / [日本語](README_JA.md)

Jabara compresses training checkpoints: model weights and optimizer state. Lossless compression, deltas against an earlier checkpoint, and quantization all sit behind one codec interface. By default Jabara restores every tensor bit for bit, every read checks a CRC-32, and an archive gets a lossy codec only when you opt in.

![The result of the live demo: for a small checkpoint, the stored size of each codec as a bar split into weights, first moment, and second moment, with five lossless codecs marked bit-exact and two lossy codecs marked with their largest error.](docs/assets/readme-demo.png)

- **Live demo:** https://iamtatsuki05.github.io/jabara/demo/ (runs in your browser and uploads nothing)
- **Project page:** https://iamtatsuki05.github.io/jabara/
- **Results viewer:** https://iamtatsuki05.github.io/jabara/results/
- **Documentation:** [English](https://iamtatsuki05.github.io/jabara/docs/) / [日本語](https://iamtatsuki05.github.io/jabara/docs/ja/)

## Who it is for

Jabara is for checkpoints that you keep and read back later: the checkpoints of seed and hyperparameter sweeps, intermediate checkpoints kept for analysis, and runs that resume after an interruption or that someone else resumes. Saves and loads take longer than without Jabara, and a framework cannot memory-map an archive, so it is not a format to serve a model from. [Who Jabara is for](https://iamtatsuki05.github.io/jabara/docs/explanation/use-cases.html) gives the measured sizes and costs, and [Compress the checkpoints of many runs](https://iamtatsuki05.github.io/jabara/docs/how-to/compress-many-runs.html) shows the commands for a finished sweep. [Jabara and general-purpose archivers](https://iamtatsuki05.github.io/jabara/docs/explanation/archivers.html) compares it with `tar`, `zip`, `gzip`, and `zstd`.

## Install

Jabara needs Python 3.10 or newer and is not on PyPI yet. Install it from a clone into a virtual environment:

```console
$ git clone https://github.com/iamtatsuki05/jabara
$ cd jabara
$ python -m venv .venv
$ source .venv/bin/activate
$ pip install ".[torch]"
```

With uv, replace the last three lines with `uv sync --no-dev --extra torch` and `source .venv/bin/activate`.

The extras are `torch` (PyTorch state, and the tensor names and roles of `.pt` files), `hf` (the Hugging Face `Trainer` adapter), `lightning` (the PyTorch Lightning plugin), `zipnn` (the `zipnn/1` codec), `yaml` (YAML config files), and `hdf5` (HDF5 and Keras files). See [Installation](https://iamtatsuki05.github.io/jabara/docs/getting-started/installation.html).

## Quickstart

Compress a checkpoint directory, check it, and restore it. `compress` replaces each `*.safetensors` file and `optimizer.pt` with a verified `.jbr` archive and leaves the other files alone. It also takes the files that Accelerate, PyTorch Lightning, DeepSpeed, and Megatron-LM write with `torch.save`, without unpickling them, and, when you name the file, NumPy `.npy` and `.npz`, GGUF, and Keras `.keras` and HDF5 files. Each format is one class in a registry, and a lossless archive restores the file byte for byte (see [Checkpoint file formats](https://iamtatsuki05.github.io/jabara/docs/reference/formats.html)).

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

The [tutorial](https://iamtatsuki05.github.io/jabara/docs/getting-started/tutorial.html) explains both examples. Every command that has options also reads them from a JSON, YAML, or TOML file with `--config FILE`; see [Run from a config file](https://iamtatsuki05.github.io/jabara/docs/how-to/run-from-a-config-file.html).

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

A codec that needs a base stores each tensor as its difference from the same tensor in an earlier archive. The [codec reference](https://iamtatsuki05.github.io/jabara/docs/reference/codecs.html) gives the dtypes, the parameters, and the error bounds of the lossy codecs.

## Extend Jabara

To extend Jabara, subclass one of these abstract base classes. You change no other code. Each example is a complete script, and a test runs all of them.

- `Codec` turns one chunk of one tensor into bytes and back: [examples/extend/custom_codec.py](examples/extend/custom_codec.py), and with a validated parameter, [examples/extend/codec_with_params.py](examples/extend/codec_with_params.py).
- `Assigner` chooses the codec for each tensor: [examples/extend/custom_assigner.py](examples/extend/custom_assigner.py).
- `StateSchema` names the role of each tensor from its path in the nested state: [examples/extend/custom_schema.py](examples/extend/custom_schema.py).

## Documentation

Read the documentation on the [published site](https://iamtatsuki05.github.io/jabara/docs/). GitHub shows its MyST sources as raw text.

- [Installation](https://iamtatsuki05.github.io/jabara/docs/getting-started/installation.html) and the [tutorial](https://iamtatsuki05.github.io/jabara/docs/getting-started/tutorial.html)
- [Command-line reference](https://iamtatsuki05.github.io/jabara/docs/reference/cli.html), and [Use Jabara from an AI agent](https://iamtatsuki05.github.io/jabara/docs/how-to/use-from-an-agent.html) with the agent skill in [skills/jabara/](skills/jabara/SKILL.md) for Claude Code, Codex, GitHub Copilot, Gemini CLI, Cursor, and other agents
- [Built-in codecs](https://iamtatsuki05.github.io/jabara/docs/reference/codecs.html)
- [Archive format](https://iamtatsuki05.github.io/jabara/docs/reference/archive-format.html) and [JSON schemas](https://iamtatsuki05.github.io/jabara/docs/reference/schemas.html)
- [Python API](https://iamtatsuki05.github.io/jabara/docs/reference/api.html)
- [DESIGN.md](DESIGN.md) sets the data shapes and module boundaries.

To build the site from the clone, run `uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html` and open `docs/_build/html/index.html`. [docs/README.md](docs/README.md) gives the Japanese build and explains how the sources are tested.

To work on Jabara, run `uv sync` in the clone to install the locked `dev` group, then `uv run tox` to run the tests, ruff, and mypy.

## License

MIT. See [LICENSE](LICENSE).
