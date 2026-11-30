# Jabara

English / [日本語](README_JA.md)

Jabara compresses training checkpoints: model weights and optimizer state. Lossless coders, differences against an earlier checkpoint, and quantizers all implement one codec interface. By default it restores every tensor bit for bit, checks a CRC-32 on every read, and writes an archive with a lossy codec only when you opt in.

![The result of the live demo: for a small checkpoint, the stored size of each codec as a bar split into weights, first moment and second moment, with five lossless codecs marked bit-exact and two lossy codecs marked with their largest error.](docs/assets/readme-demo.png)

- **Live demo:** https://iamtatsuki05.github.io/jabara/demo/ (runs the library in your browser; nothing is uploaded)
- **Project page:** https://iamtatsuki05.github.io/jabara/
- **Results viewer:** https://iamtatsuki05.github.io/jabara/results/
- **Documentation:** [English](https://iamtatsuki05.github.io/jabara/docs/) / [日本語](https://iamtatsuki05.github.io/jabara/docs/ja/)
- **Design document:** [DESIGN.md](DESIGN.md)

## Install

Jabara is not on PyPI yet. Install it from a clone into a virtual environment, with Python 3.10 or newer:

```console
$ git clone https://github.com/iamtatsuki05/jabara
$ cd jabara
$ python -m venv .venv
$ source .venv/bin/activate
$ pip install ".[torch]"
```

With uv, run `uv sync --no-dev --extra torch` in the clone and `source .venv/bin/activate` instead of the last three lines.

The extras are `torch` (PyTorch state and `.pt` files), `hf` (the Hugging Face `Trainer` adapter), `lightning` (the PyTorch Lightning plugin), and `zipnn` (the `zipnn/1` codec). See [Installation](https://iamtatsuki05.github.io/jabara/docs/getting-started/installation.html).

## Quickstart

Compress a checkpoint directory, check it, and restore it. `compress` replaces each `*.safetensors` file and `optimizer.pt` with a verified `.jbr` archive and leaves the other files alone.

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

The [tutorial](https://iamtatsuki05.github.io/jabara/docs/getting-started/tutorial.html) walks through both.

## Codecs

| Codec | Kind | Needs a base |
| --- | --- | --- |
| `bytegroup-zstd/1` | lossless | no |
| `quant8-linear/1` | lossy | no |
| `quant8-log/1` | lossy | no |
| `raw/1` | lossless | no |
| `sub-delta/1` | lossless | yes |
| `xor-delta/1` | lossless | yes |
| `zipnn/1` | lossless | no |
| `zstd/1` | lossless | no |

A codec that needs a base stores a tensor as its difference from the same tensor in an earlier archive. The [codec reference](https://iamtatsuki05.github.io/jabara/docs/reference/codecs.html) gives the dtypes, the parameters, and the error bounds of the lossy codecs.

## Extend Jabara

Each extension point is an abstract base class. To extend Jabara, subclass one of them. No other code changes. Each example below is a complete script, and a test runs all of them.

- `Codec` turns one chunk of one tensor into bytes and back. Example: [examples/extend/custom_codec.py](examples/extend/custom_codec.py).
- `Codec` with a validated parameter. Example: [examples/extend/codec_with_params.py](examples/extend/codec_with_params.py).
- `Assigner` chooses the codec for each tensor. Example: [examples/extend/custom_assigner.py](examples/extend/custom_assigner.py).
- `StateSchema` names the role of each tensor from its path in the nested state. Example: [examples/extend/custom_schema.py](examples/extend/custom_schema.py).

## Documentation

The documentation is published at [iamtatsuki05.github.io/jabara/docs](https://iamtatsuki05.github.io/jabara/docs/). It is a Sphinx site, and its pages use MyST directives that GitHub shows as raw text, so read them on the published site.

- [Installation](https://iamtatsuki05.github.io/jabara/docs/getting-started/installation.html) and the [tutorial](https://iamtatsuki05.github.io/jabara/docs/getting-started/tutorial.html)
- [Command line reference](https://iamtatsuki05.github.io/jabara/docs/reference/cli.html)
- [Built-in codecs](https://iamtatsuki05.github.io/jabara/docs/reference/codecs.html)
- [Archive format](https://iamtatsuki05.github.io/jabara/docs/reference/archive-format.html) and [JSON schemas](https://iamtatsuki05.github.io/jabara/docs/reference/schemas.html)
- [Python API](https://iamtatsuki05.github.io/jabara/docs/reference/api.html)
- [DESIGN.md](DESIGN.md) fixes the data shapes and module boundaries.

To read it offline or to check a change to it, build the site from the clone with `uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html` and open `docs/_build/html/index.html`. Build the Japanese site into the same folder with `uv run --group docs sphinx-build -W --keep-going -b html docs/ja docs/_build/html/ja`, and open `docs/_build/html/ja/index.html`. [docs/README.md](docs/README.md) describes the sources and how they are tested.

To work on Jabara, run `uv sync` in the clone to install the locked dependencies of the `dev` group, and `uv run tox` to run the tests, ruff, and mypy.

## License

MIT. See [LICENSE](LICENSE).
