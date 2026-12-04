# Jabara

Jabara compresses the checkpoints of a training run: the model weights and the optimizer state. Lossless compression, deltas against an earlier checkpoint, and quantization all implement one codec interface, so you can use, compare, and add codecs in the same way.

Jabara is for checkpoints that you keep and read back, to resume a run or to analyse it, such as the checkpoints of a seed sweep. It is not a format to serve a model from. {doc}`explanation/use-cases` describes each case, what Jabara does in it, and what it costs.

By default, every tensor is restored bit for bit, and every read checks a CRC-32 per chunk. Writing an archive with a lossy codec requires `allow_lossy=True`, and the archive records the largest error that the codec introduced.

What you can do:

- **Take many file formats through one registry.** `jabara compress` reads safetensors, `torch.save` files (taken apart from the pickle's opcodes without running it; tensor names come from PyTorch's restricted unpickler), NumPy, GGUF, Keras and HDF5, ONNX, TensorFlow and MindSpore checkpoints, Core ML weight files, and Flax msgpack files, and a lossless archive restores each file byte for byte. A new format is one `CheckpointFormat` subclass plus the code that finds the tensor bytes in the file, and the built-in format modules are 97 to 340 lines each ({doc}`reference/formats`).
- **Split an archive by size or by count, and join it back.** `--part-size 2GB` or `--parts 4` cuts each archive, and `jabara split` and `jabara join` change an archive that exists without encoding it again ({doc}`how-to/split-archives`).
- **Handle a whole run.** `--recursive` takes every checkpoint directory of a run, and `compress --dry-run` lists what it would do before it changes anything ({doc}`how-to/compress-many-runs`).
- **Store deltas.** `--delta first` codes each later checkpoint against the first one and `--delta previous` against the one before it, which saves only a few points more and restores slower. `--base` takes a directory too, and `jabara.hf.attach(trainer, delta="first")` saves deltas from a `Trainer` ({doc}`how-to/delta-checkpoints`).
- **Read options from a file.** `--config FILE` takes JSON, YAML, or TOML, and `--show-config` prints the settings without running the command ({doc}`how-to/run-from-a-config-file`).
- **Find your way in the command.** `-h` and `-H` print the short and the full help, `jabara man COMMAND` shows the manual page, and `jabara codecs --long` lists each codec with the works it builds on ({doc}`reference/cli`).
- **Hand it to an agent.** The repository ships an agent skill for Claude Code, Codex CLI, GitHub Copilot CLI, Cursor, and Gemini CLI, an `AGENTS.md`, and a test of the command's contract ({doc}`how-to/use-from-an-agent`).

You can use Jabara from the `jabara` command, from Python, or through the adapters for the Hugging Face `Trainer` and PyTorch Lightning.

The [live demo](https://jabara.iamtatsuki05.com/demo/) runs the library in your browser, the [results viewer](https://jabara.iamtatsuki05.com/results/) shows the measurements, and a two-minute [demo video](https://www.youtube.com/watch?v=McntTeEFmKM) on YouTube walks through both and the `jabara` command.

```{toctree}
:maxdepth: 2
:caption: Getting started

getting-started/installation
getting-started/tutorial
```

```{toctree}
:maxdepth: 2
:caption: How-to guides

how-to/hugging-face-trainer
how-to/pytorch-lightning
how-to/pytorch-loop
how-to/compress-many-runs
how-to/restore-many-files
how-to/choose-codecs
how-to/delta-checkpoints
how-to/lossy
how-to/export-weights
how-to/split-archives
how-to/run-from-a-config-file
how-to/compare-codecs
how-to/use-from-an-agent
how-to/extend
```

```{toctree}
:maxdepth: 2
:caption: Explanation

explanation/use-cases
explanation/archivers
explanation/tensor-roles
explanation/lossless-by-default
explanation/synchronous-save
explanation/scope
```

```{toctree}
:maxdepth: 2
:caption: Reference

reference/cli
reference/codecs
reference/formats
reference/archive-format
reference/schemas
reference/api
```
