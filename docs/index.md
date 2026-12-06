# Jabara

Jabara compresses model weights and optimizer state from training checkpoints. Lossless compression, delta encoding against an earlier checkpoint, and quantization all implement one codec interface, so you can use, compare, and add codecs in the same way.

Jabara is designed for checkpoints you store and load later to resume or analyze a training run, such as seed sweeps. It is not a format for model serving. {doc}`explanation/use-cases` covers each use case, what Jabara does, and the time overhead.

By default, Jabara restores every tensor bit for bit and verifies a CRC-32 checksum on every chunk read. Writing an archive with a lossy codec requires `allow_lossy=True`, and the archive records the maximum error introduced by the codec.

What you can do:

- **Compress many file formats through one registry.** `jabara compress` reads safetensors, `torch.save` files, NumPy, GGUF, Keras and HDF5, ONNX, TensorFlow and MindSpore checkpoints, Core ML weight files, and Flax msgpack files. For `torch.save` files, Jabara parses pickle opcodes without executing the pickle and reads tensor names through PyTorch's restricted unpickler. A lossless archive restores every supported file byte for byte. Adding a format takes one `CheckpointFormat` subclass plus code that locates tensor bytes in the file, and each built-in format module is 97 to 340 lines ({doc}`reference/formats`).
- **Split an archive by size or count, and join it back.** Pass `--part-size 2GB` or `--parts 4` to split archives during compression. To split or rejoin an existing archive without re-encoding, run `jabara split` and `jabara join` ({doc}`how-to/split-archives`).
- **Compress an entire training run.** Pass `--recursive` to process every checkpoint directory under a run folder. Run `compress --dry-run` to preview the planned operations before modifying any files ({doc}`how-to/compress-many-runs`).
- **Store delta checkpoints.** `--delta first` encodes each later checkpoint as a difference from the first checkpoint. `--delta previous` encodes each checkpoint against the immediately preceding one, which saves only a few percentage points more space while slowing down restoration. `--base` also accepts a directory, and `jabara.hf.attach(trainer, delta="first")` writes deltas directly from a Hugging Face `Trainer` ({doc}`how-to/delta-checkpoints`).
- **Read options from a config file.** `--config FILE` loads options from JSON, YAML, or TOML. `--show-config` prints the resolved settings without running the command ({doc}`how-to/run-from-a-config-file`).
- **Inspect CLI help and codecs.** `-h` and `-H` print short and full help output. `jabara man COMMAND` displays the manual page, and `jabara codecs --long` lists each codec along with the references it builds on ({doc}`reference/cli`).
- **Use Jabara from an AI agent.** The repository includes an agent skill for Claude Code, Codex CLI, GitHub Copilot CLI, Cursor, and Gemini CLI, an `AGENTS.md` guide, and a CLI contract test ({doc}`how-to/use-from-an-agent`).

You can use Jabara from the `jabara` command, from Python, or through the adapters for the Hugging Face `Trainer` and PyTorch Lightning.

The [live demo](https://jabara.iamtatsuki05.com/demo/) runs Jabara in your browser, and the [results viewer](https://jabara.iamtatsuki05.com/results/) shows benchmark measurements. A two-minute [demo video](https://www.youtube.com/watch?v=McntTeEFmKM) on YouTube covers both tools and the `jabara` command.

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
