# Jabara

Jabara compresses model weights and optimizer state so you can keep more training checkpoints. By default, you can restore the original files byte for byte. Jabara checks each chunk's CRC-32 checksum as it reads the archive.

## Try Jabara

[Try the demo in your browser](https://jabara.iamtatsuki05.com/demo/) or [watch the two-minute video](https://www.youtube.com/watch?v=McntTeEFmKM).

To work locally, [install Jabara](getting-started/installation.md). The [tutorial](getting-started/tutorial.md) walks you through compressing, verifying, and restoring a sample checkpoint.

## Work with checkpoints

- **Save and resume training** with [Hugging Face Trainer](how-to/hugging-face-trainer.md), [PyTorch Lightning](how-to/pytorch-lightning.md), or [your own PyTorch loop](how-to/pytorch-loop.md).
- **After training**, [compress a run](how-to/compress-many-runs.md), [restore files in parallel](how-to/restore-many-files.md), or [export just the weights](how-to/export-weights.md).
- **Compare codecs** using [benchmark results](https://jabara.iamtatsuki05.com/results/) or [your own data](how-to/compare-codecs.md).

Keep the base archive to restore [delta checkpoints](how-to/delta-checkpoints.md). [Lossy compression](how-to/lossy.md) requires `allow_lossy=True`.

## Look up a command or format

See the [command-line reference](reference/cli.md), [Python API](reference/api.md), or [supported file formats](reference/formats.md).

To [add a format](how-to/extend.md), implement `CheckpointFormat`. For comparison, each built-in format module is 97 to 340 lines.

```{toctree}
:hidden:
:maxdepth: 1
:caption: Getting started

getting-started/installation
getting-started/tutorial
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Save during training

how-to/hugging-face-trainer
how-to/pytorch-lightning
how-to/pytorch-loop
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Manage files

how-to/compress-many-runs
how-to/restore-many-files
how-to/export-weights
how-to/split-archives
how-to/run-from-a-config-file
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Choose a compression method

how-to/choose-codecs
how-to/compare-codecs
how-to/delta-checkpoints
how-to/lossy
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Automation and extensions

how-to/use-from-an-agent
how-to/extend
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: How Jabara works

explanation/use-cases
explanation/archivers
explanation/tensor-roles
explanation/lossless-by-default
explanation/synchronous-save
explanation/scope
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Reference

reference/cli
reference/api
reference/formats
reference/codecs
reference/archive-format
reference/schemas
```
