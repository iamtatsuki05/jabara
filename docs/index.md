# Jabara

Jabara compresses the checkpoints of a training run: the model weights and the optimizer state. Lossless coders, differences against an earlier checkpoint, and quantization all implement one codec interface, so you can use them, compare them, and add your own in the same way.

By default every tensor is restored bit for bit, and every read checks a CRC-32 per chunk. Writing an archive with a lossy codec requires `allow_lossy=True`, and the archive records the largest error the codec introduced.

You can use Jabara from the `jabara` command, from Python, or through the adapters for the Hugging Face `Trainer` and PyTorch Lightning.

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
how-to/choose-codecs
how-to/delta-checkpoints
how-to/lossy
how-to/export-weights
how-to/compare-codecs
how-to/extend
```

```{toctree}
:maxdepth: 2
:caption: Explanation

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
reference/archive-format
reference/schemas
reference/api
```
