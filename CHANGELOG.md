# Changelog

Notable changes to the `jabara` package, the `jabara` command, the site, and the docs.
Each version is a [GitHub release](https://github.com/iamtatsuki05/jabara/releases). Jabara is not on PyPI.

## [Unreleased]

- `jabara compress`, `decompress`, and `verify` take `--base` as the directory of an earlier compressed checkpoint, for a single file or for a checkpoint directory, and so do `compress_file`, `decompress_file`, `compress_dir`, and `decompress_dir` in Python. Each tensor is coded against the tensor of the same name in any archive of that directory, so the two checkpoints may split their weights over files differently. An archive whose tensors refer to more than one base archive is archive format 2, which 0.1.0 refuses with `ArchiveFormatError`; every other archive stays format 1.
- `jabara compress`, `decompress`, `verify`, and `ls` take `--recursive` for a directory of checkpoint directories (`checkpoint-100`, `checkpoint-200`, ...), and `jabara.files.checkpoint_dirs` lists them. Each checkpoint stays all or nothing, a failure stops the run with one line that says how far it got, and a second run skips what is done. `compress --dry-run` lists what would be compressed. `compress --recursive --delta first` codes every checkpoint but the first against the first; `decompress` and `verify` find the base archives among the other checkpoints, and `decompress` refuses to delete archives that a sibling directory needs unless that sibling is restored first or you pass `--keep`. `compress_file` refuses to replace an archive that a sibling checkpoint needs as its base.
- `jabara -h` and `jabara COMMAND -h` print a short help: the usage, one line per option, and an example. `--help`, `-H`, and `jabara help COMMAND` print the full help: what the command reads, writes, and prints, every option with the values it takes and its default, the exit status, examples, and related commands. `jabara` with no argument prints the short help and still exits 2.
- Manual pages: the package installs `jabara(1)` and one page per command, such as `jabara-compress(1)`, so `man jabara` works in a virtual environment or after `pipx install`. `jabara man COMMAND` shows the same page anywhere.
- Checkpoint file formats are a registry, `jabara.formats`: a format is one `CheckpointFormat` subclass with `@register_format`, and the formats reference page is generated from the registry. A new built-in format, `torch-zip`, takes any file that `torch.save` wrote in its zip layout without unpickling it, and restores it byte for byte: `pytorch_model*.bin`, Accelerate's `optimizer.bin`, PyTorch Lightning's `*.ckpt`, DeepSpeed's `mp_rank_*_model_states.pt` and `*_optim_states.pt`, and Megatron-LM's `model_optim_rng.pt`, besides `optimizer.pt`. Tensor names and roles come from `torch.load(weights_only=True)`; when it refuses a file, the tensors get the role `other` and the command prints one line on stderr. `optimizer.pt` and other torch files now come back byte for byte, where 0.1.0 restored the same state with `torch.save`; archives that 0.1.0 wrote still decompress. A torch file that `weights_only=True` refuses is now compressed instead of refused, and `compress` and `bench` on torch files no longer need torch installed.

## [0.1.0] - 2026-11-30

First release.

- Compresses the weights and optimizer state of a training checkpoint into `.jbr` archives. By default every tensor comes back bit for bit, and every read checks a CRC-32 per chunk.
- Eight codecs behind one `Codec` interface: `raw/1`, `zstd/1`, `bytegroup-zstd/1`, and `zipnn/1` (lossless); `xor-delta/1` and `sub-delta/1` (lossless, as a difference from the same tensor in an earlier archive); `quant8-linear/1` and `quant8-log/1` (lossy, used only when the caller opts in, with the largest error of each tensor recorded in the archive).
- `jabara.torch.save_state` and `load_state` store a nested PyTorch state, such as an optimizer's `state_dict()`, in an archive that is read without unpickling.
- The `jabara` command: `compress`, `decompress`, `verify`, `ls`, `export-weights`, `bench`, and `codecs`. `compress` works on one file or on a checkpoint directory, where it replaces each `*.safetensors` file and `optimizer.pt` with a verified archive.
- Adapters: `jabara.hf.attach` compresses each checkpoint a Hugging Face `Trainer` saves and restores it on resume, and `jabara.lightning.JabaraCheckpointIO` writes PyTorch Lightning checkpoints as archives.
- `jabara.bench.compare` runs a set of codecs on the same tensors and reports the stored size, the encode and decode throughput, and whether each round trip is exact.
- Extension points: a new codec, a rule that picks the codec of each tensor, or the tensor roles of another optimizer is one subclass of `Codec`, `Assigner`, or `StateSchema`.
- A live demo that runs the library in the browser with Pyodide, on a small preset checkpoint or a `.safetensors` file of your own, without uploading it; a results viewer for `jabara.bench` reports; and a project page.
- Documentation in English and Japanese: installation, a tutorial, how-to guides (Hugging Face `Trainer`, PyTorch Lightning, a plain PyTorch loop, choosing codecs, delta checkpoints, lossy codecs, exporting weights, comparing codecs, extending Jabara), explanations, and a reference for the command, the codecs, the archive format, the JSON schemas, and the Python API.
- The official transformers `run_clm.py`, PyTorch ImageNet, and Lightning ImageNet examples with Jabara added in fenced blocks. CI checks that the rest of each file is identical to upstream.

[0.1.0]: https://github.com/iamtatsuki05/jabara/releases/tag/v0.1.0
