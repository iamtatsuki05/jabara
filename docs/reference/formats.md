# Checkpoint file formats

A format takes a checkpoint file apart into tensors and puts it back together. `jabara compress` and `compress_file` take a file in any format below, and `jabara decompress` writes it back byte for byte when the archive is lossless. The tables are generated from the format registry, `jabara.formats`.

- `safetensors`: the JSON header is kept as text, and every tensor is compressed.
- `torch-zip`: any file that `torch.save` wrote in its zip layout (PyTorch 1.6 and later). Each tensor storage is compressed, and the bytes around the storages (the pickle, the zip headers) are kept as one more tensor, `(remainder)`. The pickle is never run: the dtype and size of each storage are read from its opcodes. Tensor names and roles come from `torch.load(weights_only=True)`. When that refuses the file because it holds a class outside PyTorch's allow-list (a DeepSpeed ZeRO optimizer state, a Megatron-LM checkpoint with its `argparse.Namespace`, Lightning hyperparameters kept as an object), every storage gets the role `other`, the command prints one `jabara:` line on stderr, and the file is still compressed and restored byte for byte. A role-based assigner then chooses no lossy codec for it.
- `torch-zip` refuses, and leaves as it is, a `torch.save` file in the legacy format from before PyTorch 1.6 and a zip whose members are compressed.
- In a checkpoint directory, `compress` takes only the file names in the Files column, so `scheduler.pt`, `rng_state.pth`, `training_args.bin`, and `scheduler.bin` stay as they are. A file named on its own may have any name that the format's patterns match: `*.safetensors`, `*.pt`, `*.pth`, `*.bin`, `*.ckpt`.
- To add a format, see {doc}`../how-to/extend`. The second table gives the size of each built-in format's module.

```{include} ../_generated/formats.md
```
