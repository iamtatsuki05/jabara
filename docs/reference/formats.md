# Checkpoint file formats

`jabara compress` and `compress_file` use the format registry `jabara.formats` to locate tensors in a file. For a lossless archive, `jabara decompress` restores the original bytes.

## Which files does Jabara compress?

In a directory, `compress` looks for registered checkpoint names. These include `*.ckpt` for Lightning or MindSpore, TensorFlow shards (`*.data-?????-of-?????`), and `flax_model*.msgpack`. It leaves `scheduler.pt`, `rng_state.pth`, `training_args.bin`, and `scheduler.bin` alone.

Directory mode limits target file names to avoid compressing datasets or exported models in the same directory by mistake. Pass a file path directly to `compress` for NumPy, GGUF, HDF5, Keras, ONNX, Core ML, and Flax msgpack files other than `flax_model*.msgpack`. See [Compress a directory](cli.md#directory-patterns).

For multi-file checkpoints, Jabara compresses each file containing tensor bytes separately. The companion `.index` or `.onnx` file stays in place. You need only the archive to restore the compressed file.

Only `hdf5` and `keras` require an extra. All other readers use the Python standard library.

## Supported formats and implementations

The first table lists supported files and explains which formats Jabara rejects. The second gives the size of each format class and module.

```{include} ../_generated/formats.md
```

## `safetensors`

Keeps the JSON header as text and compresses every tensor. Tensors with a dtype defined in the safetensors specification that Jabara does not model natively, such as `F8_E4M3`, `F4`, `F6_E2M3`, and `F6_E3M2`, are stored as `uint8` bytes with role `other`. Any dtype outside the specification is refused.

## `torch-zip`

Handles any file written by `torch.save` in its zip layout (PyTorch 1.6 and later). Each tensor storage is compressed individually. Surrounding bytes, including the pickle stream and zip headers, are stored as an extra tensor named `(remainder)`. Jabara parses the pickle opcodes directly without executing pickle to read each storage's dtype and size.

Tensor names and roles come from PyTorch's restricted unpickler, `torch.load(weights_only=True)`, which Jabara invokes only under torch 2.10 or later on files starting with a zip header.

If `torch.load(weights_only=True)` refuses the file because it contains a class outside PyTorch's allow-list, every storage gets role `other`, one `jabara:` warning line is printed to stderr, and the file is still compressed and restored byte for byte. This occurs with files such as DeepSpeed ZeRO optimizer states, Megatron-LM checkpoints containing `argparse.Namespace`, and Lightning hyperparameters saved as objects. A role-based assigner then selects no lossy codec for those storages.
`torch-zip` stores every storage from a big-endian host (where the `byteorder` record is `big`) as `uint8` bytes with role `other`. This prevents codecs from interpreting the values as little-endian while still restoring the file byte for byte.

`torch-zip` refuses legacy `torch.save` files from before PyTorch 1.6 and zip files with compressed members, leaving them untouched.

## `npy` and `npz`

Handles NumPy array files and uncompressed zips written by `np.savez` or MLX's `mx.savez`. Headers are parsed with `ast.literal_eval`, which executes no code. Headers longer than 64 KiB are refused before parsing; by default `np.load` refuses headers over 10000 characters. Shapes with more than 64 dimensions, NumPy's maximum, are also refused.

Arrays with dtypes Jabara does not model natively (big-endian, structured, or Python object arrays) are stored as `uint8` bytes with role `other`, and Python object arrays are never unpickled.

Fortran-order arrays keep their dtype and shape but receive role `other` because their bytes are stored in column order.

Files from `np.savez_compressed` are refused because re-deflating a member reproduces the original bytes only with an identical zlib build.

## `gguf`

Handles GGUF version 2 and 3 files using `struct` alone. The header and metadata stay untouched. Float and integer tensors keep their dtype, while quantized tensors are stored as `uint8` bytes with role `other`. Metadata-only files with no tensors are stored whole.

## `hdf5` and `keras`

Handles HDF5 files such as Keras 3 `.weights.h5` and Keras 3 `.keras` zip archives that contain one. Both require the `hdf5` extra (`h5py`) to locate each dataset's byte range. Chunked, compressed, external, and virtual datasets are refused because their bytes are not contiguous. Datasets under `optimizer/` (Keras 3) and `optimizer_weights/` (legacy Keras) receive role `other`.

## `onnx` and `onnx-data`

Handles ONNX models and their external data files. Jabara reads the model as a protocol buffer without the `onnx` package. It compresses the `raw_data` of each graph initializer and keeps the rest of the model (the graph and node or subgraph tensors) untouched. An external data file is accepted when named `<model>.onnx.data` or `<model>.onnx_data` next to `<model>.onnx`, which supplies each tensor's offset and size.

## `mindspore`

Handles `.ckpt` files from `mindspore.save_checkpoint`, parsed as protocol buffers without MindSpore. A `.ckpt` file that is a zip archive (such as PyTorch Lightning) still routes to `torch-zip` based on its leading bytes. MindSpore optimizer states get their roles from tensor names (`moment1.` maps to `adam_m`, and `moment2.` maps to `adam_v`). Checkpoints saved with `crc_check=True` end with a CRC-32 that MindSpore verifies, so Jabara compresses them only losslessly. Encrypted checkpoints are refused.

## `tensorflow`

Handles TensorFlow checkpoint data shards named `<prefix>.data-00000-of-00001`. Jabara reads tensor locations from the adjacent `<prefix>.index` table without TensorFlow and leaves the index untouched. Because the index stores a CRC32C for each tensor that TensorFlow checks, shards are compressed only losslessly. Calling `compress_file(..., allow_lossy=True)` with a lossy codec raises `LossyNotAllowedError`.

## `coreml-weights`

Handles Core ML ML program `weight.bin` files located under `Data/com.apple.CoreML/weights/` inside an `.mlpackage`. Each blob becomes a tensor named by the offset at which the program references it. A `weight.bin` file that is a zip archive routes to `torch-zip`.

## `flax-msgpack`

Handles files written by `flax.serialization.to_bytes`, such as Hugging Face Flax `flax_model.msgpack`, without requiring msgpack or Flax. Each array's bytes become a tensor named by its tree path (`params/dense/kernel`), and surrounding msgpack bytes stay untouched. Arrays under `opt_state` receive role `other`. Arrays split into chunks by Flax become one tensor per chunk.

## Orbax

Jabara rejects JAX checkpoints written by Orbax. Orbax 0.12 already compresses every chunk with zstd, with or without OCDBT.

## Add a format

See {doc}`../how-to/extend`. All formats except `safetensors` use `jabara.formats.splice` to extract and reinsert tensors. The zip formats share a reader for uncompressed members. ONNX, MindSpore, and TensorFlow share a reader for the protocol buffer wire format.
