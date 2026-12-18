# Scope

Jabara is a library for storing training checkpoints and comparing compression methods for them.

## Compression and measurement

Jabara runs on the CPU during training and needs no GPU. It provides one interface for existing methods, including Zstandard, byte grouping, XOR and subtraction deltas, and 8-bit quantization. The goal is to compare and extend these methods, not to introduce a new codec or set a size record.

Each codec processes one chunk of one tensor at a time. ExCP, for example, prunes or quantizes weights together with their optimizer moments. This interface cannot encode those tensors jointly.

`bench` measures the time a codec spends on chunks in memory. To measure the full cost of saving or loading, time the operation itself.

## Training frameworks

### Hugging Face Trainer strategies

The adapter supports distributed data parallelism. We tested two processes on one machine. If `save_pretrained` splits weights across several `*.safetensors` files, `attach` compresses each file.

`attach` rejects tensor, context, and sequence parallelism. It also rejects two strategies whose checkpoint layouts it cannot restore.

- DeepSpeed stores the model and optimizer state in a `global_step*` subdirectory. The adapter only processes files at the top level.
- Fully Sharded Data Parallel (FSDP) stores optimizer state in `optimizer.bin` or a `torch.distributed.checkpoint` directory.

### Lightning strategies

The PyTorch Lightning plugin accepts local paths and rejects URLs. It supports single-device training and DistributedDataParallel (DDP). In DDP, only rank 0 writes checkpoints.

DeepSpeed, sharded FSDP, and `ModelParallelStrategy` write directories directly, bypassing the plugin. Their checkpoints stay uncompressed. See {doc}`../how-to/pytorch-lightning`.

## Reading archives safely

### Pickle handling

`save_state` and the Lightning plugin store tensors, plain values, and dictionaries, lists, or tuples of these values. They reject tensor subclasses and custom objects. These archives contain no pickle data.

Files written by `torch.save` contain pickle data. Instead of loading it with Python's `pickle` module, `jabara compress` parses the opcodes without executing them. It preserves the pickle bytes so `jabara decompress` can restore them. You still decide whether to load the restored file.

For tensor names and roles, Jabara uses PyTorch's restricted unpickler, `torch.load(..., weights_only=True)`. It accepts tensors and plain types. If it rejects the file, tensors retain the role `other`. `load_state` uses the same call to read archives made from these files.

Jabara requires a zip header and torch 2.10 or later for this call. Earlier versions can execute arbitrary code under CVE-2026-24747. Versions up to 2.5.1 are also affected by CVE-2025-32434. On older versions, tensors retain the role `other` and `load_state` rejects archives made from torch files.

### Trust requirements for zipnn

Decode a `zipnn/1` archive only when it comes from a trusted source. `zipnn` decodes in native code that trusts length fields in the payload, so a crafted chunk or one corrupted on disk or in transfer can crash the process with SIGABRT, SIGSEGV, or SIGBUS before Jabara can check it. Because the CRC-32 covers the decoded bytes, Jabara checks it only after `zipnn` returns.

As a result, `jabara verify` cannot catch the corruption as a `ChecksumError`, and `--recursive` stops at that archive. All other built-in codecs report corrupted chunks as `ChecksumError`. Reading a `zipnn/1` archive requires the `zipnn` extra, and without it Jabara decodes no chunks.

## What it keeps replaceable

You can replace the codec, assigner, state schema, checkpoint file format, or framework adapter independently without changing the rest (see {doc}`../how-to/extend`). Checkpoint file formats use a registry, so adding one requires one `CheckpointFormat` subclass. {doc}`../reference/formats` lists the built-in formats and the formats Jabara does not accept.
