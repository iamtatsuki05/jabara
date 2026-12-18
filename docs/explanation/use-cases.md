# Who Jabara is for

Jabara is for training checkpoints that you keep and load later to resume or analyze a run. It is not a format for model serving or repeated model loading.

A checkpoint that can resume training holds both the model weights and the optimizer state. With Adam and FP32 tensors, the first and second moments take twice as many bytes as the weights. A training run saves these checkpoints repeatedly, and a sweep of N runs that each keep K checkpoints stores N × K of them.

## What it saves and what it costs

We measured 12 checkpoints from four fine-tuning runs of SmolLM2-135M, SmolLM2-360M, and Qwen2.5-0.5B. The weights and optimizer state were FP32. Standalone lossless codecs other than `raw/1` compressed tensors to between 82.9% (`zipnn/1`) and 92.1% (`zstd/1`) of their original bytes. The default codec, `bytegroup-zstd/1`, stored 84.1%. The [results viewer](https://jabara.iamtatsuki05.com/results/) breaks these results down by tensor role, and {doc}`archivers` compares them with `tar` and `zstd` on the same checkpoints.

Saving and loading take longer than without Jabara. For one 1.6 GB checkpoint of SmolLM2-135M, a save with the `Trainer` adapter took 7.1 s, compared with 1.0 s for the `Trainer`'s own save and 4.1 s for that save followed by an fsync.

With a warm page cache, loading took 5.1 s with Jabara and 0.5 s without it. With a cold page cache, loading took 8.1 s with Jabara and 4.1 s without it. All of these numbers come from short runs of small models, measured on one machine per benchmark with Jabara 0.3.1.

## Seed sweeps and hyperparameter searches

Jabara compresses each checkpoint independently and without loss. Add the savings for each checkpoint to calculate the total savings across a sweep. Attach Jabara to each run to compress checkpoints as they are saved, or compress the checkpoint directories after the runs finish (see {doc}`../how-to/compress-many-runs`).

`jabara compress RUN --recursive` processes every checkpoint directory in a run, and `--dry-run` lists what it would compress first. When `save_pretrained` splits weights across several safetensors files, Jabara writes one archive per file and leaves the index file unchanged.

Storing a checkpoint as a delta against another run works differently. Runs that start from the same pretrained weights can store their fine-tuned weights as a delta against an archive of that shared base, either one file or a full directory at a time (`jabara compress DIR --base BASE_DIR`).

How much space that saves has not been measured, and runs starting from different random weights are unlikely to see a gain. `jabara bench --base` measures delta savings on your own checkpoints without writing a file.

## Long runs that resume often

On preemptible or time-limited machines, training jobs save checkpoints frequently to limit lost progress after an interruption. The `Trainer` adapter and the PyTorch Lightning plugin compress each checkpoint inside the save call, and resuming from the archives restores every tensor bit for bit (see {doc}`../how-to/hugging-face-trainer` and {doc}`../how-to/pytorch-lightning`).

In a resume test of SmolLM2-135M over 100 steps with deterministic kernels, the training loss matched at every step after resuming from the archives versus the original checkpoint. A save with the `Trainer` adapter returns only after every archive is written and verified, so training pauses longer at each save (see {doc}`synchronous-save`). The `Trainer` adapter supports single-process training and multi-process distributed data-parallel training, which was tested with two processes on one machine.

## Intermediate checkpoints kept for analysis

Analyzing training dynamics, probing, averaging checkpoints, and selecting the best step all require past checkpoints. Lossless storage keeps compression error out of these results. Archives restore every tensor bit for bit by default (see {doc}`lossless-by-default`). `jabara export-weights` writes the weights of one archive to a plain safetensors file without restoring the optimizer state (see {doc}`../how-to/export-weights`).

A later checkpoint in the same run can also be stored as a delta against an earlier one (see {doc}`../how-to/delta-checkpoints`). Against a checkpoint 50 steps earlier, `xor-delta/1` stored the weights in 69.1% of their bytes. For the first moment, both delta codecs produced larger archives than standalone `bytegroup-zstd/1`.

`jabara compress RUN --recursive --delta first` stores every checkpoint in a run after the first as a delta against the first. `--delta previous` chains each checkpoint to the one immediately before it. In the delta guide's illustrative measurements, `--delta previous` saved only 2 to 4 percentage points more than `first` and restored more slowly. Deltas between checkpoints further apart than 50 steps were not measured.

## A run that someone else resumes

Releasing only the model weights lets others evaluate a model, not resume training where it stopped. A compressed checkpoint directory preserves both the optimizer state and the trainer's other files. The recipient installs Jabara, runs `jabara verify` on the copy, and then either runs `jabara decompress` or resumes directly with an adapter attached.

Decode a `zipnn/1` archive only when it comes from a trusted source. `zipnn` decodes in native code that trusts length fields inside the payload, so a crafted chunk or one corrupted on disk or in transfer can crash the process with SIGABRT, SIGSEGV, or SIGBUS before Jabara can check it.

Because the CRC-32 covers the decoded bytes, Jabara checks it only after `zipnn` returns. As a result, `jabara verify` cannot catch the corruption as a `ChecksumError`, and `--recursive` stops at that archive.

A delta archive always requires its base. Send the base alongside it, and pass `--base` to `jabara verify` and `jabara decompress` when working with the delta archive.

To fit a transfer or file-size limit, split each archive into parts of a maximum size (`--part-size 2GB`) or a fixed number of parts (`--parts 4`). Every command reads split parts as a single archive, and `jabara join` reassembles a lossless archive byte for byte (see {doc}`../how-to/split-archives`). The `Trainer` adapter resumes from a delta archive when its base checkpoint sits in a sibling directory.

## Work on checkpoint compression

To compare a new codec against the built-in ones on real optimizer state, implement one subclass and run `jabara bench` on your checkpoints (see {doc}`../how-to/extend` and {doc}`../how-to/compare-codecs`). Every candidate runs on the same tensors with the same chunking and thread count.

Checkpoint file formats use a registry as well. To support a format Jabara does not handle, add one `CheckpointFormat` subclass and a parser that locates tensor bytes in the file. For comparison, the built-in format modules are 97 to 340 lines each (see {doc}`../reference/formats`).

For a lossy codec, a small measured error is not enough. In a resume test, the 8-bit quantizer with the smaller measured error still raised the training loss. Validate a lossy codec by resuming training from its archives (see {doc}`../how-to/lossy`).

## Scripts and AI coding agents

Every `jabara` command runs without interactive prompts and documents its exit statuses. `ls --json`, `bench --json`, and `codecs --json` output JSON, and the `bench --json` report follows a published schema. The repository includes an agent skill and an `AGENTS.md`, and the documentation site serves `llms.txt` and `llms-full.txt` (see {doc}`../how-to/use-from-an-agent`).

## What it is not for

Training and inference frameworks cannot memory-map a Jabara archive or load it in parallel. Jabara must decode every archive first. `jabara decompress` and the `Trainer` adapter write the original files back before the framework reads them, and memory-mapping or parallel shard loading applies only after that step.

For a model that you serve or load often, this restore step cancels out the fast loading of safetensors. Keep a plain safetensors copy for those uses, which you can create with `jabara export-weights`. If you only need one tensor in Python, `Archive.read` decodes that tensor by name without restoring the rest of the archive.
