# How Trainer saves checkpoints

`jabara.hf.attach` compresses each checkpoint inside the Hugging Face `Trainer`'s save call. Training waits while Jabara writes and verifies every archive. The save call returns when this work finishes. No background thread continues after the call.

## What a save does

1. The `Trainer` writes its usual files and rotates old checkpoints.
2. Jabara converts each `*.safetensors` file and `optimizer.pt` in the new checkpoint directory into a separate `.jbr` archive.
3. Jabara deletes the originals only after it writes and verifies every archive.

If any archive fails, the checkpoint stays uncompressed and the error, such as `LossyNotAllowedError`, propagates out of `Trainer.train`.

In multi-process runs, only the process that the `Trainer` designates to save (`args.should_save`) runs compression. The other processes return after the `Trainer`'s own save and wait at the next collective operation (see "More than one process" in {doc}`../how-to/hugging-face-trainer`).

If a save is interrupted, each file remains as the original, the archive, or both. When training resumes with Jabara attached, the adapter loads the original file when present and the archive otherwise.

A hard crash can also leave a `*.tmp` file. Resuming ignores that file, and you can safely delete it (see {doc}`../how-to/hugging-face-trainer`).

## What `threads` sets

`threads` sets the size of the thread pool that encodes and decodes chunks in parallel. All tensors in a file share this thread pool, so chunks from different tensors run at the same time.

Small chunks can take longer to hand to a pool thread than to process. When the pool has no chunks from the file, Jabara processes these chunks on the calling thread. The thresholds are 512 bytes for encoding and 16 KiB for decoding. Checkpoints made of many tiny tensors therefore gain little from extra threads.

Delta tensors share the same thread pool. Jabara decodes the matching chunk of the base tensor before encoding the delta.

The exception is a tensor whose codec manages its own threads, such as `zipnn/1`. Jabara processes that tensor alone and gives the codec all `threads` threads for each chunk. If the base of a delta tensor uses such a codec, Jabara waits for earlier chunks to finish. It then decodes the entire base tensor before processing the delta tensor.

Files are compressed one after another. The comparison report times only the codec's share of the wait, not the full save (see {doc}`../how-to/compare-codecs`).

## Why the Hub strategies are refused

When `hub_strategy` is set to `checkpoint` or `all_checkpoints`, the `Trainer` uploads the checkpoint directory to the Hugging Face Hub in the background. Because that upload would race with compression, `check_arguments` and `attach` reject both strategies.
