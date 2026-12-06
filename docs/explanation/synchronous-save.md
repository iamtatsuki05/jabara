# What the Trainer adapter does inside a save

`jabara.hf.attach` compresses each checkpoint inside the Hugging Face `Trainer`'s save call. Compression runs synchronously, so the save returns only after every archive is written and verified, and no background thread outlives the call. Training waits until compression finishes.

## What a save does

The `Trainer` first writes its usual checkpoint files and rotates old checkpoints. Jabara then converts every `*.safetensors` file and `optimizer.pt` in the new checkpoint directory into a verified `.jbr` archive. It deletes the originals only after all archives succeed. If any archive fails, the checkpoint stays uncompressed and the error, such as `LossyNotAllowedError`, propagates out of `Trainer.train`. In multi-process runs, only the process that the `Trainer` designates to save (`args.should_save`) runs compression. The other processes return after the `Trainer`'s own save and wait at the next collective operation (see "More than one process" in {doc}`../how-to/hugging-face-trainer`).

If a save is interrupted, each file remains as the original, the archive, or both. When training resumes with Jabara attached, the adapter loads the original file when present and the archive otherwise. A hard crash can also leave a `*.tmp` file. Resuming ignores that file, and you can safely delete it (see {doc}`../how-to/hugging-face-trainer`).

## What `threads` sets

`threads` sets the size of the thread pool that encodes and decodes chunks in parallel. All tensors in a file share this thread pool, so chunks from different tensors run at the same time. When no chunk of the file is on the thread pool, chunks under 512 bytes for encoding or under 16 KiB for decoding run on the calling thread, because handing them to a pool thread costs more than processing them. Checkpoints made of many tiny tensors therefore gain little from extra threads.

Delta tensors share the same thread pool. Each delta chunk decodes the base tensor chunk it refers to, then encodes itself. The exception is a tensor whose codec manages its own threads, such as `zipnn/1`. Jabara processes that tensor alone and gives the codec all `threads` threads for each chunk. If a delta tensor's base uses such a codec, Jabara decodes the entire base tensor first, so the delta tensor starts only after earlier chunks finish.

Files are compressed one after another. The comparison report times only the codec's share of the wait, not the full save (see {doc}`../how-to/compare-codecs`).

## Why the Hub strategies are refused

When `hub_strategy` is set to `checkpoint` or `all_checkpoints`, the `Trainer` uploads the checkpoint directory to the Hugging Face Hub in the background. Because that upload would race with compression, `check_arguments` and `attach` reject both strategies.
