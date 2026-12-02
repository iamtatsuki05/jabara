# What the Trainer adapter does inside a save

`jabara.hf.attach` compresses a checkpoint inside the `Trainer`'s save call. The call is synchronous: the save returns after the archives are written and verified, and no thread outlives it. Training waits for the compression.

## What a save does

The `Trainer` first writes its usual files, including its rotation of old checkpoints. Then Jabara turns every `*.safetensors` file and `optimizer.pt` of the new checkpoint directory into a verified `.jbr` archive. It deletes the originals only after all archives are written. If one archive fails, the checkpoint stays uncompressed, and an error such as `LossyNotAllowedError` propagates out of `Trainer.train`. With more than one process, only the process that the `Trainer` lets save (`args.should_save`) compresses; the others return after the `Trainer`'s own save and wait for it at the next collective operation (see "More than one process" in {doc}`../how-to/hugging-face-trainer`).

An interrupted save leaves each file as the original, the archive, or both. A resume with Jabara attached loads the original where there is one, and the archive otherwise. A hard crash can also leave a `*.tmp` file, which a resume ignores and you can delete (see {doc}`../how-to/hugging-face-trainer`).

## What `threads` sets

`threads` sets the size of the thread pool that codes chunks in parallel. All tensors of a file share the pool, so the chunks of different tensors are coded at the same time. A chunk under 512 bytes to encode, or under 16 KiB to decode, is coded on the calling thread when no chunk of the file is on the pool, because handing it to a pool thread costs more than coding it, so a checkpoint of many tiny tensors gets little from more threads. A delta tensor is coded together with the others too: each of its chunks decodes the chunk of the base tensor it refers to, then codes its own. The exception is a tensor whose codec runs threads of its own, such as `zipnn/1`. It is coded alone, and the codec gets all `threads` threads for each chunk. A delta tensor whose base tensor has such a codec decodes the whole base tensor first, so it starts only when the chunks before it are done. Files are coded one after another. The comparison report times the codec's share of the wait, not the whole save (see {doc}`../how-to/compare-codecs`).

## Why the Hub strategies are refused

With `hub_strategy` set to `checkpoint` or `all_checkpoints`, the `Trainer` uploads the checkpoint directory in the background. That upload would race with compression, so `check_arguments` and `attach` refuse both strategies.
