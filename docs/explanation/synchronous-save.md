# What the Trainer adapter does inside a save

`jabara.hf.attach` compresses a checkpoint inside the `Trainer`'s save call. The call is synchronous: the save returns after the archives are written and verified, and no thread outlives it. Training waits for the compression.

## What a save does

The `Trainer` first writes its usual files, including its own rotation of old checkpoints. Then Jabara turns every `*.safetensors` file and `optimizer.pt` of the new checkpoint directory into a `.jbr` archive and verifies each archive. It deletes the originals only after all archives are written. If one archive fails, the checkpoint stays uncompressed. An error such as `LossyNotAllowedError` propagates out of `Trainer.train`.

An interrupted save leaves each file in one of three forms: the original alone, the original beside an archive, or the archive alone. A resume with Jabara attached loads each file from any of these forms: the original where there is one, the archive otherwise. A hard crash can also leave a `*.tmp` file. A resume does not read it, and you can delete it (see {doc}`../how-to/hugging-face-trainer`).

## What `threads` sets

`threads` sets the size of the pool that codes chunks in parallel. The chunks of all tensors of a file share it, so the chunks of different tensors are coded at the same time, and a checkpoint of many small tensors is not limited to one thread. Two kinds of tensor are exceptions. A delta tensor starts when the chunks before it are done, because it reads its base tensor first, so delta tensors of one chunk are coded one at a time. A tensor whose codec runs threads of its own, such as `zipnn/1`, is coded alone, and the codec gets all `threads` threads for each chunk. Files are coded one after another. The comparison report times the codec's share of the wait, not the whole save (see {doc}`../how-to/compare-codecs`).

## Why the Hub strategies are refused

With `hub_strategy` set to `checkpoint` or `all_checkpoints`, the `Trainer` uploads the checkpoint folder in the background. That upload would race with compression, so `check_arguments` and `attach` refuse both strategies.
