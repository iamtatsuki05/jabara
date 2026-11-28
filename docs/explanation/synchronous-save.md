# Why the Trainer adapter compresses synchronously

`jabara.hf.attach` compresses a checkpoint inside the `Trainer`'s save call. The save returns after the archives are written and verified, and no thread outlives it. Compression could instead run in the background while training continues. Jabara does not do that, for these reasons.

- **The checkpoint is never half compressed while the run goes on.** Rotation, a Hub upload, a crash, or a user copying the directory all see either the original files or finished archives, never a file that a background job is about to replace.
- **Failure is visible where it happens.** An error such as `LossyNotAllowedError` propagates out of `Trainer.train`. A background failure would surface later, or not at all.
- **The interrupt cases stay small.** A save that is interrupted leaves each file as the original, the original beside an archive, or the archive alone. A resume reads all three. With a background job there would be more states, and the adapter could not describe them (see {doc}`../how-to/hugging-face-trainer`).
- **The Trainer's own rules keep working.** The `Trainer` rotates checkpoints by directory modification time. Jabara restores that time after it changes the directory, so no checkpoint looks newer than it is.
- **Hub uploads would race.** With `hub_strategy` set to `checkpoint` or `all_checkpoints`, the `Trainer` uploads the checkpoint folder in the background, which would race with compression. `check_arguments` refuses those strategies.

The cost is that a save takes as long as the compression, and training waits. `threads` sets the size of the pool that codes the chunks of one tensor in parallel. Tensors and files are coded one after another. The comparison report times the codec's share of that wait, not the whole save (see {doc}`../how-to/compare-codecs`).
