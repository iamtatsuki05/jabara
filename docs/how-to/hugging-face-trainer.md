# Hugging Face Trainer

Jabara compresses the checkpoints saved by a Hugging Face `Trainer`. You can resume training directly from these archives. It supports single-process training and multi-process distributed data-parallel training (see "More than one process" below).

Install Jabara with the `hf` extra before running these examples (see {doc}`../getting-started/installation`).

The examples train a tiny, randomly initialized GPT-2 model on CPU. Save the following file as `tiny_trainer.py` (`docs/_snippets/tiny_trainer.py` in the repository clone) so the examples can import it. In your own code, keep your existing `TrainingArguments` and `Trainer`.

```{literalinclude} ../_snippets/tiny_trainer.py
:language: python
```

For a full training script, see [`scripts/integrations/transformers`](https://github.com/iamtatsuki05/jabara/blob/main/scripts/integrations/transformers/README.md). It adds the same Jabara calls to the official `run_clm.py` example behind a `--jabara` flag and shows the exact commands and code changes.

## Compress every checkpoint

Before calling `train()`, validate the arguments, build the `Trainer`, and attach Jabara:

```{testcode}
import jabara.hf
from tiny_trainer import make_arguments, make_trainer

args = make_arguments()
jabara.hf.check_arguments(args)
trainer = make_trainer(args)
jabara.hf.attach(trainer)
trainer.train()
```

`attach` modifies only that `Trainer` instance. On each save, the `Trainer` first writes the normal checkpoint and runs its usual rotation of old checkpoints. Jabara then replaces the model weight files (`*.safetensors`) and `optimizer.pt` with verified archives. The save call waits until all archives are written and verified. Training then continues with a complete checkpoint (see {doc}`../explanation/synchronous-save`).

`attach` also accepts `threads`, `assign`, and `allow_lossy`. `threads` sets the size of the thread pool used to encode chunks. `assign` selects an assigner for choosing codecs (see {doc}`choose-codecs`). If you pass a lossy assigner, you must also pass `allow_lossy=True` (see {doc}`lossy`).

### Call `check_arguments` before you build the Trainer

If `push_to_hub` is enabled, `Trainer(...)` creates the Hub repository before `attach` has a chance to reject an unsupported configuration. Call `jabara.hf.check_arguments(args)` first. This checks `TrainingArguments` before creating a repository. Pass the same `threads` value that you plan to pass to `attach`. `attach` runs the same checks again and also checks for DeepSpeed and FSDP, which can only be detected on a built `Trainer`.

## What a checkpoint directory holds

```{testcode}
import os

names = sorted(os.listdir("out/checkpoint-4"))
print([n for n in names if n.endswith(".jbr")])
print("model.safetensors" in names, "optimizer.pt" in names)
print("trainer_state.json" in names, "scheduler.pt" in names)
```

```{testoutput}
['model.safetensors.jbr', 'optimizer.pt.jbr']
False False
True True
```

The model weights and optimizer state are stored as `.jbr` archives. If `save_pretrained` splits a model across multiple files such as `model-00001-of-00002.safetensors`, Jabara creates one archive per shard and leaves `model.safetensors.index.json` unchanged. Metadata files such as `trainer_state.json`, `scheduler.pt`, `rng_state.pth`, and configuration files stay as the `Trainer` wrote them. Run `jabara ls` or `jabara verify` on the checkpoint directory to inspect the archives.

After adding or removing files, Jabara restores the checkpoint directory's original modification time. Because the `Trainer` uses modification times to rotate old checkpoints, Jabara does not alter which checkpoint appears newest.

## Resume

Attach Jabara to the `Trainer` before resuming from a compressed checkpoint:

```{testcode}
before = sorted(os.listdir("out/checkpoint-2"))
resumed = make_trainer(make_arguments())
jabara.hf.attach(resumed)
resumed.train(resume_from_checkpoint="out/checkpoint-2")
print(resumed.state.global_step)
print(sorted(os.listdir("out/checkpoint-2")) == before)
```

```{testoutput}
4
True
```

When loading a checkpoint, the `Trainer` opens `model.safetensors` (or the shard files listed in `model.safetensors.index.json`) and `optimizer.pt` by name. The attached adapter temporarily restores those files next to their archives, runs the original loader, and deletes the restored copies afterward. The archives remain untouched, and the directory returns to its original state.

Resuming prints `There were missing keys in the checkpoint model loaded: ['lm_head.weight']`, just as it does without Jabara. This model ties `lm_head.weight` to the input embeddings, so no weights are lost.

If you resume without calling `attach`, loading fails because `model.safetensors` is not present:

```{testcode}
plain = make_trainer(make_arguments())
try:
    plain.train(resume_from_checkpoint="out/checkpoint-2")
except ValueError as error:
    print(error)
```

```{testoutput}
Can't find a valid checkpoint at out/checkpoint-2
```

## Load the best model at the end

`load_best_model_at_end` works without extra steps. Before loading the weights from `state.best_model_checkpoint`, the attached `Trainer` restores them from their archive.

```{testcode}
args = make_arguments(
    "best", eval_strategy="steps", eval_steps=2, load_best_model_at_end=True, metric_for_best_model="loss"
)
best = make_trainer(args)
jabara.hf.attach(best)
best.train()
print(sorted(n for n in os.listdir(best.state.best_model_checkpoint) if n.endswith(".jbr")))
```

```{testoutput}
['model.safetensors.jbr', 'optimizer.pt.jbr']
```

## Recover from an interrupted save or resume

If an `Exception`, `KeyboardInterrupt`, or `SystemExit` interrupts a save, each model file and `optimizer.pt` ends up in one of three clean states. Every archive left on disk is complete and verified, and no temporary files remain.

- **Only the original file exists.** The interruption happened while Jabara was writing archives. Jabara deleted the partial set of archives for this save, so a plain `Trainer` without Jabara can load the directory.
- **Both the original file and its archive exist.** The interruption happened after all archives were written and verified, while Jabara was deleting the original files. The archive contains the exact contents of the original file.
- **Only the archive exists.** Jabara already deleted the original file. Only a `Trainer` with Jabara attached can load the directory.

### Check for an older archive

An older save written into the same directory can also leave an archive next to a newer original file. In that case, the archive may be stale and not match the original file. File names alone cannot distinguish a stale archive from an interrupted save. Run `jabara compress --dry-run --keep` on the directory to check without modifying anything. It restores each archive in memory and compares it against the original file.

When you resume with Jabara attached, the adapter reads the original file when one is present and reads the archive otherwise. It leaves the directory unchanged even if the resume is interrupted, and it never deletes an original file that sits next to an archive.

### Choose how to recover

To recover an interrupted directory, treat the original file as the version saved by the `Trainer` and choose one of these options:

- To keep the checkpoint compressed, delete every archive that sits next to an original file and compress the directory again. This also replaces any stale archive from an earlier save.
- To make the checkpoint loadable without Jabara, delete every archive that sits next to an original file and run `jabara decompress` on the directory to restore the remaining archives.
- To let the `Trainer` recover automatically, save the same step again. The new save overwrites the original files and finishes with the checkpoint compressed.

The following example simulates the second state by restoring `optimizer.pt` next to its archive, removing the archive, and compressing the directory again:

```{testcode}
from jabara.files import SUFFIX, compress_dir, decompress_file

checkpoint = "out/checkpoint-4"
decompress_file(f"{checkpoint}/optimizer.pt{SUFFIX}", keep=True)
print(sorted(n for n in os.listdir(checkpoint) if n.startswith("optimizer")))
os.remove(f"{checkpoint}/optimizer.pt{SUFFIX}")
compress_dir(checkpoint)
print(sorted(n for n in os.listdir(checkpoint) if n.startswith("optimizer")))
```

```{testoutput}
['optimizer.pt', 'optimizer.pt.jbr']
['optimizer.pt.jbr']
```

### After a hard crash

A hard crash such as a power loss or `SIGKILL` skips cleanup. It can leave behind `*.tmp` files, which you can safely delete, and archives sitting next to original files. A later resume uses the original files. If a hard crash happens during a resume, a fully restored original file may remain next to its archive, and the next resume uses that file.

While a directory contains an original file next to its archive, `jabara decompress` and `jabara compress` (without `--keep`) refuse to run on that directory. `jabara compress --keep` checks each pair instead. It keeps any pair whose archive restores to the exact original file and refuses any mismatch with an explanation of what it found and how to fix it (see {doc}`../reference/cli`). When `jabara compress --keep` exits with status 0, every model file and `optimizer.pt` sitting next to an archive has been verified against it, so deleting the original files loses nothing.

## Save checkpoints as deltas

Passing `delta="first"` stores each checkpoint as a delta against the oldest fully compressed checkpoint in the run (normally the first checkpoint):

```text
jabara.hf.attach(trainer, delta="first")
```

### Retention and resume

- `save_total_limit` still limits how many checkpoints are kept, and the base checkpoint counts toward that limit. Any checkpoint needed as a base by a kept checkpoint is never deleted. For example, `save_total_limit=2` keeps the first checkpoint and the newest checkpoint. In this mode, the adapter handles checkpoint rotation itself and keeps both the newest and the best checkpoint, matching the `Trainer`.
- `save_total_limit=1` raises `ValueError`. At the end of training, the `Trainer` would delete every checkpoint except the best one, which would delete the base.
- When resuming or running `load_best_model_at_end`, Jabara locates the base among sibling checkpoint directories by matching its index CRC-32, just as `jabara decompress --recursive` does. If the base is missing or damaged, the resume stops with `BaseMismatchError`, names the missing or damaged base, and restores nothing.
### Base copies and symbolic links

- A checkpoint directory that is a symbolic link is never used as a base because resuming does not follow symbolic links. Rotation never deletes a symlinked checkpoint and does not count it toward `save_total_limit`. A checkpoint saved next to a symlink is written in full or as a delta against another regular checkpoint. Rotation also preserves any checkpoint needed as a base by a delta archive stored outside the regular checkpoint directories, such as inside a symlink target or in the run directory itself.
- Rotation deletes a base checkpoint only when every delta archive referencing it can instead read another valid copy of that base. Jabara decodes the substitute copy in full to confirm it is intact. If deltas would find a damaged copy first, such as one in `run/backup`, rotation keeps the original base beyond `save_total_limit` without warning until you move the damaged copy away.
### Damaged or incomplete bases

- If a base archive is damaged, rotation still keeps that checkpoint for as long as another kept checkpoint depends on it, and Jabara stops using it as a base for new saves. Subsequent saves are written in full or against another intact checkpoint. If a base has a readable index but a corrupted chunk, Jabara discovers the damage during the save. That checkpoint is then written in full, training continues, and Jabara emits a `DamagedBaseWarning` naming the base. Later saves use a different base. The warning is emitted once per training process. If you resume the run, the first save tries that base once more, writes the checkpoint in full, and warns again.
- An interrupted save leaves original files on disk, which cannot serve as a base. The next save is written in full or against an older compressed checkpoint, and the interrupted save deletes nothing.
- Do not delete or move the first checkpoint yourself. Only `"first"` is supported because a chain of deltas would force rotation to keep every checkpoint in the chain.

## More than one process

Distributed data-parallel training launched with `torchrun` or `accelerate launch` needs no extra Jabara calls. Every process runs your script and calls `check_arguments` and `attach`. This mode was tested on one machine with two CPU processes using the gloo backend and `torchrun`.

### Saving and restoring across processes

- Only the process allowed to write checkpoints (`args.should_save`, global rank 0) compresses checkpoints after the `Trainer` saves them and rotates old checkpoints, including when `delta="first"` is set. Other processes never write, restore, or delete archives.
- On resume and during `load_best_model_at_end`, every process needs to read the checkpoint. Process 0 restores the files. Every process waits for restoration to finish, then loads the files. After all processes finish loading, process 0 deletes the restored copies.
- Put the output directory on a file system where files written by one process are immediately visible to all other processes. Otherwise, a process that cannot yet see the restored files raises `JabaraError` reporting that process 0 failed to restore them even though it succeeded.
- While process 0 compresses a checkpoint, the other processes wait at the next training step. If a process waits longer than `ddp_timeout` (1800 seconds by default), it exits with an error. If saving and compressing one checkpoint can exceed that duration, increase `ddp_timeout` in `TrainingArguments`.
### Errors during resume

- If process 0 fails to restore an archive, for example because it is damaged, process 0 raises the underlying error and every other process raises `JabaraError` reporting that process 0 did not restore the file. No process loads partial state.
- If the `Trainer`'s own loading step fails in one process, that process raises its error after the other processes finish loading, and `torchrun` terminates the remaining processes.
- If a process crashes during loading, the surviving processes wait until the launcher stops them or `ddp_timeout` expires. `torchrun` stops all processes as soon as one fails. Launchers that do not stop siblings immediately, such as `srun`, leave them waiting until `ddp_timeout`, and the NCCL backend on GPUs may not notice the dead process until then. Restored files may remain next to their archives after such a crash. This matches the interrupted-resume state described in "Recover from an interrupted save or resume" above, and the next resume uses those files.
### Slow startup

- If host name lookups or reverse address lookups are slow on your machine, multi-process startup stalls whether or not you use Jabara. `torchrun` performs these lookups at startup and exit, and each process performs one when connecting to the launcher's store. Startup can take minutes even when training takes seconds. On the GitHub Actions macOS runner, each lookup took 35 s because the resolver queried mDNSResponder before `/etc/hosts` and mDNSResponder did not respond. Writing `host: cache file mdns`, `addrinfo: cache file mdns`, and `nameinfo: cache file mdns` to `/etc/sysinfo.conf` and setting `SYSINFO_CONF_ENABLE=1` made lookups resolve immediately from `/etc/hosts`, reducing a two-process launch from 320 s to 8 to 21 s.
### Supported and tested configurations

- `save_on_each_node=True` is refused with more than one process because two processes on a shared file system would try to compress the same checkpoint.
- A single process driving multiple GPUs via `torch.nn.DataParallel` counts as one process and is handled as single-process training. This setup was not tested on GPUs.

Multi-node clusters, network file systems, GPUs with the NCCL backend, separate disks per node, launchers other than `torchrun`, Windows (where `torchrun` does not start in the Windows build of PyTorch), and checkpoints large enough to approach `ddp_timeout` were not tested. On CPU, transformers releases older than 5.18 cannot resume multi-process runs with or without Jabara because the `Trainer` attempts to load `optimizer.pt` onto device `cpu:0`, which PyTorch rejects. Two-process resume was therefore not tested on those releases.

## Refused configurations

`check_arguments` and `attach` raise `ValueError` for unsupported settings with the following messages:

```{testcode}
from unittest import mock

from transformers import TrainingArguments
from transformers.training_args import ParallelMode


def refusal(args, **kwargs):
    try:
        jabara.hf.check_arguments(args, **kwargs)
    except ValueError as error:
        print(error)


refusal(make_arguments("o"), threads=0)
refusal(make_arguments("o", push_to_hub=True, hub_strategy="checkpoint"))
# Stand-ins for a launch with two processes: by torchrun, and on TPU.
two = mock.patch.object(TrainingArguments, "world_size", new_callable=mock.PropertyMock, return_value=2)
for mode in (ParallelMode.DISTRIBUTED, ParallelMode.TPU):
    with two, mock.patch.object(TrainingArguments, "parallel_mode", new_callable=mock.PropertyMock, return_value=mode):
        refusal(make_arguments("o", save_on_each_node=True))
```

```{testoutput}
threads must be at least 1, got 0
hub_strategy='checkpoint' uploads checkpoint folders in the background, which would race with compression; use 'every_save' or 'end'
jabara.hf does not support save_on_each_node with more than one process: on a file system that the nodes share, two processes would compress the same checkpoint
jabara.hf supports more than one process only in distributed data-parallel training (torchrun or accelerate launch), not with parallel_mode='tpu'
```

`hub_strategy='all_checkpoints'` is refused in the same way.

`attach` also refuses DeepSpeed with `jabara.hf does not support DeepSpeed: it keeps the model and optimizer state in a global_step* folder inside the checkpoint, which the adapter neither compresses nor restores`, and refuses FSDP with `jabara.hf does not support FSDP: it saves the optimizer state as optimizer.bin or in a torch.distributed.checkpoint folder, which the adapter does not restore`.

The adapter handles only files at the top level of a checkpoint directory. With FSDP's default full state dict in `Trainer`, `optimizer.bin` would be compressed without being restored, causing resume to continue silently without optimizer or scheduler state.

FSDP on XLA is refused with `jabara.hf does not support FSDP on XLA`.

`attach` also refuses models sharded across processes by tensor, context, or sequence parallelism or by a `distributed_config` passed to `from_pretrained`, raising `jabara.hf does not support a model split over its processes (tensor, context, or sequence parallelism, or a distributed_config): only one process compresses and restores`.

All checks run before `attach` modifies the `Trainer`.

## Stop compressing

Call `jabara.hf.detach(trainer)` to restore the original `Trainer` methods so subsequent saves are uncompressed. Already-compressed checkpoints stay compressed and still require Jabara attached when resuming.

```{testcode}
stopped = make_trainer(make_arguments("stopped"))
jabara.hf.attach(stopped)
jabara.hf.detach(stopped)
stopped.train()
print(sorted(n for n in os.listdir("stopped/checkpoint-4") if n.startswith(("model", "optimizer"))))
```

```{testoutput}
['model.safetensors', 'optimizer.pt']
```

If you replaced any of the four patched methods after calling `attach`, `detach` raises `RuntimeError` and leaves the `Trainer` unchanged. Calling `attach` a second time on the same `Trainer` replaces the previous Jabara settings.

## Compatibility

`jabara.hf` patches four private `Trainer` methods that transformers does not treat as a stable API, and it depends on the checkpoint file names `model*.safetensors` and `optimizer.pt`. Tests cover transformers 5.10.1 (the minimum version allowed by the `hf` extra), 5.20.2, and 5.24.1. A future transformers release that renames any of those four methods or changes their signatures will break `attach`.
