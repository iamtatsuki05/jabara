# Use Jabara with the Hugging Face Trainer

Jabara can compress every checkpoint that a Hugging Face `Trainer` saves, and the `Trainer` can resume from a compressed checkpoint. Jabara supports one process, and distributed data-parallel training with more than one process (see "More than one process" below). Install Jabara with the `hf` extra (see {doc}`../getting-started/installation`).

The examples train a tiny, randomly initialized GPT-2 on CPU. Save this file as `tiny_trainer.py` (`docs/_snippets/tiny_trainer.py` in the clone), because the examples import it. Your own script keeps its `TrainingArguments` and `Trainer`.

```{literalinclude} ../_snippets/tiny_trainer.py
:language: python
```

[`scripts/integrations/transformers`](https://github.com/iamtatsuki05/jabara/blob/main/scripts/integrations/transformers/README.md) adds the same calls to the official `run_clm.py` example behind a `--jabara` flag, with the commands to run it and the lines that it adds.

## Compress every checkpoint

Check the arguments, build the `Trainer`, and attach Jabara before you train:

```{testcode}
import jabara.hf
from tiny_trainer import make_arguments, make_trainer

args = make_arguments()
jabara.hf.check_arguments(args)
trainer = make_trainer(args)
jabara.hf.attach(trainer)
trainer.train()
```

`attach` changes this `Trainer` instance only. Each save first writes the usual checkpoint, including the `Trainer`'s rotation of old checkpoints. Jabara then replaces the model files (`*.safetensors`) and `optimizer.pt` with verified archives. The save returns after the archives are written, so a checkpoint is never half compressed while training goes on (see {doc}`../explanation/synchronous-save`).

`attach` also takes `threads`, `assign`, and `allow_lossy`. `threads` sets the size of the thread pool that codes the chunks. `assign` is an assigner (see {doc}`choose-codecs`), and a lossy assigner needs `allow_lossy=True` (see {doc}`lossy`).

### Call `check_arguments` before you build the Trainer

When `push_to_hub` is set, `Trainer(...)` creates the Hub repository before `attach` can refuse the configuration. `jabara.hf.check_arguments(args)` refuses it from the `TrainingArguments` alone, before anything is created. Pass it the same `threads` as `attach`. `attach` repeats these checks. Only `attach` can refuse DeepSpeed and FSDP, because only a built `Trainer` reports them.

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

The weights and the optimizer state are archives. A model that `save_pretrained` splits over several files, `model-00001-of-00002.safetensors` and the rest, gets one archive per file, and `model.safetensors.index.json` stays as it is. The other files stay as the `Trainer` wrote them: `trainer_state.json`, `scheduler.pt`, `rng_state.pth`, and the configuration files. To inspect the archives, run `jabara ls` or `jabara verify` on the directory.

After Jabara adds or removes files, it sets the directory's modification time back. The `Trainer` rotates checkpoints by that time, so Jabara does not change which checkpoint looks newest.

## Resume

Attach Jabara to the resuming `Trainer` too:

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

The `Trainer` opens `model.safetensors`, or the files that `model.safetensors.index.json` lists, and `optimizer.pt` by name. For each load, the attached `Trainer` restores them next to their archives, runs the original loader, and deletes them. The archives stay untouched, and the directory ends as it was.

The resume prints `There were missing keys in the checkpoint model loaded: ['lm_head.weight']`, as it does without Jabara. The model ties `lm_head.weight` to the embeddings, so no weights are lost.

Without `attach`, the same call fails, because the directory holds no `model.safetensors`:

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

`load_best_model_at_end` needs no extra step. The attached `Trainer` restores the weights of `state.best_model_checkpoint` from their archive before it loads them.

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

An `Exception`, `KeyboardInterrupt`, or `SystemExit` during a save leaves each model file and `optimizer.pt` in one of three states. Every archive on disk is complete and verified, and no temporary file remains.

- **The original alone.** The interrupt came while the archives were written. Jabara removed the archives of this save, so a `Trainer` without Jabara can load the directory.
- **The original beside its archive.** The interrupt came after all archives were written and verified, while Jabara was deleting the originals. The archive encodes the original.
- **The archive alone.** The original of this file was deleted. Only a `Trainer` with Jabara attached can load the directory.

An older save into the same directory can also leave an archive beside an original. That archive may not encode the original. The file names do not tell the two cases apart; `jabara compress --dry-run --keep` on the directory does, without changing anything, by restoring each such archive in memory and comparing it with the original (see below).

A resume with Jabara attached reads the original where there is one, and the archive otherwise. It leaves the directory as it found it, even when the resume is interrupted, and never deletes an original that sits beside an archive.

To recover, treat the original as the file that the `Trainer` saved, and pick one of these:

- To keep the directory compressed, remove each archive that sits beside an original, and compress again. This also replaces a stale archive from an older save.
- To make the directory loadable without Jabara, remove each archive that sits beside an original. Then run `jabara decompress` on the directory to restore the remaining archives.
- To let the `Trainer` do it, save the same step again. The save overwrites the originals and ends with the checkpoint compressed.

This example creates the second state by restoring `optimizer.pt` next to its archive. Then it removes the archive and compresses the directory again:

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

A hard crash, such as a power loss or `SIGKILL`, runs no cleanup. It can leave a `*.tmp` file, which you can delete, and an archive beside every original. A resume uses the originals. A crash during a resume can leave a restored original beside its archive. That file is complete, and a later resume uses it.

While a directory holds an original beside its archive, `jabara decompress` and `jabara compress` without `--keep` refuse the directory. `jabara compress --keep` checks each pair instead: it leaves a pair whose archive gives the original back, and refuses any other with a line that says what it found and what to do (see {doc}`../reference/cli`). When it exits with status 0, every model file and `optimizer.pt` beside its archive was checked against it, and deleting such a file loses nothing.

## Save checkpoints as deltas

`delta="first"` saves each checkpoint as a delta against the oldest earlier checkpoint of the run that is fully compressed, which is the first one:

```text
jabara.hf.attach(trainer, delta="first")
```

- `save_total_limit` still applies, but the base is kept: a checkpoint that a kept checkpoint needs as its base is never deleted and counts toward the limit. With `save_total_limit=2` the run keeps its first and its newest checkpoint. The adapter rotates the checkpoints itself in this mode, and keeps the newest and the best one, as the `Trainer` does.
- `save_total_limit=1` is refused with `ValueError`: at the end of training the `Trainer` then deletes every checkpoint but the best, base included.
- A resume or `load_best_model_at_end` finds the base by the CRC-32 of its index among the sibling checkpoint directories, as `jabara decompress --recursive` does. If it is missing, or there but damaged, the resume stops with `BaseMismatchError` before it restores anything, and names the base.
- A checkpoint directory that is a symbolic link is never used as a base, since a resume does not look through such a link, and rotation never deletes it: it is not counted toward `save_total_limit`. A save next to it is written in full, or against another checkpoint. Rotation also keeps a checkpoint that a delta archive outside the checkpoint directories needs, such as one in such a link or in the run directory itself.
- Rotation deletes a base only when every delta archive written against it would read a copy that restores in its place, which it decodes in full to check. A copy with damaged data that the deltas read first, such as one in `run/backup`, keeps the base beyond `save_total_limit`, without a warning, until you move that copy away.
- A base whose archive is damaged keeps its checkpoint through rotation for as long as a kept checkpoint is written against it, and is not used as a base: the next save is written in full, or against another checkpoint. A base whose index opens but a chunk of which does not decode shows only during the save: that checkpoint is then written in full, with a `DamagedBaseWarning` that names the base, and training goes on; the later saves are written against another checkpoint. The warning comes once per training process: a resumed run tries that base once more at its first save, writes that checkpoint in full too, and warns again.
- After an interrupted save the checkpoint holds its originals, which are no base. The next save is written in full, or against an older checkpoint, and nothing is deleted by the interrupted one.
- Do not delete or move the first checkpoint yourself. Only `"first"` exists: a chain would keep every checkpoint, which no limit can rotate.

## More than one process

Distributed data-parallel training, as `torchrun` or `accelerate launch` starts it, needs no other call. Every process runs your script, so every process calls `check_arguments` and `attach`. This was tested with two processes on one machine, on CPU with the gloo backend, started by `torchrun`.

- The process that the `Trainer` lets write files (`args.should_save`, the process of global rank 0) compresses each checkpoint after the `Trainer` has saved it, and rotates old checkpoints, also with `delta="first"`. The other processes never write, restore, or delete an archive.
- On resume and for `load_best_model_at_end`, every process reads the checkpoint. Process 0 restores the files, every process waits until it has, every process loads them, every process waits again, and then process 0 deletes the restored files.
- The output directory must therefore be on a file system where a file that one process writes is visible to the other processes as soon as it is written. Otherwise a process that does not yet see the restored files raises `JabaraError` saying that process 0 did not restore them, although it did.
- While process 0 compresses a checkpoint, the other processes wait for it at the next training step. A process that waits longer than `ddp_timeout` (1800 seconds by default) stops with an error. If the `Trainer`'s save and the compression of one checkpoint together can take longer, raise `ddp_timeout` in `TrainingArguments`.
- If process 0 cannot restore an archive, for example a damaged one, it raises that error, and every other process raises `JabaraError` saying that process 0 did not restore the file. No process loads anything.
- If the `Trainer`'s own loading fails in one process, that process raises its error once the others have loaded, and `torchrun` then stops the other processes.
- If a process dies while the processes load, the others wait until the launcher stops them or `ddp_timeout` passes. `torchrun` stops them as soon as one process fails. A launcher that does not, such as `srun`, leaves them waiting until `ddp_timeout`, and with the NCCL backend on GPUs a process may notice the dead one only then. Restored files can then stay beside their archives. That is the state that an interrupted resume leaves (see "Recover from an interrupted save or resume" above), and the next resume uses those files.
- On a machine where a lookup of its own host name or a reverse lookup of its own addresses is slow, a launch waits for those lookups, with or without Jabara: `torchrun` makes them at start and at exit, and each process makes one when it connects to the launcher's store. The symptom is a start that takes minutes although training takes seconds. On the macOS runner of GitHub Actions each such lookup took 35 s, because the resolver asks mDNSResponder before `/etc/hosts` and mDNSResponder did not answer there. Writing `host: cache file mdns`, `addrinfo: cache file mdns` and `nameinfo: cache file mdns` to `/etc/sysinfo.conf` and setting `SYSINFO_CONF_ENABLE=1` in the environment made the lookups answer from `/etc/hosts` at once, and a two-process launch took 8 to 21 s instead of 320 s.
- `save_on_each_node=True` with more than one process is refused: on a file system that the nodes share, two processes would compress the same checkpoint.
- One process that drives several GPUs through `torch.nn.DataParallel` is a single process, and the adapter treats it as one. This was not tested on GPUs.

Not tested: several machines, network file systems, GPUs with the NCCL backend, a separate disk on each machine, launchers other than `torchrun`, Windows (where `torchrun` does not start with the Windows build of PyTorch), and checkpoints large enough to approach `ddp_timeout`. On CPU, transformers releases before 5.18 cannot resume a run of more than one process, with or without Jabara: the `Trainer` loads `optimizer.pt` onto the device `cpu:0`, which torch refuses. With those releases the resume of two processes was therefore not tested.

## Refused configurations

`check_arguments` and `attach` raise `ValueError` with these messages:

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

`hub_strategy='all_checkpoints'` is refused the same way. `attach` also refuses DeepSpeed and FSDP, with `jabara.hf does not support DeepSpeed: it keeps the model and optimizer state in a global_step* folder inside the checkpoint, which the adapter neither compresses nor restores` and `jabara.hf does not support FSDP: it saves the optimizer state as optimizer.bin or in a torch.distributed.checkpoint folder, which the adapter does not restore`. The adapter works on the files at the top level of a checkpoint directory only. With FSDP's full state dict, the default through the `Trainer`'s arguments, `optimizer.bin` would be compressed but not restored, and a resume would go on without the optimizer and scheduler state, without an error. FSDP on XLA is refused with `jabara.hf does not support FSDP on XLA`. `attach` refuses a model split over the processes, by tensor, context, or sequence parallelism or by a `distributed_config` given to `from_pretrained`, with `jabara.hf does not support a model split over its processes (tensor, context, or sequence parallelism, or a distributed_config): only one process compresses and restores`. Every refusal comes before `attach` changes anything.

## Stop compressing

`jabara.hf.detach(trainer)` puts back the methods that `attach` replaced, so later saves are plain. Checkpoints that are already compressed stay compressed, and resuming from them still needs Jabara attached.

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

If you replaced one of the four patched methods after `attach`, `detach` raises `RuntimeError` and changes nothing. A second `attach` on the same `Trainer` replaces the earlier settings.

## Compatibility

`jabara.hf` patches four private methods of `Trainer` that transformers does not keep stable, and relies on the checkpoint file names `model*.safetensors` and `optimizer.pt`. The tests cover transformers 5.10.1, the lowest release that the `hf` extra allows, and 5.20.2 and 5.24.1. A release that renames one of those methods or changes its signature breaks `attach`.
