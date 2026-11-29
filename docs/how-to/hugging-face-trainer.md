# Use Jabara with the Hugging Face Trainer

This guide shows how to compress every checkpoint that a Hugging Face `Trainer` saves and how to resume from one. It assumes that you have a training script and have installed Jabara with the `hf` extra (see {doc}`../getting-started/installation`). Jabara supports single-process training.

The examples train a tiny, randomly initialised GPT-2 on CPU, so each one runs in seconds. Save this file as `tiny_trainer.py` (`docs/_snippets/tiny_trainer.py` in the clone). The examples import it. Your own script builds its `TrainingArguments` and `Trainer` as it does today.

```{literalinclude} ../_snippets/tiny_trainer.py
:language: python
```

The official `run_clm.py` example shows the same calls in a real script, with a `--jabara` flag. See [`scripts/integrations/transformers`](https://github.com/iamtatsuki05/jabara/blob/main/scripts/integrations/transformers/README.md) in the clone for its commands and the exact lines that it adds.

## Compress every checkpoint

Check the arguments, build the `Trainer`, and attach Jabara to it before you train:

```{testcode}
import jabara.hf
from tiny_trainer import make_arguments, make_trainer

args = make_arguments()
jabara.hf.check_arguments(args)
trainer = make_trainer(args)
jabara.hf.attach(trainer)
trainer.train()
```

`attach` changes this `Trainer` instance only. Each save writes the usual checkpoint first, including the `Trainer`'s own rotation of old checkpoints. Then Jabara replaces the model files (`*.safetensors`) and `optimizer.pt` with verified archives. The save returns after the archives are written, so a checkpoint is never half compressed while training goes on. See {doc}`../explanation/synchronous-save`.

`attach` takes `threads`, `assign`, and `allow_lossy`. `threads` sets the pool that codes the chunks of a file's tensors. `assign` is an assigner (see {doc}`choose-codecs`). `allow_lossy=True` is the opt-in that a lossy assigner needs (see {doc}`lossy`).

### Call `check_arguments` before you build the Trainer

`Trainer(...)` creates the Hub repository when `push_to_hub` is set, before `attach` can refuse the configuration. `jabara.hf.check_arguments(args)` refuses it from the `TrainingArguments` alone, so nothing is created. Pass it the same `threads` that you pass to `attach`. `attach` runs the same checks again. DeepSpeed and FSDP can be refused only by `attach`, because only the built `Trainer` reports them.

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

The weights and the optimizer state are archives. Every other file stays as the `Trainer` wrote it: `trainer_state.json`, `scheduler.pt`, `rng_state.pth`, and the configuration files. Run `jabara ls` or `jabara verify` on the directory to inspect the archives.

Jabara sets the directory's modification time back after it adds or removes files. The `Trainer` sorts checkpoints by that time when it rotates them, so Jabara never changes which checkpoint looks newest.

## Resume

Attach Jabara to the `Trainer` that resumes, as you did for the first run:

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

The `Trainer` opens `model.safetensors` and `optimizer.pt` by name. Before each load, the attached `Trainer` restores those two files next to their archives, runs the original loader, and deletes the files it restored. The archives are never touched, and the directory is as you left it.

The resume prints `There were missing keys in the checkpoint model loaded: ['lm_head.weight']`. The model ties `lm_head.weight` to the embeddings, so no weights are lost, and a `Trainer` without Jabara prints the same line.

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

`load_best_model_at_end` needs no extra step. The attached `Trainer` restores the weights of `state.best_model_checkpoint` from its archive before it loads them.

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

An `Exception`, `KeyboardInterrupt`, or `SystemExit` during a save leaves each model file and `optimizer.pt` in one of three forms. Every archive on disk is complete and verified, and no temporary file is left behind.

- **The original alone.** The interrupt came while the archives were written. Jabara removed the archives that this save had written, so the plain `Trainer` can load the directory.
- **The original beside its archive.** All archives were written and verified, and the interrupt came while the originals were deleted. The archive encodes the original that the `Trainer` saved.
- **The archive alone.** The deletion finished for this file. The plain `Trainer` cannot load the directory. It needs Jabara.

An older save into the same directory can also leave an archive beside an original. That archive may not encode the original, and nothing on disk tells the two cases apart.

A resume with Jabara attached reads each of these states as the `Trainer` saved it: the original where there is one, the archive otherwise. It leaves the directory as it found it, also when the resume itself is interrupted. It never deletes an original that sits beside an archive.

To recover, treat the original as the file that the `Trainer` saved, and choose what the directory should look like:

- To keep the directory compressed, remove the archive that sits beside an original and compress again. This also replaces a stale archive from an older save.
- To make the directory loadable without Jabara, remove the archives that sit beside originals, then restore the archives that stand alone with `jabara decompress` on the directory.
- To let the `Trainer` do it, save the same step again. The save overwrites the originals and ends with the checkpoint compressed.

This example creates the second state by restoring `optimizer.pt` next to its archive, then compresses the directory again:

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

A hard crash, such as a power loss or `SIGKILL`, runs no cleanup. It can leave a `*.tmp` file, which you can delete, and archives beside every original. A resume uses the originals. A crash during a resume can leave a restored original beside its archive. That file is complete, and a later resume uses it.

While a directory holds an original beside its archive, `jabara decompress` refuses the directory, and `jabara compress` refuses it too. Remove one file of the pair first.

## Refused configurations

`check_arguments` and `attach` raise `ValueError` for these settings. The messages are:

```{testcode}
from unittest import mock

from transformers import TrainingArguments


def refusal(args, **kwargs):
    try:
        jabara.hf.check_arguments(args, **kwargs)
    except ValueError as error:
        print(error)


refusal(make_arguments("o"), threads=0)
refusal(make_arguments("o", push_to_hub=True, hub_strategy="checkpoint"))
with mock.patch.object(TrainingArguments, "world_size", new_callable=mock.PropertyMock, return_value=2):
    refusal(make_arguments("o"))  # a stand-in for a launch with two processes
```

```{testoutput}
threads must be at least 1, got 0
hub_strategy='checkpoint' uploads checkpoint folders in the background, which would race with compression; use 'every_save' or 'end'
jabara.hf supports single-process training only
```

`hub_strategy='all_checkpoints'` is refused the same way. `attach` also refuses DeepSpeed and FSDP, with `jabara.hf does not support DeepSpeed: it saves and loads sharded checkpoints itself` and `jabara.hf does not support FSDP: it saves and loads sharded checkpoints itself`. Both engines save sharded state in their own layouts and load it through their own code, which the loaders that `attach` wraps never reach. Every refusal comes before `attach` changes anything.

## Stop compressing

`jabara.hf.detach(trainer)` puts back the methods that `attach` replaced. Later saves are plain. Checkpoints that are already compressed stay compressed, and resuming from them needs Jabara attached.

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

`detach` raises `RuntimeError` and changes nothing if you replaced one of the four patched methods after `attach`. Calling `attach` again on the same `Trainer` replaces the earlier settings.

## Compatibility

`jabara.hf` patches four private methods of `Trainer` that transformers does not keep stable, and relies on the checkpoint file names `model*.safetensors` and `optimizer.pt`. The tests cover transformers 5.20.2 and 5.24.1. A release that renames or re-signs one of those methods breaks `attach`.
