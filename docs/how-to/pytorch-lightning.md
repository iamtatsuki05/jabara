# Use Jabara with PyTorch Lightning

With `JabaraCheckpointIO`, a Lightning `Trainer` stores its checkpoints as Jabara archives and resumes from them. Install Jabara with the `lightning` extra (see {doc}`../getting-started/installation`).

The examples fit a tiny model on CPU. Save this file as `tiny_lightning.py` (`docs/_snippets/tiny_lightning.py` in the clone), because the examples import it. Your own `LightningModule` and `Trainer` take its place.

```{literalinclude} ../_snippets/tiny_lightning.py
:language: python
```

[`scripts/integrations/pytorch_lightning`](https://github.com/iamtatsuki05/jabara/blob/main/scripts/integrations/pytorch_lightning/README.md) adds the same plugin to the official Lightning `imagenet.py` example behind a `--jabara` flag, with the commands to run it and the lines that it adds.

## Pass the plugin to the Trainer

`JabaraCheckpointIO` is a Lightning `CheckpointIO`. Pass it in `plugins`, and every checkpoint file that Lightning writes is a Jabara archive, at the path that Lightning chooses. Here `ModelCheckpoint` writes one per epoch:

```{testcode}
import os

from jabara.lightning import JabaraCheckpointIO
from tiny_lightning import Regressor, make_loader, make_trainer

trainer = make_trainer(JabaraCheckpointIO())
trainer.fit(Regressor(), make_loader())
print(sorted(os.listdir("checkpoints")))
```

```{testoutput}
['epoch=0-step=4.ckpt', 'epoch=1-step=8.ckpt']
```

The files keep their `.ckpt` names, but they are Jabara archives, not files for `torch.load`. `JabaraCheckpointIO` reads them, and `jabara ls`, `jabara verify`, and `jabara.container.Archive` open them like any other archive. Two Lightning calls cannot read them (see "What reads an archive" below).

The constructor takes `threads` and `assign`, an assigner (see {doc}`choose-codecs`). `threads` below 1 raises `ValueError`. The plugin has no `allow_lossy` and never writes a lossy tensor, so an assigner that picks a lossy codec makes the save fail with `LossyNotAllowedError`. It writes full archives only: `JabaraCheckpointIO(delta="first")` raises `ValueError`. `ModelCheckpoint` rewrites `last.ckpt` in place and removes the checkpoints it ranks worst, in any order, so a base could not be kept safely. To store deltas, use the {doc}`hugging-face-trainer` adapter, or run `jabara compress --recursive --delta first` on a directory of checkpoints.

Importing `jabara.lightning` imports torch and Lightning, so even the import needs the `lightning` extra. The core modules never import torch.

## What is stored

The plugin saves the checkpoint dictionary that Lightning passes to it: the model weights, the optimizer state, the loop state, and the callback state. Each tensor becomes an archive entry with a role:

```{testcode}
from collections import Counter

from jabara.container import Archive

with Archive.open("checkpoints/epoch=1-step=8.ckpt") as archive:
    print(sorted(Counter(stat.meta.role for stat in archive.stats()).items()))
```

```{testoutput}
[('adam_m', 4), ('adam_v', 4), ('other', 1), ('step', 4), ('weight', 4)]
```

Tensors under `state_dict` have the role `weight`. The rest follow `OptimizerSchema`: the first and second moments of AdamW are `adam_m` and `adam_v`, and a tensor with an unknown name is `other`. Here the `other` tensor is the `kth_value` that `ModelCheckpoint` keeps. Every tensor keeps its dtype, shape, and bits.

Every value that is not a tensor must be a plain JSON value, or a dict, list, or tuple of them. Any other value makes the save raise `UnsupportedStateError`, which names the place in the checkpoint. An archive that the plugin writes holds no pickle. It does not support `storage_options`, and `save_checkpoint` raises `TypeError` if you pass it.

## Resume

Pass the path to `fit` as usual, on a `Trainer` with the plugin, because only the plugin reads the archive:

```{testcode}
resumed = make_trainer(JabaraCheckpointIO(), max_epochs=3)
resumed.fit(Regressor(), make_loader(), ckpt_path="checkpoints/epoch=1-step=8.ckpt")
print(resumed.current_epoch, resumed.global_step)
```

```{testoutput}
3 12
```

`load_checkpoint` returns the saved dictionary with every tensor bit for bit. `map_location` can be `None`, a string, or a `torch.device`. A dict or a callable, which `TorchCheckpointIO` accepts, raises `ValueError`. The plugin ignores `weights_only`: an archive that the plugin wrote holds no pickle, and the archive of a torch file is always read with `weights_only=True`.

## What reads an archive

On a `Trainer` with the plugin, `Trainer.fit`, `validate`, `test`, and `predict` with `ckpt_path` read an archive, because they go through the plugin. Two Lightning calls open the file with `torch.load` themselves, so they cannot read an archive:

- `LightningModule.load_from_checkpoint(path)`.
- `LightningCLI` with `--ckpt_path` for any subcommand, in Lightning 2.5.5 and later. It reads the hyperparameters of the checkpoint to merge them into the model configuration. Earlier versions do not read the file.

Both raise `UnpicklingError`:

```{testcode}
try:
    Regressor.load_from_checkpoint("checkpoints/epoch=1-step=8.ckpt")
except Exception as error:
    print(type(error).__name__)
```

```{testoutput}
UnpicklingError
```

To load a module for inference, read the archive with `load_state` and load its `state_dict`, which equals the model's `state_dict` bit for bit:

```{testcode}
import torch

from jabara.torch import load_state

state = load_state("checkpoints/epoch=1-step=8.ckpt")
model = Regressor()
model.load_state_dict(state["state_dict"])
print(all(torch.equal(a, b) for a, b in zip(model.parameters(), trainer.lightning_module.parameters())))
```

```{testoutput}
True
```

`load_from_checkpoint` builds the model from the hyperparameters in the file and accepts a file object. To use it, save the dictionary from `load_state` to an in-memory buffer:

```{testcode}
import io

buffer = io.BytesIO()
torch.save(state, buffer)
buffer.seek(0)
model = Regressor.load_from_checkpoint(buffer)
```

To get a plain checkpoint that every Lightning call reads, restore the archive. `decompress_file` and `jabara decompress` accept only a path that ends in `.jbr`, so first copy the archive to such a name. The restored file has no `.jbr`, and `LightningCLI` reads it too:

```{testcode}
import shutil

from jabara.files import decompress_file

shutil.copy("checkpoints/epoch=1-step=8.ckpt", "restored.ckpt.jbr")
restored = decompress_file("restored.ckpt.jbr")
model = Regressor.load_from_checkpoint(restored)
print(restored)
```

```{testoutput}
restored.ckpt
```

## Local paths only

The plugin reads and writes local files only. A path with a URL scheme (`s3://`, `gs://`, `memory://`, and `file://`) raises `ValueError` before anything is touched. Write a `file://` path as a plain path. A `Trainer` whose `default_root_dir` or `ModelCheckpoint(dirpath=...)` is remote fails at its first save.

```{testcode}
try:
    JabaraCheckpointIO().save_checkpoint({}, "s3://bucket/last.ckpt")
except ValueError as error:
    print(error)
```

```{testoutput}
s3://bucket/last.ckpt: JabaraCheckpointIO reads and writes local files only; pass a plain path
```

A checkpoint path that is a symbolic link, or a file with more than one hard link, is replaced as `TorchCheckpointIO` replaces it: the plugin writes a new archive and renames it over the path, so the name becomes a regular file and the file that the link reached keeps its data. Loading reads through a link.

## Strategies

The plugin compresses a checkpoint only when the `Trainer`'s strategy hands the checkpoint to it. In Lightning 2.6 this depends on the strategy:

- **One device, and DDP with any number of processes: covered.** With `strategy="ddp"`, only the process of global rank 0 saves and removes checkpoints, so no two processes write or delete the same archive. With `strategy="ddp_spawn"`, `"ddp_fork"`, or `"ddp_notebook"`, the process that starts the workers, which has no rank, also reads and removes a temporary file through the plugin: the file in which a worker hands the trained weights back at the end of `fit`. On resume with `ckpt_path`, every process reads the archive, so it must be on a file system that every process can read, as with `TorchCheckpointIO`. A DDP run with two processes on CPU that resumes from an archive ends with the same parameters as a run that never stopped.
- **DeepSpeed, `FSDPStrategy(state_dict_type="sharded")`, and `ModelParallelStrategy()`: not compressed.** These strategies save each checkpoint as a directory with their own code, without the plugin, so the files in it are not archives. `ModelParallelStrategy` does this with its default `save_distributed_checkpoint=True`.
- **`FSDPStrategy(state_dict_type="full")` and `ModelParallelStrategy(save_distributed_checkpoint=False)`: saved, but resume fails.** `state_dict_type="full"` is the default of `FSDPStrategy`, so this includes `strategy="fsdp"`. These strategies save one file through the plugin, so the file is an archive. They read it back themselves, not through the plugin (`FSDPStrategy` with Lightning's lazy loader, `ModelParallelStrategy` with `torch.load`), so `fit` with `ckpt_path` on such an archive raises an error. Restore the archive first, as in "What reads an archive", and resume from the restored file.

Lightning does not tell the plugin which strategy runs, so the plugin cannot refuse a strategy before training, and it does not see a checkpoint that a strategy writes itself. It can tell only when `ModelCheckpoint` removes such a directory, for example to keep `save_top_k` checkpoints. Then the plugin deletes the directory, as `TorchCheckpointIO` does, and warns once per process:

```text
JabaraCheckpointIO removed a checkpoint directory, as Lightning's TorchCheckpointIO does. The training strategy saved it with its own code, not through the plugin, so its checkpoints are not compressed. See 'Strategies' in Jabara's PyTorch Lightning guide
```

A run that never removes a checkpoint gets no warning. Check the strategy before you rely on the plugin.
