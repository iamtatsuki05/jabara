# Use Jabara with PyTorch Lightning

This guide shows how to store the checkpoints of a Lightning `Trainer` as Jabara archives and how to resume from one. It assumes that you have a Lightning script and have installed Jabara with the `lightning` extra (see {doc}`../getting-started/installation`).

The examples fit a tiny model on CPU. Save this file as `tiny_lightning.py` (`docs/_snippets/tiny_lightning.py` in the clone). The examples import it. Your own `LightningModule` and `Trainer` replace it.

```{literalinclude} ../_snippets/tiny_lightning.py
:language: python
```

The official Lightning `imagenet.py` example shows the same plugin in a real script, with a `--jabara` flag. See [`scripts/integrations/pytorch_lightning`](https://github.com/iamtatsuki05/jabara/blob/main/scripts/integrations/pytorch_lightning/README.md) in the clone for its commands and the exact lines that it adds.

## Pass the plugin to the Trainer

`JabaraCheckpointIO` is a Lightning `CheckpointIO`. Pass it in `plugins`. Every checkpoint file that Lightning writes, at the path that Lightning chooses, is then a Jabara archive. In this example `ModelCheckpoint` writes one per epoch:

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

The files keep the `.ckpt` names that Lightning gives them. They are Jabara archives, not files for `torch.load`. `JabaraCheckpointIO` reads them, and `jabara ls`, `jabara verify`, and `jabara.container.Archive` open them like any other archive. The section "What reads an archive" below says which Lightning calls cannot.

The constructor takes `threads` (below 1 raises `ValueError`) and `assign`, an assigner (see {doc}`choose-codecs`). The plugin never writes a lossy tensor. It has no `allow_lossy`, and an assigner that picks a lossy codec makes the save fail with `LossyNotAllowedError`.

`jabara.lightning` imports torch and Lightning when you import it, so it needs the `lightning` extra even to be imported. This differs from the core modules, which never import torch.

## What is stored

The plugin saves the checkpoint dictionary that Lightning gives it, with the model weights, the optimizer state, the loop state, and the callback state. Each tensor is an archive entry with a role:

```{testcode}
from collections import Counter

from jabara.container import Archive

with Archive.open("checkpoints/epoch=1-step=8.ckpt") as archive:
    print(sorted(Counter(stat.meta.role for stat in archive.stats()).items()))
```

```{testoutput}
[('adam_m', 4), ('adam_v', 4), ('other', 1), ('step', 4), ('weight', 4)]
```

Tensors under `state_dict` have the role `weight`. The rest follow `OptimizerSchema`: the first and second moments of AdamW are `adam_m` and `adam_v`, and a tensor with an unknown name is `other`. Here the `other` tensor is the `kth_value` that `ModelCheckpoint` keeps. The tensors keep their dtype, shape, and bits.

Every value that is not a tensor must be a plain JSON value, or a dict, list, or tuple of them. Any other value makes the save raise `UnsupportedStateError` and names the place in the checkpoint. The plugin never uses pickle. `storage_options` is not supported, and `save_checkpoint` raises `TypeError` if you pass it.

## Resume

Pass the path to `fit`, as you do without the plugin. Use a `Trainer` with the plugin, because only the plugin reads the archive:

```{testcode}
resumed = make_trainer(JabaraCheckpointIO(), max_epochs=3)
resumed.fit(Regressor(), make_loader(), ckpt_path="checkpoints/epoch=1-step=8.ckpt")
print(resumed.current_epoch, resumed.global_step)
```

```{testoutput}
3 12
```

`load_checkpoint` returns the dictionary that was saved, with every tensor bit for bit. `map_location` can be `None`, a string, or a `torch.device`. A dict or a callable, which `TorchCheckpointIO` accepts, raises `ValueError`. `weights_only` is ignored, because the plugin never unpickles.

## What reads an archive

The plugin reads an archive, so the calls that go through it work: `Trainer.fit`, `validate`, `test`, and `predict` with `ckpt_path`, on a `Trainer` that has the plugin. Two Lightning calls open the file with `torch.load` themselves and do not ask the plugin, so they cannot read an archive:

- `LightningModule.load_from_checkpoint(path)`.
- `LightningCLI` with `--ckpt_path` for any subcommand, in Lightning 2.5.5 and later. It reads the checkpoint's hyperparameters to merge them into the model configuration. Earlier versions do not read the file.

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

To load a module for inference, read the archive with `load_state` and load the weights. `state_dict` is the model's `state_dict`, bit for bit:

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

`load_from_checkpoint` builds the model from the hyperparameters in the file, and it accepts a file object. To use it, save the dictionary that `load_state` returns to an in-memory buffer:

```{testcode}
import io

buffer = io.BytesIO()
torch.save(state, buffer)
buffer.seek(0)
model = Regressor.load_from_checkpoint(buffer)
```

To get a plain checkpoint that every Lightning call reads, restore the archive. `decompress_file` and `jabara decompress` accept only a path that ends in `.jbr`, so copy the archive to such a name first. The restored file is named without `.jbr`, and `LightningCLI` reads it too:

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

The plugin reads and writes local files. A path with a URL scheme (`s3://`, `gs://`, `memory://`, and `file://`) raises `ValueError` before anything is touched. Write `file://` paths as plain paths. A `Trainer` whose `default_root_dir` or `ModelCheckpoint(dirpath=...)` is remote therefore fails at its first save.

```{testcode}
try:
    JabaraCheckpointIO().save_checkpoint({}, "s3://bucket/last.ckpt")
except ValueError as error:
    print(error)
```

```{testoutput}
s3://bucket/last.ckpt: JabaraCheckpointIO reads and writes local files only; pass a plain path
```
