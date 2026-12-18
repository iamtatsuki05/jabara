# PyTorch Lightning

`JabaraCheckpointIO` saves PyTorch Lightning checkpoints as Jabara archives. Add it to your `Trainer` to save and resume training.

Install Jabara with the `lightning` extra before running these examples (see {doc}`../getting-started/installation`).

The examples fit a small model on CPU. Save the following file as `tiny_lightning.py` (`docs/_snippets/tiny_lightning.py` in the repository clone) so the examples can import it. In your own code, use your own `LightningModule` and `Trainer`.

```{literalinclude} ../_snippets/tiny_lightning.py
:language: python
```

For a full training script, see [`scripts/integrations/pytorch_lightning`](https://github.com/iamtatsuki05/jabara/blob/main/scripts/integrations/pytorch_lightning/README.md). It adds the same plugin to the official Lightning `imagenet.py` example behind a `--jabara` flag and shows the exact commands and code changes.

## Pass the plugin to the Trainer

`JabaraCheckpointIO` implements Lightning's `CheckpointIO` interface. Pass it in `plugins`. Checkpoints written through the plugin become Jabara archives at the paths Lightning selects. In this example, `ModelCheckpoint` writes one checkpoint per epoch:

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

The files keep their `.ckpt` extension, but their format is a Jabara archive rather than a file readable by `torch.load`. `JabaraCheckpointIO` loads them, and `jabara ls`, `jabara verify`, and `jabara.container.Archive` open them like any other Jabara archive. Two Lightning APIs cannot read them directly (see "What reads an archive" below).

The `JabaraCheckpointIO` constructor accepts `threads` and `assign` (an assigner; see {doc}`choose-codecs`). Passing `threads` below 1 raises `ValueError`.

### Lossless and full archives

The plugin has no `allow_lossy` option and never writes lossy tensors. If your assigner chooses a lossy codec, saving fails with `LossyNotAllowedError`. The plugin also writes full archives only, so `JabaraCheckpointIO(delta="first")` raises `ValueError`. Because `ModelCheckpoint` overwrites `last.ckpt` in place and deletes lower-ranked checkpoints in arbitrary order, a delta base cannot be preserved safely. If you need delta checkpoints, use the {doc}`hugging-face-trainer` adapter or run `jabara compress --recursive --delta first` on a directory of checkpoints.

Importing `jabara.lightning` imports PyTorch and Lightning, so the `lightning` extra is required even to import the module. Jabara's core modules never import PyTorch.

## What is stored

The plugin saves the checkpoint dictionary that Lightning hands to it, including model weights, optimizer state, loop state, and callback state. Each tensor becomes an archive entry tagged with a role:

```{testcode}
from collections import Counter

from jabara.container import Archive

with Archive.open("checkpoints/epoch=1-step=8.ckpt") as archive:
    print(sorted(Counter(stat.meta.role for stat in archive.stats()).items()))
```

```{testoutput}
[('adam_m', 4), ('adam_v', 4), ('other', 1), ('step', 4), ('weight', 4)]
```

Tensors under `state_dict` receive the role `weight`. All other tensors follow `OptimizerSchema`, which labels AdamW first and second moments as `adam_m` and `adam_v` and gives unrecognized tensor names the role `other`. In this example, the `other` tensor is `kth_value` from `ModelCheckpoint`. Every tensor preserves its dtype, shape, and exact bits.

Every non-tensor value must be a plain JSON value or a dict, list, or tuple of JSON values. Any other value causes saving to raise `UnsupportedStateError`, identifying its path in the checkpoint. Archives written by this plugin contain no pickle data. `storage_options` is not supported, and passing it to `save_checkpoint` raises `TypeError`.

## Resume

Pass `ckpt_path` to `fit` as usual on a `Trainer` configured with `JabaraCheckpointIO`. Only a `Trainer` using the plugin can read these archives:

```{testcode}
resumed = make_trainer(JabaraCheckpointIO(), max_epochs=3)
resumed.fit(Regressor(), make_loader(), ckpt_path="checkpoints/epoch=1-step=8.ckpt")
print(resumed.current_epoch, resumed.global_step)
```

```{testoutput}
3 12
```

`load_checkpoint` returns the saved dictionary with every tensor bit for bit identical. `map_location` accepts `None`, a device string, or a `torch.device`. Passing a dict or callable (which `TorchCheckpointIO` accepts) raises `ValueError`. The plugin ignores `weights_only`. Archives written by this plugin hold no pickle data. Archives compressed from torch files are always loaded with `weights_only=True`.

## What reads an archive

On a `Trainer` with `JabaraCheckpointIO`, `Trainer.fit`, `validate`, `test`, and `predict` can read archives through `ckpt_path` because they delegate to the plugin. Two Lightning entry points bypass the plugin and call `torch.load` directly, so they cannot read archives:

- `LightningModule.load_from_checkpoint(path)`.
- `LightningCLI` with `--ckpt_path` on any subcommand in Lightning 2.5.5 and later. It reads the checkpoint file directly to merge stored hyperparameters into the model configuration. Earlier Lightning versions do not read the file.

Both entry points raise `UnpicklingError` on an archive:

```{testcode}
try:
    Regressor.load_from_checkpoint("checkpoints/epoch=1-step=8.ckpt")
except Exception as error:
    print(type(error).__name__)
```

```{testoutput}
UnpicklingError
```



### Load weights for inference

To load a module for inference, read the archive with `load_state` and pass its `state_dict` to `load_state_dict`. The loaded weights match the original model's `state_dict` bit for bit:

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



### Reconstruct from hyperparameters

If you need `load_from_checkpoint` to reconstruct the model from stored hyperparameters, save the dictionary returned by `load_state` into an in-memory buffer and pass that file-like object:

```{testcode}
import io

buffer = io.BytesIO()
torch.save(state, buffer)
buffer.seek(0)
model = Regressor.load_from_checkpoint(buffer)
```



### Restore a regular checkpoint file

If you need a plain checkpoint file on disk that every Lightning call (including `LightningCLI`) can read, restore the archive first. Because `decompress_file` and `jabara decompress` require a `.jbr` suffix, copy the archive to a `.jbr` path before restoring. The restored file drops the `.jbr` suffix:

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

`JabaraCheckpointIO` reads and writes local files only. Passing a path with a URL scheme such as `s3://`, `gs://`, `memory://`, or `file://` raises `ValueError` before any file is touched. Write `file://` targets as plain local paths. If `default_root_dir` or `ModelCheckpoint(dirpath=...)` points to a remote URL, the `Trainer` fails on its first save.

```{testcode}
try:
    JabaraCheckpointIO().save_checkpoint({}, "s3://bucket/last.ckpt")
except ValueError as error:
    print(error)
```

```{testoutput}
s3://bucket/last.ckpt: JabaraCheckpointIO reads and writes local files only; pass a plain path
```

If the checkpoint path is a symbolic link or a file with multiple hard links, saving replaces that path with a new regular file. The plugin writes a new archive and renames it onto the target path, leaving the original linked target file untouched. Loading follows symbolic links normally.

## Strategies

`JabaraCheckpointIO` compresses a checkpoint only when the `Trainer`'s strategy delegates saving to the plugin. In Lightning 2.6, behavior depends on the strategy:

### Single device and DDP with any process count are supported

Under `strategy="ddp"`, only global rank 0 saves and removes checkpoints, so processes never collide on the same archive. Under `strategy="ddp_spawn"`, `"ddp_fork"`, or `"ddp_notebook"`, the unranked parent process that launches workers also reads and deletes the temporary file through which a worker returns trained weights at the end of `fit`. When resuming with `ckpt_path`, every process reads the archive, so place it on a file system readable by all processes, just as with `TorchCheckpointIO`. A two-process CPU DDP run that resumes from an archive finishes with the same parameters as an uninterrupted run.
### DeepSpeed, `FSDPStrategy(state_dict_type="sharded")`, and `ModelParallelStrategy()` are not compressed

These strategies save each checkpoint as a directory using their own code instead of the plugin, so the resulting files are not Jabara archives. `ModelParallelStrategy` uses this path under its default `save_distributed_checkpoint=True`.
### `FSDPStrategy(state_dict_type="full")` and `ModelParallelStrategy(save_distributed_checkpoint=False)` compress on save, but resume fails

Because `state_dict_type="full"` is the default for `FSDPStrategy`, this includes `strategy="fsdp"`. Both strategies save a single file through the plugin, producing an archive. When resuming, however, they bypass the plugin (`FSDPStrategy` uses Lightning's lazy loader and `ModelParallelStrategy` calls `torch.load`), so `fit` with `ckpt_path` raises an error. Restore the archive first using the steps in "What reads an archive" and resume from the restored file.

### Strategy warnings

Lightning does not tell the plugin which strategy is active. As a result, the plugin cannot reject unsupported strategies before training starts and never sees checkpoints written directly by a strategy. The plugin detects them only when `ModelCheckpoint` asks it to delete such a directory, for example to enforce `save_top_k`. When that happens, the plugin removes the directory just as `TorchCheckpointIO` does and emits a warning once per process:

```text
JabaraCheckpointIO removed a checkpoint directory, as Lightning's TorchCheckpointIO does. The training strategy saved it with its own code, not through the plugin, so its checkpoints are not compressed. See 'Strategies' in Jabara's PyTorch Lightning guide
```

If a run never removes a checkpoint, no warning appears. Verify your strategy before relying on the plugin.
