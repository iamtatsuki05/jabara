# ImageNet training with PyTorch Lightning

English / [日本語](README_JA.md)

[`imagenet.py`](imagenet.py) is the official PyTorch Lightning ImageNet example (a `torchvision` model in a `LightningModule`, SGD with momentum, `LightningCLI`) with Jabara added in [fenced blocks](../README.md). With `--jabara`, every checkpoint the `Trainer` writes is a Jabara archive, and `fit --ckpt_path` reads one. Without `--jabara`, it trains and writes the same checkpoint as upstream. Two outputs differ: `--help` lists `--jabara`, and `config.yaml` gains `jabara: false`, which upstream's script rejects when you load that file.

A Lightning script needs only `plugins=[JabaraCheckpointIO()]` on the `Trainer`. Most of the other block code works around `LightningCLI`, which opens `--ckpt_path` itself (block 3). A script that builds its own `Trainer` needs none of it.

## Source

- Repository: [Lightning-AI/pytorch-lightning](https://github.com/Lightning-AI/pytorch-lightning)
- Path: `examples/pytorch/domain_templates/imagenet.py`
- Tag: `2.6.6`, the release of the `lightning` package that `uv.lock` pins
- Commit: [`771017e4f39b314b49abd4a1d65905c74268d248`](https://github.com/Lightning-AI/pytorch-lightning/blob/771017e4f39b314b49abd4a1d65905c74268d248/examples/pytorch/domain_templates/imagenet.py)
- SHA-256 of the upstream file: `a7892e5f7fbc0b21d1a6512a899639d69b82037bb0ecc6acfe4366e4700efcd7`
- License: Apache License 2.0. [`LICENSE`](LICENSE) is the repository's `LICENSE` at that commit, where the repository has no `NOTICE` file. The upstream license header stays at the top of the file. See also [`../THIRD_PARTY.md`](../THIRD_PARTY.md).

## Jabara blocks

1. Line 14: a notice that this copy is modified, which Apache License 2.0 section 4(b) requires.
2. Line 57: `import inspect`, `CheckpointIO` from `lightning.pytorch.plugins.io`, `from jabara.lightning import JabaraCheckpointIO`, and `from jabara.torch import load_state`.
3. Line 186: `JabaraCLI`, a `LightningCLI` subclass with these methods:
   - `add_arguments_to_parser` defines `--jabara`.
   - `instantiate_trainer`, with `--jabara`, appends `JabaraCheckpointIO()` to the plugins from `--trainer.plugins` and passes them to the `Trainer`. A `Trainer` takes one `CheckpointIO`, so the method stops with a message if one of those plugins is already a `CheckpointIO`.
   - `_parse_ckpt_path` overrides a private `LightningCLI` method. In Lightning 2.5.5 to 2.6.6, the range this block was written and tested for (`uv.lock` pins 2.6.6), `LightningCLI.__init__` calls it for `fit`, `validate`, `test`, and `predict`, and it reads the checkpoint's hyperparameters from `--ckpt_path` with `torch.load`, which cannot open an archive. With `--jabara`, the override reads the archive with `load_state` instead. If the archive holds `hyper_parameters`, the script stops before training and says to pass them on the command line or in the config, or to resume from a plain checkpoint without `--jabara`. Ignoring them would let the command line override values that a plain resume restores. This model calls no `save_hyperparameters`, so its archives hold none (the test asserts it), and the resume proceeds. Without `--jabara`, the override runs upstream's code.
   - `_check_ckpt_path_hook` stops with a message when `--jabara` is set and Lightning has no `_parse_ckpt_path(self)`. Before 2.5.5, `LightningCLI` never opens `--ckpt_path`, so the override would not run, and a later version may change the method.
4. Line 235: `LightningCLI(` becomes `JabaraCLI(`.

## Run

Run from the repository root after `uv sync --group integrations`. `DIR` is an ImageNet-style folder (`DIR/train/<class>/*.JPEG` and `DIR/val/<class>/*.JPEG`). Without a logger, the script writes `config.yaml` and `checkpoints/` into the current directory, so give each run its own directory. The script seeds with 42. Upstream's default accelerator, `auto`, picks a GPU, so `--trainer.accelerator cpu` keeps the run on the CPU. `--model.batch_size 8 --model.workers 0` keeps the run small.

Without Jabara:

```bash
ROOT=$(pwd)
mkdir -p data/outputs/integrations/pytorch_lightning/plain
cd data/outputs/integrations/pytorch_lightning/plain
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_lightning/imagenet.py" fit \
	--model.data_path DIR --model.batch_size 8 --model.workers 0 \
	--trainer.accelerator cpu --trainer.max_epochs 2
```

With Jabara, add `--jabara`:

```bash
ROOT=$(pwd)
mkdir -p data/outputs/integrations/pytorch_lightning/jabara
cd data/outputs/integrations/pytorch_lightning/jabara
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_lightning/imagenet.py" fit \
	--model.data_path DIR --model.batch_size 8 --model.workers 0 \
	--trainer.accelerator cpu --trainer.max_epochs 2 --jabara
```

To resume, run in a new directory with `--jabara` and the archive. `CHECKPOINT` is a file name in `jabara/checkpoints/`, such as `epoch=0-step=2` in the output below. `--trainer.max_epochs` is the total, and the resumed run trains the epochs after the one in the file name.

```bash
mkdir -p "$ROOT/data/outputs/integrations/pytorch_lightning/resumed"
cd "$ROOT/data/outputs/integrations/pytorch_lightning/resumed"
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_lightning/imagenet.py" fit \
	--model.data_path DIR --model.batch_size 8 --model.workers 0 \
	--trainer.accelerator cpu --trainer.max_epochs 3 --jabara \
	--ckpt_path ../jabara/checkpoints/CHECKPOINT.ckpt
```

The log shows `Restored all states from the checkpoint at ../jabara/checkpoints/CHECKPOINT.ckpt`. Pass `--jabara` whenever you resume from an archive. Without it, Lightning's `torch.load` rejects the file.

On a folder that is not ImageNet, with 2 classes and 8 random 64 by 64 JPEG images per class in `train` and 4 in `val`, these commands wrote the following files. The first two ran with `--trainer.max_epochs 2`.

```text
plain/checkpoints/epoch=0-step=2.ckpt     93615373 bytes
jabara/checkpoints/epoch=0-step=2.ckpt    79855541 bytes
resumed/checkpoints/epoch=1-step=4.ckpt   79845828 bytes
```

In the `resumed` directory, where the commands above leave you, `uv run --project "$ROOT" jabara ls ../jabara/checkpoints/epoch=0-step=2.ckpt` lists the tensors of a checkpoint with their roles, codecs, and sizes.

## Output

Both runs write `config.yaml` and `checkpoints/<name>.ckpt`, with names that Lightning chooses. With `--jabara`, the `.ckpt` files are archives that `torch.load` cannot read. `jabara ls`, `jabara verify`, and `JabaraCheckpointIO` read them. `config.yaml` records `jabara: true`.

`ModelCheckpoint(monitor="val_acc1", mode="max")` keeps only the best epoch's file and removes the file it replaces through `remove_checkpoint`. In the test, both runs leave only `epoch=1-step=4.ckpt`. With a second `ModelCheckpoint` that sets `save_last` (`--trainer.callbacks+=ModelCheckpoint --trainer.callbacks.save_last=link`, or `true`), `last.ckpt` is an archive, and a symbolic link or a copy as upstream makes it. The test checks both values.

The archive holds the checkpoint dictionary that Lightning passed to the plugin: `epoch`, `global_step`, `pytorch-lightning_version`, `state_dict`, `loops`, `callbacks`, `optimizer_states`, and `lr_schedulers`. For `resnet18`, `jabara ls` shows 188 tensors. The 122 under `state_dict` (weights, `BatchNorm` buffers, `num_batches_tracked`) are `weight`. The 62 SGD momentum buffers under `optimizer_states/0/state/<n>/momentum_buffer` are `momentum`. The four that `ModelCheckpoint` keeps in its state (`best_model_score`, `current_score`, `kth_value`, and the score in `best_k_models`) are `other`. The scheduler, the loop counters, and the other values are JSON values in the archive's skeleton.

The sizes above come from running the script directly with a randomly initialised `resnet18`. On its in-memory data (see Tests), the test gave 93,615,373 bytes plain and 79,800,010 bytes as an archive for `epoch=1-step=4.ckpt`. No run used ImageNet itself, a large download. These numbers say nothing about other models, data, or training stages.

## What a resume restores

Lightning restores the model weights, the optimizer and scheduler state, the loop progress (`epoch`, `global_step`), and the callback state from the checkpoint file. With the plugin, that file is the archive, and `load_checkpoint` returns the saved dictionary, tensors bit for bit. The test resumes from a plain checkpoint and from a Jabara checkpoint of the same epoch, in separate directories. It asserts that both runs end with checkpoints equal in each of these parts, in dtype, shape, and every bit, apart from the absolute path of the run's directory that `ModelCheckpoint` stores.

The checkpoint holds no random state. A resumed script seeds again, so the epochs after the resume repeat the shuffle, random crops, and flips of the first epochs. A resumed run therefore does not equal a run that never stopped, with or without Jabara. On the test data, one check found different final weights for a resumed run and an uninterrupted 3-epoch run. The test does not assert it.

## Refused

`JabaraCheckpointIO` reads and writes local files only, so a checkpoint directory that is not local fails at the first save. With `--trainer.callbacks+=ModelCheckpoint --trainer.callbacks.dirpath=memory://checkpoints` and `--jabara`, the run writes no checkpoint and stops with:

```text
memory://checkpoints/epoch=0-step=2.ckpt: JabaraCheckpointIO reads and writes local files only; pass a plain path
```

The plugin has no `allow_lossy`, so no checkpoint is lossy. The test runs one process on one device, `--trainer.devices 1` (upstream's default) on the CPU. No multi-device run has been tried.

## Tests

`tests/integrations/test_pytorch_lightning.py` runs the script on the CPU with `resnet18`, a batch size of 8, and 2 or 3 epochs. It starts the script through `tests/integrations/run_lightning_small.py`, which swaps upstream's `torchvision.datasets.ImageFolder` for `FakeData` with 16 training images, 8 validation images, 2 classes, and 64 by 64 pixels, then runs `imagenet.py` unchanged as `__main__`. `FakeData` derives every image from its index, so every run sees the same data, and no test needs the network. One more run executes upstream's file, as `check_upstream.py` restores it from the script, and shows that the script without `--jabara` ends with the same checkpoint. The test file takes about 40 seconds.
