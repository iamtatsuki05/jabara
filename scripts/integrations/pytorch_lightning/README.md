# ImageNet training with PyTorch Lightning

English / [日本語](README_JA.md)

[`imagenet.py`](imagenet.py) is the official PyTorch Lightning ImageNet example (a `torchvision` model in a `LightningModule`, SGD with momentum, and `LightningCLI`) with Jabara added in [fenced blocks](../README.md). With `--jabara`, every checkpoint the `Trainer` writes is a Jabara archive, and `fit --ckpt_path` loads one. Without `--jabara`, the script trains and writes the same checkpoint as upstream. Two outputs differ: `--help` lists `--jabara`, and `config.yaml` includes `jabara: false`, which upstream's script rejects if you load that config file.

A Lightning script only needs `plugins=[JabaraCheckpointIO()]` on the `Trainer`. Most of the remaining block code works around `LightningCLI`, which opens `--ckpt_path` directly (block 3). A script that constructs its own `Trainer` needs none of that workaround.

## Source

- Repository: [Lightning-AI/pytorch-lightning](https://github.com/Lightning-AI/pytorch-lightning)
- Path: `examples/pytorch/domain_templates/imagenet.py`
- Tag: `2.6.6`, the `lightning` release pinned in `uv.lock`
- Commit: [`771017e4f39b314b49abd4a1d65905c74268d248`](https://github.com/Lightning-AI/pytorch-lightning/blob/771017e4f39b314b49abd4a1d65905c74268d248/examples/pytorch/domain_templates/imagenet.py)
- SHA-256 of the upstream file: `a7892e5f7fbc0b21d1a6512a899639d69b82037bb0ecc6acfe4366e4700efcd7`
- License: Apache License 2.0. [`LICENSE`](LICENSE) is the repository's `LICENSE` at that commit, where no `NOTICE` file exists. The upstream license header remains at the top of the file. See also [`../THIRD_PARTY.md`](../THIRD_PARTY.md).

## Jabara blocks

1. Line 14: modification notice required by Apache License 2.0 section 4(b).
2. Line 57: `import inspect`, `CheckpointIO` from `lightning.pytorch.plugins.io`, `from jabara.lightning import JabaraCheckpointIO`, and `from jabara.torch import load_state`.
3. Line 186: `JabaraCLI`, a `LightningCLI` subclass with four methods:
   - `add_arguments_to_parser` defines `--jabara`.
   - `instantiate_trainer` appends `JabaraCheckpointIO()` to the plugins from `--trainer.plugins` when `--jabara` is set and passes them to `Trainer`. Because `Trainer` accepts only one `CheckpointIO`, the method exits with an error if another `CheckpointIO` is already present.
   - `_parse_ckpt_path` overrides a private `LightningCLI` method. In Lightning 2.5.5 through 2.6.6, the range this block was written and tested against (`uv.lock` pins 2.6.6), `LightningCLI.__init__` calls this method for `fit`, `validate`, `test`, and `predict`. The upstream implementation reads hyperparameters from `--ckpt_path` with `torch.load`, which cannot open a Jabara archive. With `--jabara`, the override reads the archive with `load_state` instead. If the archive contains `hyper_parameters`, the script stops before training and tells you to pass them via CLI or config, or to resume from a plain checkpoint without `--jabara`. Ignoring them would let CLI defaults overwrite values that a plain resume restores. Because this model does not call `save_hyperparameters`, its archives contain none (verified by test) and resume proceeds. Without `--jabara`, the override delegates to upstream.
   - `_check_ckpt_path_hook` stops with an error when `--jabara` is set and Lightning lacks `_parse_ckpt_path(self)`. Before 2.5.5, `LightningCLI` did not open `--ckpt_path`, so the override would not run; a newer release could also rename or change the method.
4. Line 235: replaces `LightningCLI(` with `JabaraCLI(`.

## Run

Run from the repository root after `uv sync --group integrations`. `DIR` is an ImageNet-style folder (`DIR/train/<class>/*.JPEG` and `DIR/val/<class>/*.JPEG`). Without a logger, the script writes `config.yaml` and `checkpoints/` into the current working directory, so run each variant in its own directory. The script seeds with 42. Upstream's default accelerator (`auto`) selects a GPU when available, so pass `--trainer.accelerator cpu` to stay on CPU. `--model.batch_size 8 --model.workers 0` keeps the run small.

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

To resume, run in a new directory with `--jabara` and the archive path. `CHECKPOINT` is a filename in `jabara/checkpoints/`, such as `epoch=0-step=2` in the example output below. `--trainer.max_epochs` sets the total epoch count, and the resumed run trains the remaining epochs after the one in the filename.

```bash
mkdir -p "$ROOT/data/outputs/integrations/pytorch_lightning/resumed"
cd "$ROOT/data/outputs/integrations/pytorch_lightning/resumed"
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_lightning/imagenet.py" fit \
	--model.data_path DIR --model.batch_size 8 --model.workers 0 \
	--trainer.accelerator cpu --trainer.max_epochs 3 --jabara \
	--ckpt_path ../jabara/checkpoints/CHECKPOINT.ckpt
```

The log prints `Restored all states from the checkpoint at ../jabara/checkpoints/CHECKPOINT.ckpt`. Always pass `--jabara` when resuming from an archive; without it, Lightning's `torch.load` rejects the file.

On a synthetic non-ImageNet folder with 2 classes (8 random 64 by 64 JPEG images per class in `train`, 4 in `val`), those commands wrote the following files. The first two commands ran with `--trainer.max_epochs 2`.

```text
plain/checkpoints/epoch=0-step=2.ckpt     93615373 bytes
jabara/checkpoints/epoch=0-step=2.ckpt    79855541 bytes
resumed/checkpoints/epoch=1-step=4.ckpt   79845828 bytes
```

From the `resumed` directory where the commands above leave you, run `uv run --project "$ROOT" jabara ls ../jabara/checkpoints/epoch=0-step=2.ckpt` to list the checkpoint's tensors with their roles, codecs, and sizes.

## Output

Both runs write `config.yaml` and `checkpoints/<name>.ckpt`, using Lightning's default filenames. With `--jabara`, the `.ckpt` files are Jabara archives that `torch.load` cannot open; `jabara ls`, `jabara verify`, and `JabaraCheckpointIO` read them. `config.yaml` records `jabara: true`.

`ModelCheckpoint(monitor="val_acc1", mode="max")` keeps only the best epoch's checkpoint and deletes replaced files via `remove_checkpoint`. In the test, both runs leave only `epoch=1-step=4.ckpt`. If you add a second `ModelCheckpoint` with `save_last` (`--trainer.callbacks+=ModelCheckpoint --trainer.callbacks.save_last=link`, or `true`), `last.ckpt` is a Jabara archive stored as a symlink or copy just as upstream configures it. The test checks both modes.

The archive stores the checkpoint dictionary Lightning passes to the plugin: `epoch`, `global_step`, `pytorch-lightning_version`, `state_dict`, `loops`, `callbacks`, `optimizer_states`, and `lr_schedulers`. For `resnet18`, `jabara ls` lists 188 tensors: 122 under `state_dict` (weights, `BatchNorm` buffers, and `num_batches_tracked`) as `weight`, 62 SGD momentum buffers under `optimizer_states/0/state/<n>/momentum_buffer` as `momentum`, and 4 tensors in `ModelCheckpoint` state (`best_model_score`, `current_score`, `kth_value`, and the score in `best_k_models`) as `other`. The scheduler, loop counters, and remaining fields are stored as JSON values in the archive skeleton.

The file sizes above come from running the script directly with a randomly initialized `resnet18`. On the test's in-memory dataset (see Tests), `epoch=1-step=4.ckpt` was 93,615,373 bytes plain and 79,800,010 bytes as an archive. Neither run used the full ImageNet dataset because of its download size, and these numbers do not generalize to other models, datasets, or training stages.

## What a resume restores

Lightning restores model weights, optimizer and scheduler state, loop progress (`epoch`, `global_step`), and callback state from the checkpoint file. With the plugin, that file is a Jabara archive, and `load_checkpoint` returns the saved dictionary with every tensor restored bit for bit. The test resumes from a plain checkpoint and from a Jabara checkpoint of the same epoch in separate directories, asserting that both runs finish with checkpoints identical in dtype, shape, and every bit across all of those fields, apart from the run directory's absolute path recorded by `ModelCheckpoint`.

Because the checkpoint omits RNG state, a resumed script re-seeds and repeats the shuffle, random crops, and flips of the initial epochs. A resumed run therefore differs from an uninterrupted run, with or without Jabara. On the test data, a manual check showed different final weights between a resumed run and an uninterrupted 3-epoch run; the test does not assert this.

## Refused

`JabaraCheckpointIO` reads and writes local files only, so a non-local checkpoint directory fails on the first save. With `--trainer.callbacks+=ModelCheckpoint --trainer.callbacks.dirpath=memory://checkpoints` and `--jabara`, the run writes no checkpoint and exits with:

```text
memory://checkpoints/epoch=0-step=2.ckpt: JabaraCheckpointIO reads and writes local files only; pass a plain path
```

Because the plugin has no `allow_lossy` option, it never writes lossy checkpoints. Tests run a single process on one CPU device (`--trainer.devices 1`, upstream's default). Multi-device runs have not been tested.

## Tests

`tests/integrations/test_pytorch_lightning.py` runs the script on CPU with `resnet18`, batch size 8, and 2 or 3 epochs. It launches the script through `tests/integrations/run_lightning_small.py`, which replaces upstream's `torchvision.datasets.ImageFolder` with `FakeData` (16 training images, 8 validation images, 2 classes, 64 by 64 pixels) and then executes `imagenet.py` unchanged as `__main__`. Because `FakeData` derives each image from its index, every run sees identical data and needs no network access. An additional run executes the upstream file restored by `check_upstream.py` and confirms that running without `--jabara` produces the same checkpoint. The test file takes about 40 seconds.
