# ImageNet training with PyTorch Lightning

English / [日本語](README_JA.md)

[`imagenet.py`](imagenet.py) is the official PyTorch Lightning ImageNet example (a `torchvision` model in a `LightningModule`, SGD with momentum, `LightningCLI`) with Jabara added in fenced blocks. With `--jabara`, every checkpoint the `Trainer` writes is a Jabara archive, and `fit --ckpt_path` reads one. Without `--jabara`, it trains and writes the same checkpoint as upstream. Two outputs differ: `--help` lists `--jabara`, and `config.yaml` gains `jabara: false`, which upstream's script rejects when you load that file. What a Lightning script needs is `plugins=[JabaraCheckpointIO()]` on the `Trainer`. Most of the rest of the blocks works around `LightningCLI`, which this script uses and which opens `--ckpt_path` itself (block 3); a script that builds its own `Trainer` needs none of that.

## Source

- Repository: [Lightning-AI/pytorch-lightning](https://github.com/Lightning-AI/pytorch-lightning)
- Path: `examples/pytorch/domain_templates/imagenet.py`
- Tag: `2.6.6`, the release of the `lightning` package that `uv.lock` pins (2.6.6)
- Commit: [`771017e4f39b314b49abd4a1d65905c74268d248`](https://github.com/Lightning-AI/pytorch-lightning/blob/771017e4f39b314b49abd4a1d65905c74268d248/examples/pytorch/domain_templates/imagenet.py)
- SHA-256 of the upstream file: `a7892e5f7fbc0b21d1a6512a899639d69b82037bb0ecc6acfe4366e4700efcd7`
- License: Apache License 2.0, full text in [`LICENSE`](LICENSE), copied from the repository's `LICENSE` at that commit. The upstream license header stays at the top of the file. The repository has no `NOTICE` file at that commit. See also [`../THIRD_PARTY.md`](../THIRD_PARTY.md).

Why this file. It is the official example that trains with a `Trainer`, saves the best checkpoint (`ModelCheckpoint` keeps the epoch with the best `val_acc1`), resumes (`fit --ckpt_path`), and needs no download that a test cannot replace: it reads an image folder through `ImageFolder`, which the test swaps for `FakeData`. The other examples under `examples/pytorch/` that resume are `LightningCLI` scripts too and would need the same override, and the ones that build a `Trainer` themselves have no `ckpt_path`. Here the `Trainer` is not constructed in the script, so the change that gives it Jabara is a `LightningCLI` subclass.

## Jabara blocks

1. Line 14: a notice that this copy is modified, which Apache License 2.0 section 4(b) requires.
2. Line 57: `import inspect`, `CheckpointIO` from `lightning.pytorch.plugins.io`, `from jabara.lightning import JabaraCheckpointIO`, and `from jabara.torch import load_state`.
3. Line 186: `JabaraCLI`, a `LightningCLI` subclass. `add_arguments_to_parser` defines `--jabara`. `instantiate_trainer`, when `--jabara` is set, appends `JabaraCheckpointIO()` to the plugins that `--trainer.plugins` configured and passes them to the `Trainer`. It stops with a message if one of those plugins is a `CheckpointIO` already, because a `Trainer` takes one. `_parse_ckpt_path` overrides a private `LightningCLI` method that exists in Lightning 2.5.5 to 2.6.6, the range this block was written and tested for (`uv.lock` pins 2.6.6). There, `LightningCLI.__init__` calls it for `fit`, `validate`, `test`, and `predict`, and it opens `--ckpt_path` with `torch.load` to read the checkpoint's hyperparameters, which cannot open an archive. With `--jabara` the override does not call it. It reads the archive with `load_state` instead. If the archive holds `hyper_parameters`, the script stops before it trains and says to pass them on the command line or in the config, or to resume without `--jabara` from a plain checkpoint. Skipping them silently would let the command line win over values that a plain resume restores from the checkpoint. This model calls no `save_hyperparameters`, so its archives hold none (the test asserts that the checkpoint has no `hyper_parameters`) and the resume proceeds. `_check_ckpt_path_hook` stops with a message when `--jabara` is set and Lightning has no `_parse_ckpt_path(self)`: before 2.5.5 `LightningCLI` never opens `--ckpt_path`, so the override would not run, and a later version may change the method. Without `--jabara`, `_parse_ckpt_path` runs upstream's code.
4. Line 235: `LightningCLI(` becomes `JabaraCLI(`. The original line stays as a `# upstream: ` comment.

`uv run python scripts/integrations/check_upstream.py` prints the same list from the file.

## Run

Run these commands from the repository root after `uv sync --group integrations`. `DIR` is an ImageNet-style folder (`DIR/train/<class>/*.JPEG` and `DIR/val/<class>/*.JPEG`). Without a logger, the script writes `config.yaml` and `checkpoints/` into the current directory, so each run gets its own directory. The script seeds with 42. `--trainer.accelerator cpu` keeps the run on the CPU (upstream's default, `auto`, picks a GPU), and `--model.batch_size 8 --model.workers 0` keeps it small.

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

To resume, run in a new directory and pass `--jabara` and the archive. `CHECKPOINT` is the name of a file in `jabara/checkpoints/`, such as `epoch=0-step=2` in the output below. `--trainer.max_epochs` is the total, and the resumed run trains the epochs after the one in the file name.

```bash
mkdir -p "$ROOT/data/outputs/integrations/pytorch_lightning/resumed"
cd "$ROOT/data/outputs/integrations/pytorch_lightning/resumed"
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_lightning/imagenet.py" fit \
	--model.data_path DIR --model.batch_size 8 --model.workers 0 \
	--trainer.accelerator cpu --trainer.max_epochs 3 --jabara \
	--ckpt_path ../jabara/checkpoints/CHECKPOINT.ckpt
```

The log shows `Restored all states from the checkpoint at ../jabara/checkpoints/CHECKPOINT.ckpt`. Pass `--jabara` whenever you resume from an archive: without it, Lightning's `torch.load` rejects the file.

Output of these commands on a folder of 2 classes with 8 random 64 by 64 JPEG images per class in `train` and 4 in `val` (not ImageNet), the first two with `--trainer.max_epochs 2`:

```text
plain/checkpoints/epoch=0-step=2.ckpt     93615373 bytes
jabara/checkpoints/epoch=0-step=2.ckpt    79855541 bytes
resumed/checkpoints/epoch=1-step=4.ckpt   79845828 bytes
```

To list the tensors of a checkpoint with their roles, codecs, and sizes, run `uv run --project "$ROOT" jabara ls ../jabara/checkpoints/epoch=0-step=2.ckpt` in the `resumed` directory, where the commands above leave you.

## Output

Both runs write `config.yaml` and `checkpoints/<name>.ckpt` with the names Lightning chooses. With `--jabara` the `.ckpt` files are archives, not files for `torch.load`; `jabara ls`, `jabara verify`, and `JabaraCheckpointIO` read them. `config.yaml` records `jabara: true`.

`ModelCheckpoint(monitor="val_acc1", mode="max")` keeps one file, the best epoch, and removes the one it replaces through `remove_checkpoint`. The test shows that both runs leave `epoch=1-step=4.ckpt` only. With a second `ModelCheckpoint` that sets `save_last` (`--trainer.callbacks+=ModelCheckpoint --trainer.callbacks.save_last=link`, and `true`), `last.ckpt` is a symbolic link or a copy as upstream makes it, and it is an archive. The test checks both.

Roles, as `jabara ls` shows them for `resnet18`: 188 tensors. The 122 tensors under `state_dict` (weights, `BatchNorm` buffers, `num_batches_tracked`) are `weight`. The 62 SGD momentum buffers under `optimizer_states/0/state/<n>/momentum_buffer` are `momentum`. Four tensors that `ModelCheckpoint` keeps in its state (`best_model_score`, `current_score`, `kth_value`, and the score in `best_k_models`) are `other`. The learning rate scheduler, the loop counters, and the other values are plain JSON values in the archive's skeleton. The archive holds the checkpoint dictionary that Lightning passed to the plugin: `epoch`, `global_step`, `pytorch-lightning_version`, `state_dict`, `loops`, `callbacks`, `optimizer_states`, and `lr_schedulers`.

Sizes. The files above come from a real run of the script (not through the test wrapper), on the small folder described above and a randomly initialised `resnet18`: 93,615,373 bytes plain, 79,855,541 bytes as an archive. The test's run, on the in-memory data below, gave 93,615,373 and 79,800,010 bytes for `epoch=1-step=4.ckpt`. ImageNet itself is not a small download, so no run on it was made. These numbers say nothing about other models, data, or training stages.

## What a resume restores

Lightning restores, from the checkpoint file: the model weights, the optimizer and scheduler state, the loop progress (`epoch`, `global_step`), and the callback state. With the plugin, that file is the archive, and `load_checkpoint` returns the dictionary that was saved, tensors bit for bit. The test resumes from a plain checkpoint and from a Jabara checkpoint of the same epoch, each in its own directory, and asserts that the two end with equal checkpoints: weights, optimizer state, scheduler state, loop progress, and callback state, in dtype, shape, and every bit. The only difference it ignores is the absolute path of the run's directory, which `ModelCheckpoint` stores.

Lightning stores no random state in the checkpoint (`state_dict`, `loops`, `callbacks`, `optimizer_states`, `lr_schedulers` and the version fields are all it holds). A resumed script seeds again, so the epochs after the resume draw the shuffle and the random crops and flips that the first epochs drew, and a run resumed from a checkpoint does not equal a run that never stopped, with or without Jabara. On the test data, the final weights of a resume and of an uninterrupted 3-epoch run differ (checked once). The test does not assert it.

## Refused

A checkpoint directory that is not local fails at the first save, because `JabaraCheckpointIO` reads and writes local files only. With `--trainer.callbacks+=ModelCheckpoint --trainer.callbacks.dirpath=memory://checkpoints` and `--jabara`, the run stops with:

```text
memory://checkpoints/epoch=0-step=2.ckpt: JabaraCheckpointIO reads and writes local files only; pass a plain path
```

and writes no checkpoint. The plugin has no `allow_lossy`, so no checkpoint is lossy. Only one process on one device was checked: the test runs `--trainer.devices 1` (upstream's default) on the CPU, and a multi-device run has not been tried.

## Tests

`tests/integrations/test_pytorch_lightning.py` runs the script on the CPU with `resnet18`, a batch size of 8, and 2 or 3 epochs. Upstream reads ImageNet folders through `torchvision.datasets.ImageFolder`, so the test starts the script through `tests/integrations/run_lightning_small.py`. The runner swaps `ImageFolder` for `FakeData` with 16 training images, 8 validation images, 2 classes, and 64 by 64 pixels, then runs `imagenet.py` unchanged as `__main__`. `FakeData` draws every image from its index, so every run sees the same data, and no test needs the network. Upstream's lines and the Jabara blocks stay as they are. One more run, of upstream's file as `check_upstream.py` restores it from the script, shows that the script without `--jabara` ends with the same checkpoint as upstream's file. The test file takes about 40 seconds.
