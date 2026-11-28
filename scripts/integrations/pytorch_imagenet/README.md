# ImageNet training with plain PyTorch

English / [日本語](README_JA.md)

[`main.py`](main.py) is the official PyTorch ImageNet training example (a ResNet or any other `torchvision` model, SGD with momentum, `StepLR`) with Jabara added in fenced blocks. With `--jabara`, the checkpoint it saves after each epoch is a Jabara archive, and `--resume` reads one. Without `--jabara`, the script behaves as upstream. The example has no framework around the training loop, so the blocks show the Jabara lines a plain PyTorch loop needs.

## Source

- Repository: [pytorch/examples](https://github.com/pytorch/examples)
- Path: `imagenet/main.py`
- Commit: [`42068585f7da9a2f8656f793d21c30ee6806c6b9`](https://github.com/pytorch/examples/blob/42068585f7da9a2f8656f793d21c30ee6806c6b9/imagenet/main.py), committed 2025-07-07, the newest commit that touches this file (checked 2026-11-28). The repository has no release tags, so `upstream.json` records the commit only.
- SHA-256 of the upstream file: `f67ca2cd730bf91afe0504694abf07b88cbd03ac8c8a0426023620d29175c158`
- License: BSD 3-Clause, copyright 2017 Pytorch contributors. The full text is in [`LICENSE`](LICENSE), copied from the repository's `LICENSE` at that commit. The upstream file has no license header, so the first block of `main.py` carries the copyright notice. See also [`../THIRD_PARTY.md`](../THIRD_PARTY.md).

## Jabara blocks

1. Line 1: the copyright notice, and a note that this copy is modified.
2. Line 27: `import jabara.torch`, and `CheckpointSchema`, a four-line subclass of `OptimizerSchema` that gives the tensors under `state_dict` the role `weight`. The schema alone would name them `other`.
3. Line 95: the `--jabara` option, and the module variable `use_jabara`, which `save_checkpoint` reads. Upstream's `save_checkpoint` does not receive `args`.
4. Line 126: with `--jabara`, `parser.error` refuses distributed training before anything is trained (see Refused below). The block also sets `use_jabara`.
5. Line 238: with `--jabara`, `--resume` reads the archive with `jabara.torch.load_state`. The block replaces one upstream line, `if args.gpu is None:`, with `if args.jabara: ... elif args.gpu is None:` and keeps the original as a `# upstream: ` comment.
6. Line 461: with `--jabara`, `save_checkpoint` writes `<filename>.jbr` with `jabara.torch.save_state` in place of `torch.save`, copies that archive to `model_best.pth.tar.jbr` for the best model, and returns. Every other line of the function is upstream's.

`uv run python scripts/integrations/check_upstream.py` prints the same list from the file.

## Run

Run these commands from the repository root after `uv sync --group integrations`. `DIR` is an ImageNet-style folder (`DIR/train/<class>/*.JPEG` and `DIR/val/<class>/*.JPEG`). The script writes its checkpoints into the current directory, as upstream does, so each run gets its own directory. `--no-accel` keeps the run on the CPU, and `-b 8 -j 0` keeps it small.

Without Jabara:

```bash
ROOT=$(pwd)
mkdir -p data/outputs/integrations/pytorch_imagenet/plain
cd data/outputs/integrations/pytorch_imagenet/plain
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_imagenet/main.py" DIR \
	-a resnet18 --epochs 2 -b 8 -j 0 --no-accel --seed 0
```

With Jabara, add `--jabara`:

```bash
ROOT=$(pwd)
mkdir -p data/outputs/integrations/pytorch_imagenet/jabara
cd data/outputs/integrations/pytorch_imagenet/jabara
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_imagenet/main.py" DIR \
	-a resnet18 --epochs 2 -b 8 -j 0 --no-accel --seed 0 --jabara
```

To resume, run this in the directory of the Jabara run above, which holds the archive of epoch 2. `--epochs` is the total, so `--epochs 3` trains one more epoch:

```bash
cd "$ROOT/data/outputs/integrations/pytorch_imagenet/jabara"
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_imagenet/main.py" DIR \
	-a resnet18 --epochs 3 -b 8 -j 0 --no-accel --seed 0 --jabara --resume checkpoint.pth.tar.jbr
```

The log shows `=> loaded checkpoint 'checkpoint.pth.tar.jbr' (epoch 2)` and then `Epoch: [2]`. With `--epochs 2` the run would load the checkpoint and train nothing.

Pass `--jabara` whenever you resume from an archive. Without it, `torch.load` rejects the file.

To list the tensors of a checkpoint with their roles, codecs, and sizes, run `uv run jabara ls checkpoint.pth.tar.jbr`.

## Output

| Without `--jabara` | With `--jabara` |
| --- | --- |
| `checkpoint.pth.tar` | `checkpoint.pth.tar.jbr` |
| `model_best.pth.tar` | `model_best.pth.tar.jbr` |

The Jabara run leaves no `.tar` file. Both files hold the same dictionary: `epoch`, `arch`, `state_dict`, `best_acc1`, `optimizer`, and `scheduler`.

`save_state` stores every value of that dictionary without pickle. The `int`, `str`, and `float` values, the nested `dict` and `list` values of the optimizer and scheduler state, and the `OrderedDict` of the model all come back equal and of the same type. `best_acc1` is a 0-dimensional tensor and comes back with its dtype and bits. The `OrderedDict` of the model keeps its `_metadata` attribute, so the restored checkpoint equals what `torch.load` returns, and `load_state_dict` accepts it for the `mnasnet*` models, which require it. The test resumes `resnet18` and `mnasnet0_5`.

Roles, as `jabara ls` shows them for `resnet18`: the 122 tensors under `state_dict` (weights, `BatchNorm` buffers, and `num_batches_tracked`) are `weight`, the 62 momentum buffers under `optimizer/state/<n>/momentum_buffer` are `momentum`, and `best_acc1` is `other`.

On resume, `--jabara` maps every tensor as upstream does: to `<device type>:<gpu>` when `--gpu` is given, the `loc` that upstream passes to `torch.load`. Without `--gpu`, `torch.load` restores each tensor to the device it was saved from, but an archive does not record devices, so `load_state` puts the tensors on the device the script trains on.

## Refused

`--jabara` with `--world-size` above 1 or `--multiprocessing-distributed` stops before training:

```text
main.py: error: --jabara does not support distributed training (--world-size above 1 or --multiprocessing-distributed); run a single process, or run without --jabara
```

Upstream lets every process of a multi-node run, or the first process of each node, write the same `checkpoint.pth.tar`, and the wrapped model's `state_dict` keys start with `module.`. This copy does not ship that path with Jabara because no test of it runs here. A single process with several GPUs (`DataParallel`) is not refused. Its `module.` keys round-trip through `save_state` and `load_state`, which `tests/integrations/test_pytorch_imagenet.py` checks on a CPU `DataParallel` model. The script itself has not run on several GPUs.

## Determinism

With `--seed`, two runs on the same machine, plain or Jabara, end with the same checkpoint, and the test asserts it. A run resumed from a checkpoint does not equal a run that never stopped, with or without Jabara. Upstream keeps the random state out of the checkpoint, so the resumed run seeds again and its first epoch draws the shuffle, and the random crops and flips, that epoch 1 drew. The test asserts that a run resumed from a Jabara checkpoint equals a run resumed from the plain checkpoint of the same epoch.

## Tests

`tests/integrations/test_pytorch_imagenet.py` runs `resnet18` on CPU with upstream's `--dummy` option. Upstream's `--dummy` trains on `FakeData(1281167, (3, 224, 224), 1000)`, and no option shortens it, so the test starts the script through `tests/integrations/run_imagenet_small.py`. The runner swaps `torchvision.datasets.FakeData` for the same class with 16 training images, 8 validation images, and 64 by 64 pixels, then runs `main.py` unchanged as `__main__`. Upstream's lines and the Jabara blocks stay as they are.
