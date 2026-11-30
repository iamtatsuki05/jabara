# ImageNet training with plain PyTorch

English / [日本語](README_JA.md)

[`main.py`](main.py) is the official PyTorch ImageNet training example (a ResNet or any other `torchvision` model, SGD with momentum, `StepLR`) with Jabara added in [fenced blocks](../README.md). With `--jabara`, the checkpoint it saves after each epoch is a Jabara archive, and `--resume` reads one. With no framework around the training loop, the blocks show what a plain PyTorch loop needs.

## Source

- Repository: [pytorch/examples](https://github.com/pytorch/examples)
- Path: `imagenet/main.py`
- Commit: [`42068585f7da9a2f8656f793d21c30ee6806c6b9`](https://github.com/pytorch/examples/blob/42068585f7da9a2f8656f793d21c30ee6806c6b9/imagenet/main.py) of 2025-07-07, the newest commit to this file as of 2026-11-28. The repository has no release tags, so `upstream.json` records only the commit.
- SHA-256 of the upstream file: `f67ca2cd730bf91afe0504694abf07b88cbd03ac8c8a0426023620d29175c158`
- License: BSD 3-Clause, copyright 2017 Pytorch contributors. [`LICENSE`](LICENSE) is the repository's `LICENSE` at that commit. The upstream file has no license header, so the first block of `main.py` holds the copyright notice. See also [`../THIRD_PARTY.md`](../THIRD_PARTY.md).

## Jabara blocks

1. Line 1: the copyright notice, and a note that this copy is modified.
2. Line 27: `import jabara.torch`, and `CheckpointSchema`, a four-line subclass of `OptimizerSchema` that gives the tensors under `state_dict` the role `weight` instead of `other`.
3. Line 95: the `--jabara` option, and the module variable `use_jabara`, which `save_checkpoint` reads because upstream does not pass it `args`.
4. Line 126: with `--jabara`, `parser.error` refuses distributed training before anything is trained (see Refused). The block also sets `use_jabara`.
5. Line 238: with `--jabara`, `--resume` reads the archive with `jabara.torch.load_state`. The block replaces the upstream line `if args.gpu is None:` with `if args.jabara: ... elif args.gpu is None:`.
6. Line 461: with `--jabara`, `save_checkpoint` writes `<filename>.jbr` with `jabara.torch.save_state` in place of `torch.save`, copies it to `model_best.pth.tar.jbr` for the best model, and returns.

## Run

Run from the repository root after `uv sync --group integrations`. `DIR` is an ImageNet-style folder (`DIR/train/<class>/*.JPEG` and `DIR/val/<class>/*.JPEG`). The script writes its checkpoints into the current directory, so give each run its own directory. `--no-accel` keeps the run on the CPU, and `-b 8 -j 0` keeps it small.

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

To resume, run this in the Jabara run's directory, which holds the archive of epoch 2. `--epochs` is the total, so `--epochs 3` trains one more epoch:

```bash
cd "$ROOT/data/outputs/integrations/pytorch_imagenet/jabara"
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_imagenet/main.py" DIR \
	-a resnet18 --epochs 3 -b 8 -j 0 --no-accel --seed 0 --jabara --resume checkpoint.pth.tar.jbr
```

The log shows `=> loaded checkpoint 'checkpoint.pth.tar.jbr' (epoch 2)`, then `Epoch: [2]`. With `--epochs 2`, the run would load the checkpoint and train nothing.

Pass `--jabara` whenever you resume from an archive. Without it, `torch.load` rejects the file.

`uv run jabara ls checkpoint.pth.tar.jbr` lists the tensors of a checkpoint with their roles, codecs, and sizes.

## Output

| Without `--jabara` | With `--jabara` |
| --- | --- |
| `checkpoint.pth.tar` | `checkpoint.pth.tar.jbr` |
| `model_best.pth.tar` | `model_best.pth.tar.jbr` |

The Jabara run leaves no `.tar` file. Both files hold the same dictionary: `epoch`, `arch`, `state_dict`, `best_acc1`, `optimizer`, and `scheduler`.

`save_state` stores the dictionary without pickle, and every value comes back equal and of the same type, `best_acc1` with its dtype and bits. The model's `OrderedDict` keeps its `_metadata` attribute, which the `mnasnet*` models require, so the restored checkpoint equals what `torch.load` returns. The test resumes `resnet18` and `mnasnet0_5`.

For `resnet18`, `jabara ls` shows these roles: the 122 tensors under `state_dict` (weights, `BatchNorm` buffers, and `num_batches_tracked`) are `weight`, the 62 momentum buffers under `optimizer/state/<n>/momentum_buffer` are `momentum`, and `best_acc1` is `other`.

On resume with `--gpu`, `load_state` maps every tensor to `<device type>:<gpu>`, the `loc` that upstream passes to `torch.load`. Without `--gpu`, upstream's `torch.load` restores each tensor to the device it was saved from. An archive does not record devices, so `load_state` puts the tensors on the device the script trains on.

## Refused

`--jabara` with `--world-size` above 1 or `--multiprocessing-distributed` stops before training:

```text
main.py: error: --jabara does not support distributed training (--world-size above 1 or --multiprocessing-distributed); run a single process, or run without --jabara
```

In distributed training, upstream lets several processes write the same `checkpoint.pth.tar`, and the wrapped model's `state_dict` keys start with `module.`. No test covers that path, so this copy refuses it with Jabara. A single process with several GPUs (`DataParallel`) is allowed. `tests/integrations/test_pytorch_imagenet.py` checks on a CPU `DataParallel` model that the `module.` keys round-trip through `save_state` and `load_state`. The script itself has not run on several GPUs.

## Determinism

With `--seed`, two runs on the same machine, plain or Jabara, end with the same checkpoint, and the test asserts it. Upstream keeps the random state out of the checkpoint, so a resumed run seeds again and repeats the shuffle, random crops, and flips of epoch 1. It therefore does not equal a run that never stopped, with or without Jabara. The test asserts that resuming from a Jabara checkpoint gives the same result as resuming from the plain checkpoint of the same epoch.

## Tests

`tests/integrations/test_pytorch_imagenet.py` runs `resnet18` on CPU with upstream's `--dummy` option, which trains on `FakeData(1281167, (3, 224, 224), 1000)` and cannot be shortened. The test therefore starts the script through `tests/integrations/run_imagenet_small.py`, which swaps `torchvision.datasets.FakeData` for the same class with 16 training images, 8 validation images, and 64 by 64 pixels, then runs `main.py` unchanged as `__main__`.
