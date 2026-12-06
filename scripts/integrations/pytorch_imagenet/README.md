# ImageNet training with plain PyTorch

English / [日本語](README_JA.md)

[`main.py`](main.py) is the official PyTorch ImageNet training example (a ResNet or any other `torchvision` model, SGD with momentum, and `StepLR`) with Jabara added in [fenced blocks](../README.md). With `--jabara`, each epoch saves a Jabara archive, and `--resume` loads one. Because no framework wraps the training loop, the blocks show the exact hooks a plain PyTorch loop requires.

## Source

- Repository: [pytorch/examples](https://github.com/pytorch/examples)
- Path: `imagenet/main.py`
- Commit: [`42068585f7da9a2f8656f793d21c30ee6806c6b9`](https://github.com/pytorch/examples/blob/42068585f7da9a2f8656f793d21c30ee6806c6b9/imagenet/main.py) from 2025-07-07, the latest commit to this file as of 2026-11-28. Because the repository has no release tags, `upstream.json` records only the commit.
- SHA-256 of the upstream file: `f67ca2cd730bf91afe0504694abf07b88cbd03ac8c8a0426023620d29175c158`
- License: BSD 3-Clause, copyright 2017 Pytorch contributors. [`LICENSE`](LICENSE) is the repository's `LICENSE` at that commit. Because the upstream file has no license header, the first block of `main.py` holds the copyright notice. See also [`../THIRD_PARTY.md`](../THIRD_PARTY.md).

## Jabara blocks

1. Line 1: copyright notice and modification note.
2. Line 27: `import jabara.torch` and `CheckpointSchema`, a four-line subclass of `OptimizerSchema` that assigns tensors under `state_dict` the role `weight` instead of `other`.
3. Line 95: the `--jabara` option and module variable `use_jabara`, which `save_checkpoint` reads because upstream does not pass `args` to it.
4. Line 126: with `--jabara`, calls `parser.error` to refuse distributed training before training starts (see Refused) and sets `use_jabara`.
5. Line 238: with `--jabara`, loads the `--resume` archive with `jabara.torch.load_state`. Replaces the upstream line `if args.gpu is None:` with `if args.jabara: ... elif args.gpu is None:`.
6. Line 461: with `--jabara`, `save_checkpoint` writes `<filename>.jbr` with `jabara.torch.save_state` instead of `torch.save`, copies it to `model_best.pth.tar.jbr` when the model is best, and returns.

## Run

Run from the repository root after `uv sync --group integrations`. `DIR` is an ImageNet-style folder (`DIR/train/<class>/*.JPEG` and `DIR/val/<class>/*.JPEG`). Because the script writes checkpoints into the current working directory, run each variant in its own directory. `--no-accel` keeps execution on the CPU, and `-b 8 -j 0` keeps the workload small.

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

To resume, run the following command in the Jabara run's directory, which contains the epoch-2 archive. Because `--epochs` sets the total epoch count, `--epochs 3` trains one additional epoch:

```bash
cd "$ROOT/data/outputs/integrations/pytorch_imagenet/jabara"
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_imagenet/main.py" DIR \
	-a resnet18 --epochs 3 -b 8 -j 0 --no-accel --seed 0 --jabara --resume checkpoint.pth.tar.jbr
```

The log prints `=> loaded checkpoint 'checkpoint.pth.tar.jbr' (epoch 2)`, followed by `Epoch: [2]`. Passing `--epochs 2` would load the checkpoint and exit without training.

Always pass `--jabara` when resuming from an archive; without it, `torch.load` rejects the file.

Run `uv run jabara ls checkpoint.pth.tar.jbr` to list the checkpoint's tensors with their roles, codecs, and sizes.

## Output

| Without `--jabara` | With `--jabara` |
| --- | --- |
| `checkpoint.pth.tar` | `checkpoint.pth.tar.jbr` |
| `model_best.pth.tar` | `model_best.pth.tar.jbr` |

A Jabara run leaves no `.tar` files. Both formats store the same dictionary: `epoch`, `arch`, `state_dict`, `best_acc1`, `optimizer`, and `scheduler`.

`save_state` stores the dictionary without pickle. Every value restores with the same type and value, including `best_acc1` with its exact dtype and bits. The model's `OrderedDict` preserves its `_metadata` attribute, which `mnasnet*` models require, so the restored checkpoint matches what `torch.load` returns. The test resumes both `resnet18` and `mnasnet0_5`.

For `resnet18`, `jabara ls` reports these roles: 122 tensors under `state_dict` (weights, `BatchNorm` buffers, and `num_batches_tracked`) as `weight`, 62 momentum buffers under `optimizer/state/<n>/momentum_buffer` as `momentum`, and `best_acc1` as `other`.

When resuming with `--gpu`, `load_state` maps every tensor to `<device type>:<gpu>`, matching the `loc` argument upstream passes to `torch.load`. Without `--gpu`, upstream's `torch.load` restores each tensor to the device it was saved from. Because a Jabara archive does not record devices, `load_state` places tensors on the device the script trains on.

## Refused

Combining `--jabara` with `--world-size` above 1 or `--multiprocessing-distributed` exits before training starts:

```text
main.py: error: --jabara does not support distributed training (--world-size above 1 or --multiprocessing-distributed); run a single process, or run without --jabara
```

In distributed training, upstream lets multiple processes write the same `checkpoint.pth.tar` and wraps the model so `state_dict` keys start with `module.`. Because no test covers that path, this copy refuses distributed training with `--jabara`. Single-process multi-GPU (`DataParallel`) is allowed. `tests/integrations/test_pytorch_imagenet.py` verifies on a CPU `DataParallel` model that `module.` keys round-trip through `save_state` and `load_state`. The script itself has not been tested on multiple GPUs.

## Determinism

With `--seed`, two runs on the same machine, plain or Jabara, produce identical checkpoints, and the test asserts this. Because upstream omits RNG state from the checkpoint, a resumed run re-seeds and repeats the shuffle, random crops, and flips of epoch 1. A resumed run therefore differs from an uninterrupted run, with or without Jabara. The test asserts that resuming from a Jabara checkpoint yields the same result as resuming from the plain checkpoint of the same epoch.

## Tests

`tests/integrations/test_pytorch_imagenet.py` runs `resnet18` on CPU with upstream's `--dummy` option, which trains on `FakeData(1281167, (3, 224, 224), 1000)` and cannot be shortened. The test launches the script through `tests/integrations/run_imagenet_small.py`, which swaps `torchvision.datasets.FakeData` for a smaller dataset of 16 training images, 8 validation images, and 64 by 64 pixels, then runs `main.py` unchanged as `__main__`.
