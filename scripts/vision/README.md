# Vision experiments

English / [日本語](README_JA.md)

The paper also shows Jabara on a small vision network. `train/run_vision_train.py` trains torchvision's `resnet18` with SGD and momentum and saves checkpoints in the layout of the LLM pipeline. The compare stage is the LLM pipeline's, [`llm/compare/run_compare.py`](../llm/README.md#comparerun_comparepy), run with a vision config. It differs from the language-model run in three ways: it reads either kind of `train.json`, its bfloat16 cast takes the float32 weights only, and each checkpoint of a vision run carries `weight_parameters`. The vision numbers come from the same code as the language-model numbers. Run both from the repository root.

| variant | device | what it is |
|---|---|---|
| `smoke_cpu` | CPU | 16 random 32 by 32 images, 3 steps of batch 4, 3 checkpoints; both stages take about two minutes |
| `resnet18_cifar10_sgd` | CUDA | the paper's run: CIFAR-10, 300 steps, 3 checkpoints, on one GPU of the lab cluster (RTX 3090) |

```bash
uv run python scripts/vision/train/run_vision_train.py config/vision/train/run_vision_train/smoke_cpu.json
uv run python scripts/llm/compare/run_compare.py config/vision/compare/run_compare/smoke_cpu.json
```

The paper chain (the first command downloads and checks CIFAR-10, 163 MB):

```bash
uv run python scripts/vision/train/run_vision_train.py config/vision/train/run_vision_train/resnet18_cifar10_sgd.json
uv run python scripts/llm/compare/run_compare.py config/vision/compare/run_compare/resnet18_cifar10_sgd.json
```

The compare stage needs the `zstd` command-line tool on `PATH`, as described in the LLM README.

The paper's report reads this run, after the language-model runs' stages, for the four `vision-*` keys
(`vision-num-checkpoints`, `vision-ratio-whole-best-codec`, `vision-ratio-whole-best`, `vision-ratio-whole-zstd`) and for
nothing else: the vision run is in no table and no pooled key. Its `compare` must use the same `threads` and `repeats`
as the language-model compares and run on the same machine, at the same commit. The report step, run last
(see [`llm/README.md`](../llm/README.md#reportrun_reportpy)):

```bash
uv run python scripts/llm/report/run_report.py config/llm/report/run_report/paper.json
```

## train/run_vision_train.py

It trains `torchvision.models.resnet18(weights=None, num_classes=10)` in FP32 with `torch.optim.SGD` (momentum `momentum`, L2 `weight_decay` on every parameter) at a constant learning rate `lr`. There is no schedule, so every delta between checkpoints is measured under the same conditions, as in the language-model runs, which also use a constant rate. The paper config uses `lr` 0.01, momentum 0.9, and batch size 128. 0.01 was chosen from three rates by a short check, not tuned for accuracy. A CPU check with the paper config (300 steps, seed 0, `--device=cpu`) at three rates gave these mean losses over steps 91 to 100, 191 to 200, and 281 to 300 (the loss at initialization is 2.30, ln 10):

| `lr` | steps 91-100 | steps 191-200 | steps 281-300 | largest loss |
|---|---|---|---|---|
| 0.01 | 1.60 | 1.34 | 1.24 | 2.53 |
| 0.05 | 1.76 | 1.51 | 1.52 | 3.06 |
| 0.1 | 2.18 | 1.83 | 1.65 | 10.97 |

The check is one seed and 0.77 of an epoch, so it says only that 0.01 trains stably over the configured steps: its loss falls without a spike, whereas 0.1 reaches a loss of 11 (the cause was not investigated). It does not show 0.01 to be the best rate. `train.json` records the rate of every step in `learning_rate`. The loss is cross-entropy. There is no augmentation, no validation, and no gradient clipping. One change to the model: `AdaptiveAvgPool2d((1, 1))` is `AvgPool2d(1)`. On 32 by 32 inputs, layer 4 outputs a 1 by 1 map, so both are the identity and the `state_dict` and every output are the same (a test compares the outputs bit for bit). PyTorch refuses the backward pass of `AdaptiveAvgPool2d` on CUDA once deterministic algorithms are on.

At `saves` evenly spaced steps it writes `<out_dir>/step-NNNNNN/model.safetensors` and `<out_dir>/step-NNNNNN/optimizer.pt` with the code of the LLM stage, then `<out_dir>/train.json` at the end. `jabara compress <out_dir>/step-NNNNNN` and `jabara bench` read them like any other checkpoint.

### Roles

The same `jabara ls` listing as for the official ImageNet example ([`integrations/pytorch_imagenet`](../integrations/pytorch_imagenet/README.md)), minus its `best_acc1`. Each kind of tensor of a `resnet18` checkpoint:

| tensor | file | count | dtype | role |
|---|---|---|---|---|
| convolution and linear weights, BatchNorm `weight` and `bias` | `model.safetensors` | 62 | float32 | `weight` |
| BatchNorm `running_mean` and `running_var` | `model.safetensors` | 40 | float32 | `weight` |
| BatchNorm `num_batches_tracked` | `model.safetensors` | 20 | int64 | `weight` |
| `momentum_buffer` of each parameter | `optimizer.pt` | 62 | float32 | `momentum` |
| anything else (`other`) | | 0 | | |

The `weight` role of a ResNet checkpoint therefore holds three kinds of tensor: the 62 trained parameters (11,181,642 elements, 44,726,568 bytes), the BatchNorm running statistics (40 tensors, 38,400 bytes), and the step counters (20 tensors, 160 bytes), 44,765,128 bytes in all. The `weight` rows of the lossy sections (`quant8` and `bf16_cast`) report an error over all of them, so for a vision run the largest `weight` error includes the running statistics, which are not trained by gradient and are larger in magnitude than most parameters (at step 3 of `smoke_cpu`, `quant8-linear/1` reports 0.0616 for the row against 0.0078 over the parameters, and `bf16_cast` 0.1168 against 0.0068). For the error over the trained parameters alone, read `weight_parameters` in each checkpoint of `compare.json`, described under the compare stage.

Why: everything in `model.safetensors` is the model's `state_dict`, which a load needs to give back the same model, and Jabara names every tensor of a safetensors file `weight`. The running statistics are not trained by gradient, but they are float tensors the loader must restore bit for bit, like the parameters. `num_batches_tracked` is a counter (it equals the step: a test checks it), 160 of the 44.8 MB of the model file. It is not float, so every candidate of the compare stage codes it with `zstd/1` (8 bytes become 17), which adds 180 bytes to every candidate's `weight` row. The bfloat16 cast of the compare stage covers the float32 weights only, and `dtypes` in `compare.json` lists `weight` as `float32` and `int64`. The momentum buffers get `momentum` from `OptimizerSchema`; SGD keeps no step count, so there is no `step` role. The roles are stated by the test `test_checkpoint_tensors_have_the_documented_roles`.

### Data

CIFAR-10 (50,000 training images, 32 by 32, 10 classes; Krizhevsky, "Learning Multiple Layers of Features from Tiny Images", 2009), the python version: `https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz`, SHA-256 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`. The dataset page states no license; it asks users to cite the technical report. Nothing is committed. `run_vision_train.py` downloads the archive to `data/raw/cifar10/` when it is missing, checks its SHA-256 against `data.sha256` of the config (before and not instead of the MD5 that torchvision checks), and only then lets `torchvision.datasets.CIFAR10` extract and read it. A download that fails the check is deleted. `train.json` records the archive's SHA-256 and the SHA-256 of the image and label bytes the run trained on. The `smoke_cpu` config draws its images from the seed instead (`data.kind` `synthetic`).

Each step draws `batch_size` images without repeats from a generator seeded by `(seed, step)`, so a step's batch does not depend on the steps before it. Images are scaled to [0, 1] and normalized with the usual CIFAR-10 channel means and standard deviations (constants in the code). No data-loader workers run and nothing is augmented.

### Reproducibility

- CPU: two runs of one config write identical losses and identical checkpoint files. The tests check this (`test_training_on_cpu_is_reproducible`).
- CUDA: the run sets the switches of the LLM stage (`torch.use_deterministic_algorithms`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.benchmark = False`, `cudnn.deterministic = True`, FP32 matmul precision `highest`) and also `torch.backends.cudnn.conv.fp32_precision = "ieee"`: cuDNN's default for FP32 convolutions is TF32 on an RTX 3090, which `highest` does not cover, and a run that kept it would not be FP32. `train.json` records `cudnn_conv_fp32_precision` and `expected_bit_reproducible`. Identical files are expected on the same GPU model, driver, and library versions. Nobody has yet verified on a GPU that the files are identical, or that the run gets through its first steps with these switches: the paper config has not been started on CUDA, and no GPU was available when this was written. Check both on the cluster before the paper's numbers rest on them. On a GPU node (for example under `srun --gres=gpu:1`), this one command starts the paper config for 10 steps twice, with fresh output directories, and prints `identical` when the two runs wrote the same losses and the same checkpoint SHA-256 (it stops at the first error, for instance if PyTorch refuses an operation under deterministic algorithms):

```bash
for r in a b; do uv run python scripts/vision/train/run_vision_train.py config/vision/train/run_vision_train/resnet18_cifar10_sgd.json --steps=10 --saves=1 --out_dir=data/outputs/vision/cuda_check/$r || exit 1; done && uv run python -c "import json; r = [json.load(open(f'data/outputs/vision/cuda_check/{x}/train.json')) for x in 'ab']; f = lambda d: (d['loss'], [c['files'] for c in d['checkpoints']]); print('identical' if f(r[0]) == f(r[1]) else 'DIFFERENT', r[0]['loss'][:3])"
```

The run is skipped, and `train.json` is deleted before a rerun, by the rules in [`scripts/README.md`](../README.md); the run key also covers the torchvision version.

`train.json` holds `config`, `expected_bit_reproducible`, `environment`, `run_key`, `torchvision_version`, `cudnn_conv_fp32_precision`, `data`, `parameters` (11,181,642 elements), `loss` and `learning_rate` (one entry per step; the loss is before that step's update), and `checkpoints` (each file's size and SHA-256).

## Compare stage

There is no vision compare script: a vision run uses [the LLM compare stage](../llm/README.md#comparerun_comparepy), which reads either kind of `train.json`, and the configs under `config/vision/compare/run_compare/` differ from the LLM ones only in the paths. Its sections, `archive_checks`, `bf16_cast`, `tar_zstd`, and `dtypes` mean what the LLM README says, with roles `weight` and `momentum`. For a vision run it adds one field to each checkpoint, `weight_parameters`: the `max_abs_err` of the `weight` rows of `quant8-linear/1` and `quant8-log/1` (`quant8`) and of the bfloat16 cast (`bf16_cast`) over the 62 trained parameters only (`tensors`, `elements`). The same code computes them on those tensors alone: `jabara.bench.compare` with the quantizers, and `bf16_cast`. A language-model `compare.json` has no such field. One change was made to the shared code before that: the bfloat16 cast takes the float32 weights, where it took every `weight` tensor.

The `tar | zstd` baseline is a tar of `model.safetensors` and `optimizer.pt` with modification time, owner, and group zeroed, compressed by the `zstd` command at levels 3 and 19 with `-T<threads>`; two runs on identical checkpoint bytes report the same sizes.
