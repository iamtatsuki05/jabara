# Vision experiments

English / [日本語](README_JA.md)

The paper also evaluates Jabara on a small vision network. `train/run_vision_train.py` trains torchvision's `resnet18` with SGD and momentum, saving checkpoints in the same layout as the LLM pipeline. The compare stage reuses the LLM compare script, [`llm/compare/run_compare.py`](../llm/README.md#comparerun_comparepy), with a vision config. It differs from the language-model run in three ways: it reads either kind of `train.json`, its bfloat16 cast converts only float32 weights, and each vision checkpoint adds a `weight_parameters` field. The vision numbers come from the same code as the language-model numbers. Run both stages from the repository root.

| Variant | Device | Description |
|---|---|---|
| `smoke_cpu` | CPU | 16 random 32 by 32 images, 3 steps of batch 4, 3 checkpoints. Both stages take about two minutes. |
| `resnet18_cifar10_sgd` | CUDA | The paper's run: CIFAR-10, 300 steps, 3 checkpoints, on one GPU of the lab cluster (RTX 3090). |

```bash
uv run python scripts/vision/train/run_vision_train.py config/vision/train/run_vision_train/smoke_cpu.json
uv run python scripts/llm/compare/run_compare.py config/vision/compare/run_compare/smoke_cpu.json
```

Run the paper chain as follows. The first command downloads and checks CIFAR-10 (163 MB):

```bash
uv run python scripts/vision/train/run_vision_train.py config/vision/train/run_vision_train/resnet18_cifar10_sgd.json
uv run python scripts/llm/compare/run_compare.py config/vision/compare/run_compare/resnet18_cifar10_sgd.json
```

The compare stage requires the `zstd` command-line tool on `PATH`, as described in the LLM README.

After the language-model stages finish, the paper's report reads this vision run for the four `vision-*` keys (`vision-num-checkpoints`, `vision-ratio-whole-best-codec`, `vision-ratio-whole-best`, `vision-ratio-whole-zstd`) and nothing else. The vision run is excluded from every table and pooled key. Its `compare` stage must use the same `threads` and `repeats` as the language-model compares and run on the same machine at the same commit. Run the report step last (see [`llm/README.md`](../llm/README.md#reportrun_reportpy)):

```bash
uv run python scripts/llm/report/run_report.py config/llm/report/run_report/paper.json
```

## train/run_vision_train.py

This stage trains `torchvision.models.resnet18(weights=None, num_classes=10)` in FP32 with `torch.optim.SGD` (momentum `momentum`, L2 `weight_decay` on every parameter) at a constant learning rate `lr`. Using no learning-rate schedule keeps every checkpoint delta under identical conditions, matching the constant learning rate in the language-model runs. The paper config sets `lr` to 0.01, momentum to 0.9, and batch size to 128. The rate 0.01 was picked from three candidates in a short check rather than tuned for accuracy. A CPU check with the paper config (300 steps, seed 0, `--device=cpu`) produced these mean losses across steps 91 to 100, 191 to 200, and 281 to 300 (loss at initialization is 2.30, ln 10):

| `lr` | steps 91-100 | steps 191-200 | steps 281-300 | largest loss |
|---|---|---|---|---|
| 0.01 | 1.60 | 1.34 | 1.24 | 2.53 |
| 0.05 | 1.76 | 1.51 | 1.52 | 3.06 |
| 0.1 | 2.18 | 1.83 | 1.65 | 10.97 |

Because this check covers one seed and 0.77 of an epoch, it shows only that 0.01 trains stably over the configured steps: its loss drops without spiking, whereas 0.1 reaches a loss of 11 (cause not investigated). It does not prove 0.01 is optimal. `train.json` records each step's rate in `learning_rate`. Training uses cross-entropy loss with no augmentation, no validation, and no gradient clipping.

The script makes one change to the model: it replaces `AdaptiveAvgPool2d((1, 1))` with `AvgPool2d(1)`. On 32 by 32 inputs, layer 4 outputs a 1 by 1 feature map, so both layers act as the identity and produce the same `state_dict` and outputs (a test verifies that outputs match bit for bit). This swap is required because PyTorch refuses the backward pass of `AdaptiveAvgPool2d` on CUDA when deterministic algorithms are enabled.

At `saves` evenly spaced steps, the stage writes `<out_dir>/step-NNNNNN/model.safetensors` and `<out_dir>/step-NNNNNN/optimizer.pt` using the LLM stage's checkpoint code, then writes `<out_dir>/train.json` at the end. `jabara compress <out_dir>/step-NNNNNN` and `jabara bench` read these directories like any other checkpoint.

### Roles

`jabara ls` lists the same roles as for the official ImageNet example ([`integrations/pytorch_imagenet`](../integrations/pytorch_imagenet/README.md)), minus `best_acc1`. Each tensor group in a `resnet18` checkpoint maps as follows:

| Tensor | File | Count | Dtype | Role |
|---|---|---|---|---|
| Convolution and linear weights, BatchNorm `weight` and `bias` | `model.safetensors` | 62 | float32 | `weight` |
| BatchNorm `running_mean` and `running_var` | `model.safetensors` | 40 | float32 | `weight` |
| BatchNorm `num_batches_tracked` | `model.safetensors` | 20 | int64 | `weight` |
| `momentum_buffer` of each parameter | `optimizer.pt` | 62 | float32 | `momentum` |
| Anything else (`other`) | | 0 | | |

The `weight` role of a ResNet checkpoint therefore combines three tensor types: 62 trained parameters (11,181,642 elements, 44,726,568 bytes), 40 BatchNorm running statistics (38,400 bytes), and 20 step counters (160 bytes), totaling 44,765,128 bytes. The `weight` rows of the lossy sections (`quant8` and `bf16_cast`) report the maximum error across all of them. For a vision run, that maximum includes the running statistics, which are not updated by gradient descent and have larger magnitudes than most parameters. At step 3 of `smoke_cpu`, `quant8-linear/1` reports 0.0616 for the full row versus 0.0078 over the parameters alone, and `bf16_cast` reports 0.1168 versus 0.0068. To read the error over trained parameters alone, check `weight_parameters` in each checkpoint of `compare.json`, described under Compare stage.

Everything in `model.safetensors` belongs to the model's `state_dict`, which loading requires to restore the exact model, and Jabara assigns `weight` to every tensor in a safetensors file. Although running statistics are not trained by gradient, they are float tensors that the loader must restore bit for bit. `num_batches_tracked` is a step counter (verified by test) taking 160 bytes out of the 44.8 MB model file. Because it is integer rather than float, every compare candidate encodes it with `zstd/1` (8 bytes become 17), adding 180 bytes to every candidate's `weight` row. The compare stage's bfloat16 cast converts only float32 weights, and `dtypes` in `compare.json` lists both `float32` and `int64` under `weight`. `OptimizerSchema` assigns `momentum` to the momentum buffers. SGD keeps no step counter, so no `step` role exists. The test `test_checkpoint_tensors_have_the_documented_roles` checks these assignments.

### Data

Training uses the Python archive of CIFAR-10 (50,000 training images, 32 by 32, 10 classes; Krizhevsky, "Learning Multiple Layers of Features from Tiny Images", 2009): `https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz`, SHA-256 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`. The dataset page states no license and asks users to cite the technical report. No dataset files are committed. When the archive is missing, `run_vision_train.py` downloads it to `data/raw/cifar10/`, verifies its SHA-256 against `data.sha256` in the config (before torchvision's own MD5 check), and only then passes it to `torchvision.datasets.CIFAR10` to extract and read. A download that fails verification is deleted. `train.json` records both the archive SHA-256 and the SHA-256 of the image and label bytes used in training. The `smoke_cpu` config generates synthetic images from the seed instead (`data.kind` set to `synthetic`).

Each step draws `batch_size` images without replacement from a generator seeded by `(seed, step)`, so a step's batch never depends on earlier steps. Images are scaled to [0, 1] and normalized with the standard CIFAR-10 channel means and standard deviations defined as constants in the code. Training uses no data-loader workers and no augmentation.

### Reproducibility

- CPU: two runs of the same config write identical losses and identical checkpoint files. `test_training_on_cpu_is_reproducible` checks this property.
- CUDA: the run enables the same switches as the LLM stage (`torch.use_deterministic_algorithms`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.benchmark = False`, `cudnn.deterministic = True`, FP32 matmul precision `highest`) and adds `torch.backends.cudnn.conv.fp32_precision = "ieee"`. On an RTX 3090, cuDNN defaults to TF32 for FP32 convolutions even when matmul precision is `highest`, so leaving that default active would not run true FP32. `train.json` records `cudnn_conv_fp32_precision` and `expected_bit_reproducible`. Identical files are expected on the same GPU model, driver, and library versions, though this has not yet been verified on a GPU: the paper config has not run on CUDA, and no GPU was available when this was written. Verify both determinism and error-free execution on the cluster before relying on paper numbers. On a GPU node (for example under `srun --gres=gpu:1`), run this command to execute the paper config for 10 steps twice into fresh output directories. It prints `identical` when both runs produce the same losses and checkpoint SHA-256 hashes, and stops on the first error (such as a deterministic-algorithm refusal from PyTorch):

```bash
for r in a b; do uv run python scripts/vision/train/run_vision_train.py config/vision/train/run_vision_train/resnet18_cifar10_sgd.json --steps=10 --saves=1 --out_dir=data/outputs/vision/cuda_check/$r || exit 1; done && uv run python -c "import json; r = [json.load(open(f'data/outputs/vision/cuda_check/{x}/train.json')) for x in 'ab']; f = lambda d: (d['loss'], [c['files'] for c in d['checkpoints']]); print('identical' if f(r[0]) == f(r[1]) else 'DIFFERENT', r[0]['loss'][:3])"
```

Skip and rerun behavior follows [`scripts/README.md`](../README.md), with `run_key` also covering the torchvision version.

`train.json` records `config`, `expected_bit_reproducible`, `environment`, `run_key`, `torchvision_version`, `cudnn_conv_fp32_precision`, `data`, `parameters` (11,181,642 elements), `loss` and `learning_rate` (one entry per step, with loss measured before that step's update), and `checkpoints` (each file's size and SHA-256).

## Compare stage

There is no separate vision compare script. Vision runs reuse [the LLM compare stage](../llm/README.md#comparerun_comparepy), which reads either kind of `train.json`. The configs under `config/vision/compare/run_compare/` differ from the LLM configs only in their paths. Sections, `archive_checks`, `bf16_cast`, `tar_zstd`, and `dtypes` follow the LLM README with roles `weight` and `momentum`. For vision runs, each checkpoint adds `weight_parameters`: the `max_abs_err` of the `weight` rows for `quant8-linear/1` and `quant8-log/1` (`quant8`) and for `bf16_cast` over the 62 trained parameters only (along with `tensors` and `elements`). The same `jabara.bench.compare` and `bf16_cast` code computes these values on those tensors alone. Language-model `compare.json` files omit this field. As part of sharing the compare stage, `bf16_cast` was updated to convert only float32 weights rather than every `weight` tensor.

The `tar | zstd` baseline archives `model.safetensors` and `optimizer.pt` with modification time, owner, and group zeroed, then compresses the tar stream with `zstd` at levels 3 and 19 using `-T<threads>`. Identical checkpoint bytes always yield identical compressed sizes.
