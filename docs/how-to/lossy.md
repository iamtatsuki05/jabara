# Opt in to a lossy codec and read the recorded error

Jabara compresses losslessly by default. When you opt in to a lossy codec (`quant8-linear/1` or `quant8-log/1`), Jabara stores each float tensor as 8-bit codes, so the restored tensor is close to the original but not equal to it. Resuming training from lossy optimizer state does not reproduce the original run bit for bit. Before following this guide, make sure you can pick codecs per role (see {doc}`choose-codecs`).

## Before you start

Start in an empty directory. Save [make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) there and run it. Like the {doc}`../getting-started/tutorial`, this script requires the `torch` extra and `safetensors`, and it writes `checkpoint-1000/` for the examples below.

```console
$ python make_checkpoint.py
```

## Opt in with `allow_lossy`

If an assigner selects a lossy codec without an explicit opt-in, writing raises `LossyNotAllowedError` and creates no archive at the destination path.

```{testsetup}
import runpy

runpy.run_path(f"{SNIPPETS}/make_checkpoint.py")
```

```{testcode}
import os

import torch

from jabara.assign import CodecChoice, RoleAssigner
from jabara.errors import LossyNotAllowedError
from jabara.torch import save_state

state = torch.load("checkpoint-1000/optimizer.pt", weights_only=True)
assigner = RoleAssigner(
    {"adam_m": CodecChoice(codec_id="quant8-linear/1"), "adam_v": CodecChoice(codec_id="quant8-log/1")}
)
try:
    save_state(state, "lossy.jbr", assign=assigner)
except LossyNotAllowedError as error:
    print(error)
print(os.path.exists("lossy.jbr"))
```

```{testoutput}
tensor 'state/0/exp_avg': codec quant8-linear/1 is lossy
False
```

Pass `allow_lossy=True` to allow lossy codecs. Any tensor assigned a lossless codec stays lossless. In this example, the `step` tensors keep `bytegroup-zstd/1`.

```{testcode}
save_state(state, "lossy.jbr", assign=assigner, allow_lossy=True)
```

Other entry points handle lossy opt-in as follows:

- `compress_file`, `compress_dir`, and `write_archive` accept `allow_lossy` and `assign`.
- `jabara.hf.attach(trainer, assign=..., allow_lossy=True)` applies to every checkpoint saved by that trainer. If you omit `allow_lossy`, the error propagates out of `Trainer.train`.
- `JabaraCheckpointIO` does not accept `allow_lossy` and never writes a lossy tensor.
- `jabara compress` cannot select a lossy codec.
- `jabara bench` runs lossy candidates without an opt-in because it writes no archive. A lossy row in `bench` output does not mean `compress` accepts that codec.

## What the two codecs bound

Both codecs quantize each chunk independently and require a float dtype (`float16`, `bfloat16`, `float32`, or `float64`). Decoding is deterministic. The same payload decodes to the same bytes on every machine. Encoding with `quant8-log/1` can vary across platforms because it builds its table with the platform's `log` and `exp`, so the same input can produce a different payload and a different file. If a chunk contains NaN, an infinity, or a value range that overflows `float64`, encoding raises `NonFiniteError` instead of clamping values.

- `quant8-linear/1` places up to 256 levels evenly between the chunk's minimum and maximum. Because the error bound depends on the chunk's full range, one large value raises the error for every small value in that chunk.
- `quant8-log/1` places levels evenly on the logarithm of the magnitude and stores the sign and exact zeros separately. Because the error bound scales with each value's magnitude, small values keep small errors relative to their size.

See {doc}`../reference/codecs` for the exact bounds and payload layouts.

## Read the recorded error

When writing a lossy tensor, the writer decodes each chunk once, compares it with the input, and stores the largest absolute difference over the tensor as `max_abs_err`. Lossless tensors store `None`. Because `max_abs_err` uses the tensor's own units, compare it with that tensor's scale rather than with another tensor.

```{testcode}
from jabara.container import Archive
from jabara.torch import load_state

restored = load_state("lossy.jbr")
with Archive.open("lossy.jbr") as archive:
    for stat in archive.stats()[:3]:
        print(stat.meta.name, stat.codec, stat.lossless, stat.max_abs_err is None)
    stat = archive.stats()[1]

difference = (restored["state"][0]["exp_avg"].double() - state["state"][0]["exp_avg"].double()).abs().max()
print(float(difference) == stat.max_abs_err)
```

```{testoutput}
state/0/step bytegroup-zstd/1 True True
state/0/exp_avg quant8-linear/1 False False
state/0/exp_avg_sq quant8-log/1 False False
True
```

The last line confirms that `max_abs_err` equals the measured difference between the saved and restored tensors. `jabara ls --json` includes `lossless` and `max_abs_err` for each tensor, whereas the text output of `jabara ls` omits them. On a lossy row, `jabara bench` prints `max_abs_err=<value>` and marks the row `NOT EXACT` when its tensors do not decode bit for bit.

## What `verify` checks

For a lossy tensor, each chunk's checksum is the CRC-32 of its decoded bytes rather than the original bytes. `Archive.verify()` and `jabara verify` decode every chunk and check that checksum. A passing check confirms that the archive is intact and decodes to the values measured by the writer. It cannot tell how close those values are to the original input because the archive does not store the original. Read the recorded `max_abs_err` for that.

```{testcode}
with Archive.open("lossy.jbr") as archive:
    archive.verify()
```
