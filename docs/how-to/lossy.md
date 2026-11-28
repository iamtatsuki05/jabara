# Opt in to a lossy codec and read the recorded error

This guide shows how to store some tensors with a lossy codec, how to find the error that the archive records, and what `verify` tells you about a lossy tensor. It assumes that you can pick codecs per role (see {doc}`choose-codecs`).

Jabara is lossless unless you ask. A lossy codec (`quant8-linear/1` or `quant8-log/1`) stores a float tensor as 8-bit codes, so the restored tensor is close to the saved one but not equal to it. Because a resumed run then starts from different optimizer state, it is not a bit-exact continuation of the run that saved it.

## Before you start

This guide works on its own, in an empty directory. Save [make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) there, as in the {doc}`../getting-started/tutorial`, and run it. It writes `checkpoint-1000/`, the checkpoint that the examples use, and needs the `torch` extra and `safetensors`, as in the tutorial.

```console
$ python make_checkpoint.py
```

## Opt in with `allow_lossy`

An assigner that picks a lossy codec makes the write raise `LossyNotAllowedError`, and no archive appears under the final name:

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

Pass `allow_lossy=True` to confirm the choice. Every tensor that no lossy codec codes stays lossless. Here the `step` tensors keep `bytegroup-zstd/1`:

```{testcode}
save_state(state, "lossy.jbr", assign=assigner, allow_lossy=True)
```

The same opt-in exists in the other entry points:

- `compress_file`, `compress_dir`, and `write_archive` take `allow_lossy` and `assign`.
- `jabara.hf.attach(trainer, assign=..., allow_lossy=True)` applies it to every checkpoint. Without `allow_lossy`, the error propagates out of `Trainer.train`.
- `JabaraCheckpointIO` has no `allow_lossy`. It never writes a lossy tensor.
- The `jabara compress` command cannot pick a lossy codec.
- `jabara bench` runs lossy candidates without an opt-in, because it writes no archive. A row for a lossy codec does not mean that `compress` accepts it.

## What the two codecs bound

Both codecs quantize each chunk of a tensor on its own and need a float dtype (`float16`, `bfloat16`, `float32`, or `float64`). They are deterministic: the same payload decodes to the same bytes on every machine. That is a property of decoding: `quant8-log/1` builds its table with the platform's `log` and `exp`, so the same input can give a different payload, and a different file, on another platform. Each payload still decodes to the same bytes everywhere. A chunk with NaN, an infinity, or a value range that overflows `float64` raises `NonFiniteError`. Nothing is clamped.

- `quant8-linear/1` places up to 256 levels evenly between the chunk's minimum and maximum. The error bound depends on the chunk's range, so one large value in a chunk raises the error of all its small values.
- `quant8-log/1` places levels evenly on the logarithm of the magnitude, and stores the sign and exact zeros separately. The error bound grows with each value's magnitude, so a small value's error stays small next to the value.

{doc}`../reference/codecs` gives the exact bounds and the payload layouts.

## Read the recorded error

The writer decodes each lossy chunk once, compares it with the input, and stores the largest absolute difference over the tensor as `max_abs_err`. A lossless tensor stores `None`. The value is an absolute difference in the tensor's own units, so compare it with the tensor's scale, not with a number from another tensor:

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

The last line shows that `max_abs_err` is the measured difference between the saved and the restored tensor. The same fields are in `jabara ls --json` (`lossless` and `max_abs_err` for each tensor). The text output of `jabara ls` does not show them. `jabara bench` prints `max_abs_err=<value>` on a row whose codec is lossy, and marks the row `NOT EXACT` when its tensors do not decode bit for bit.

## What `verify` checks

For a lossy tensor, the checksum of each chunk is the CRC-32 of the decoded bytes, not of the original bytes. `Archive.verify()` and `jabara verify` decode every chunk and check that checksum. A pass tells you that the archive is intact and decodes to the values that the writer measured. It does not tell you how close those values are to the original, because the archive does not hold the original. The recorded `max_abs_err` answers that question.

```{testcode}
with Archive.open("lossy.jbr") as archive:
    archive.verify()
```
