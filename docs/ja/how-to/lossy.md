% translated-from: blob 520bfd0f19d6
# 非可逆なコーデックを明示的に選び、記録された誤差を読む

このガイドでは、一部のテンソルを非可逆なコーデックで保存する方法、アーカイブが記録する誤差の調べ方、非可逆なテンソルについて `verify` が何を示すかを説明する。前提は、役割ごとにコーデックを選べることである（{doc}`choose-codecs` を参照）。

Jabara は、求めない限り可逆である。非可逆なコーデック（`quant8-linear/1` または `quant8-log/1`）は、浮動小数点テンソルを 8 ビットのコードとして保存するので、復元したテンソルは保存したものに近いが、等しくはない。そのため、再開した学習は、異なるオプティマイザ状態から始まり、保存した実行をビット単位で正確に続けたものにはならない。

## 始める前に

このガイドは、空のディレクトリで、これだけで完結する。{doc}`../getting-started/tutorial` と同じように、[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこに保存して実行する。これは、例で使うチェックポイント `checkpoint-1000/` を書き出す。必要なものは、チュートリアルと同じく、`torch` extra と `safetensors` である。

```console
$ python make_checkpoint.py
```

## `allow_lossy` で明示的に選ぶ

非可逆なコーデックを選ぶ Assigner で書くと、書き込みは `LossyNotAllowedError` を発生させ、最終的な名前のアーカイブは作られない。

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

選択を確定するには、`allow_lossy=True` を渡す。非可逆なコーデックが符号化しないテンソルは、すべて可逆のままである。ここでは、`step` のテンソルが `bytegroup-zstd/1` のままである。

```{testcode}
save_state(state, "lossy.jbr", assign=assigner, allow_lossy=True)
```

ほかの関数、アダプタ、コマンドでの扱いは、次のとおりである。

- `compress_file`、`compress_dir`、`write_archive` は、`allow_lossy` と `assign` を受け取る。
- `jabara.hf.attach(trainer, assign=..., allow_lossy=True)` は、すべてのチェックポイントに適用する。`allow_lossy` がないと、エラーは `Trainer.train` の外まで伝わる。
- `JabaraCheckpointIO` には `allow_lossy` がない。非可逆なテンソルは書かない。
- `jabara compress` コマンドは、非可逆なコーデックを選べない。
- `jabara bench` は、アーカイブを書かないので、明示的な許可なしに非可逆な候補を実行する。非可逆なコーデックの行があっても、`compress` がそのコーデックを受け付けるわけではない。

## 二つのコーデックが抑える誤差

どちらのコーデックも、テンソルのチャンクごとに単独で量子化し、浮動小数点の dtype（`float16`、`bfloat16`、`float32`、`float64`）を必要とする。どちらも決定的である。同じペイロードは、どのマシンでも同じバイト列に復号される。これは復号についての性質である。`quant8-log/1` は、プラットフォームの `log` と `exp` でテーブルを作るので、同じ入力から、別のプラットフォームでは異なるペイロード、したがって異なるファイルができることがある。どのペイロードも、どこでも同じバイト列に復号される。NaN、無限大、または値の範囲が `float64` からあふれるチャンクは、`NonFiniteError` を発生させる。値を範囲内に収め直すことはしない。

- `quant8-linear/1` は、チャンクの最小値と最大値の間に、最大 256 段階を等間隔に置く。誤差の上限はチャンクの値の範囲に依存するので、チャンクに一つ大きな値があると、そのチャンクのすべての小さな値の誤差が大きくなる。
- `quant8-log/1` は、絶対値の対数の上に、段階を等間隔に置き、符号と正確なゼロは別に保存する。誤差の上限は各値の大きさに応じて大きくなるので、小さな値の誤差は、その値に比べて小さいままである。

正確な上限とペイロードのレイアウトは、{doc}`../reference/codecs` にある。

## 記録された誤差を読む

書き出し側は、非可逆な各チャンクを一度復号して入力と比較し、テンソル全体での絶対差の最大値を `max_abs_err` として保存する。可逆なテンソルには `None` が保存される。この値はテンソル自身の単位での絶対差なので、ほかのテンソルの数値とではなく、そのテンソルのスケールと比べること。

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

最後の行は、`max_abs_err` が、保存したテンソルと復元したテンソルの間で測った差であることを示している。同じフィールドは、`jabara ls --json` にもある（テンソルごとの `lossless` と `max_abs_err`）。`jabara ls` のテキスト出力には表示されない。`jabara bench` は、コーデックが非可逆な行に `max_abs_err=<value>` を出力し、そのテンソルがビット単位で同一に復号されないときは、その行に `NOT EXACT` と表示する。

## `verify` が検査すること

非可逆なテンソルでは、各チャンクのチェックサムは、元のバイト列ではなく、復号したバイト列の CRC-32 である。`Archive.verify()` と `jabara verify` は、すべてのチャンクを復号して、このチェックサムを検査する。検査に通れば、アーカイブが壊れておらず、書き出し側が測った値に復号できることが分かる。その値が元の値にどれだけ近いかは分からない。アーカイブが元の値を持たないからである。それを知るには、記録された `max_abs_err` を見る。

```{testcode}
with Archive.open("lossy.jbr") as archive:
    archive.verify()
```
