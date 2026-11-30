% translated-from: blob 8d43abdc67ba
# 非可逆なコーデックを明示的に選び、記録された誤差を読む

Jabara は、明示的に許可しない限り可逆である。非可逆なコーデック（`quant8-linear/1` または `quant8-log/1`）は浮動小数点テンソルを 8 ビットのコードとして保存するので、復元したテンソルは保存したテンソルに近いが、等しくはない。非可逆に保存したオプティマイザ状態から学習を再開すると、保存した学習をそのまま続けた場合とビット単位で同一にはならない。このガイドは、役割ごとにコーデックを選べることを前提にする（{doc}`choose-codecs` を参照）。

## 始める前に

空のディレクトリで始める。[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこに保存して実行する。{doc}`../getting-started/tutorial` と同じく、`torch` extra と `safetensors` が必要である。このスクリプトは、例で使う `checkpoint-1000/` を書き出す。

```console
$ python make_checkpoint.py
```

## `allow_lossy` で明示的に選ぶ

非可逆なコーデックを選ぶ Assigner を使うと、書き込みで `LossyNotAllowedError` が発生し、最終的な名前のアーカイブは作られない。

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

選択を確定するには `allow_lossy=True` を渡す。非可逆なコーデックで符号化しないテンソルは、可逆のままである。この例では、`step` のテンソルは `bytegroup-zstd/1` のままである。

```{testcode}
save_state(state, "lossy.jbr", assign=assigner, allow_lossy=True)
```

ほかの関数、アダプタ、コマンドでの明示的な許可の扱いは次のとおりである。

- `compress_file`、`compress_dir`、`write_archive` は、`allow_lossy` と `assign` を受け取る。
- `jabara.hf.attach(trainer, assign=..., allow_lossy=True)` の指定は、すべてのチェックポイントに適用される。`allow_lossy` を渡さないと、エラーは `Trainer.train` の呼び出し元まで伝わる。
- `JabaraCheckpointIO` には `allow_lossy` がなく、非可逆なテンソルを書き出すことはない。
- `jabara compress` では、非可逆なコーデックを選べない。
- `jabara bench` はアーカイブを書き出さないので、明示的な許可なしに非可逆な候補を実行する。非可逆なコーデックの行があるからといって、`compress` がそのコーデックを受け付けるわけではない。

## 二つのコーデックの誤差の上限

どちらのコーデックもチャンクごとに独立に量子化し、浮動小数点の dtype（`float16`、`bfloat16`、`float32`、`float64` のいずれか）を必要とする。復号は決定的で、同じペイロードはどのマシンでも同じバイト列に復号される。一方、`quant8-log/1` の符号化結果はプラットフォームによって異なることがある。テーブルをプラットフォームの `log` と `exp` で作るからである。そのため、同じ入力から異なるペイロードができ、ファイルも異なるものになることがある。NaN や無限大を含むチャンクと、値の範囲が `float64` からあふれるチャンクでは、`NonFiniteError` が発生する。値を範囲内に収め直すことはしない。

- `quant8-linear/1` は、チャンクの最小値と最大値の間に、最大 256 段階を等間隔に置く。誤差の上限はチャンクの値の範囲で決まるので、チャンクに大きな値が一つあると、同じチャンクの小さな値すべての誤差が大きくなる。
- `quant8-log/1` は、絶対値の対数に対して段階を等間隔に置き、符号とちょうど 0 の値は別に保存する。誤差の上限は値の絶対値に応じて大きくなるので、小さな値の誤差は、その値に比べて小さいままである。

正確な上限とペイロードのレイアウトは {doc}`../reference/codecs` にある。

## 記録された誤差を読む

書き出し側は、非可逆な各チャンクを一度復号して入力と比べ、テンソル全体での絶対差の最大値を `max_abs_err` として保存する。可逆なテンソルでは `None` を保存する。この値はそのテンソル自身の単位で表されるので、ほかのテンソルの値とではなく、そのテンソルのスケールと比べる。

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

最後の行から、`max_abs_err` が、保存したテンソルと復元したテンソルの差を実際に測った値と等しいことが分かる。`jabara ls --json` もテンソルごとに同じフィールド `lossless` と `max_abs_err` を出力するが、`jabara ls` のテキスト出力には含まれない。`jabara bench` は非可逆なコーデックの行に `max_abs_err=<value>` を出力し、その行のテンソルがビット単位で同一に復号されないときは、行に `NOT EXACT` と表示する。

## `verify` が検査すること

非可逆なテンソルでは、各チャンクのチェックサムは、元のバイト列ではなく復号したバイト列の CRC-32 である。`Archive.verify()` と `jabara verify` は、すべてのチャンクを復号してこのチェックサムを検査する。検査に通れば、アーカイブは壊れておらず、書き出し側が測った値に復号できる。その値が元の値にどれだけ近いかは、この検査では分からない。アーカイブは元の値を持たないからである。それは記録された `max_abs_err` から分かる。

```{testcode}
with Archive.open("lossy.jbr") as archive:
    archive.verify()
```
