% translated-from: blob 49b1902f9da7
# 非可逆なコーデックを明示的に選び、記録された誤差を読む

Jabara は既定で可逆圧縮を行う。非可逆なコーデック（`quant8-linear/1` または `quant8-log/1`）を明示的に選ぶと、浮動小数点テンソルは 8 ビットのコードとして保存されるため、復元したテンソルは元の値に近いものの完全には一致しない。非可逆に保存したオプティマイザ状態から学習を再開しても、元の学習をビット単位で同一に再現することはできない。このガイドを進める前に、役割ごとのコーデック選択を確認しておく（{doc}`choose-codecs` を参照）。

## 始める前に

空のディレクトリを用意する。[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこに保存して実行する。{doc}`../getting-started/tutorial` と同じく `torch` extra と `safetensors` が必要であり、実行すると例で使う `checkpoint-1000/` が作られる。

```console
$ python make_checkpoint.py
```

## `allow_lossy` で明示的に選ぶ

明示的な許可なしで非可逆なコーデックを選ぶ Assigner を渡すと、書き込み時に `LossyNotAllowedError` が発生し、出力先にアーカイブは作られない。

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

非可逆なコーデックを許可するには `allow_lossy=True` を渡す。可逆なコーデックが割り当てられたテンソルは可逆のまま保存される。この例では、`step` のテンソルは `bytegroup-zstd/1` のままである。

```{testcode}
save_state(state, "lossy.jbr", assign=assigner, allow_lossy=True)
```

ほかの関数、アダプタ、コマンドでの扱いは次のとおりである。

- `compress_file`、`compress_dir`、`write_archive` は、`allow_lossy` と `assign` を受け取る。
- `jabara.hf.attach(trainer, assign=..., allow_lossy=True)` の設定は、そのトレーナが保存するすべてのチェックポイントに適用される。`allow_lossy` を省くと、エラーは `Trainer.train` の呼び出し元へそのまま伝わる。
- `JabaraCheckpointIO` には `allow_lossy` がなく、非可逆なテンソルを書き出すことはない。
- `jabara compress` では非可逆なコーデックを選べない。
- `jabara bench` はアーカイブを書き出さないため、明示的な許可なしで非可逆な候補を実行する。`bench` の結果に非可逆な行が出ても、`compress` がそのコーデックを受け付けるわけではない。

## 二つのコーデックの誤差の上限

どちらのコーデックもチャンクごとに独立して量子化し、浮動小数点の dtype（`float16`、`bfloat16`、`float32`、`float64`）を必要とする。復号は決定的であり、同じペイロードはどのマシンでも同じバイト列に復号される。一方、`quant8-log/1` の符号化ではプラットフォームの `log` と `exp` を使ってテーブルを作るため、プラットフォームによって結果が異なることがある。同じ入力でもペイロードやファイルが異なる場合がある。NaN や無限大を含むチャンク、あるいは値の範囲が `float64` からあふれるチャンクでは、値を丸め込まずに `NonFiniteError` を発生させる。

- `quant8-linear/1` は、チャンクの最小値と最大値の間に最大 256 段階を等間隔に配置する。誤差の上限はチャンク全体の値の範囲で決まるため、大きな値が一つ混ざると、同じチャンク内の小さな値すべての誤差が大きくなる。
- `quant8-log/1` は、絶対値の対数に対して段階を等間隔に配置し、符号とちょうど 0 の値は別に保存する。誤差の上限は各値の絶対値に応じて変わるため、小さな値の誤差はその値に対して小さいまま保たれる。

正確な誤差の上限とペイロードのレイアウトは {doc}`../reference/codecs` を参照する。

## 記録された誤差を読む

非可逆なテンソルを書き出す際、書き出し側は各チャンクを一度復号して入力と比べ、テンソル全体での絶対差の最大値を `max_abs_err` として記録する。可逆なテンソルでは `None` が記録される。`max_abs_err` はそのテンソル自身の単位で表されるため、比較するときはそのテンソル自身のスケールを基準にする。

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

最後の行から、`max_abs_err` が保存したテンソルと復元したテンソルの実測差に一致することが分かる。`jabara ls --json` はテンソルごとに `lossless` と `max_abs_err` を出力するが、`jabara ls` のテキスト出力には含まれない。`jabara bench` は非可逆な行に `max_abs_err=<value>` を出力し、テンソルがビット単位で同一に復号されない行に `NOT EXACT` を付ける。

## `verify` が検査すること

非可逆なテンソルでは、各チャンクのチェックサムは元のバイト列ではなく復号したバイト列の CRC-32 である。`Archive.verify()` と `jabara verify` は、すべてのチャンクを復号してこのチェックサムを検査する。検査に通れば、アーカイブが壊れておらず、書き出し側が測った値どおりに復号できることが確認できる。元の値はアーカイブに残らないため、元の入力との近さはこの検査では分からない。元の入力との差を確認するには、記録された `max_abs_err` を読む。

```{testcode}
with Archive.open("lossy.jbr") as archive:
    archive.verify()
```
