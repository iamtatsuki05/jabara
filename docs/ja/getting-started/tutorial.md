% translated-from: blob 95d09530547d
# チュートリアル: チェックポイントを圧縮して復元する

このチュートリアルでは、小さなチェックポイントのディレクトリを `jabara` コマンドで圧縮し、中身を確認し、検証し、復元する。そのあと、`save_state` と `load_state` を使って、同じことを Python から行う。

有効な仮想環境に `torch` extra 付きでインストールした Jabara（{doc}`installation` を参照）と、`safetensors` パッケージが必要である。`safetensors` は、以下のチェックポイント用スクリプトがモデルの重みを書き出すのに使う。同じ環境にインストールする。

```console
$ pip install safetensors
```

環境を `uv sync` で作った場合、uv の環境には `pip` がないので、代わりに `uv pip install safetensors` を実行する。

## チェックポイントのディレクトリを作る

空のディレクトリで、次のスクリプトを `make_checkpoint.py` として保存する（クローンでは `docs/_snippets/make_checkpoint.py`、[GitHub](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) でも読める）。このスクリプトは、256 × 256 の線形層二つからなる小さなモデルを、シードを固定して AdamW で 3 ステップ学習させる。そして、重み、オプティマイザ状態、`Trainer` の状態を、Hugging Face の `Trainer` のチェックポイントと同じ名前の三つのファイルに書き出す。

```{literalinclude} ../../_snippets/make_checkpoint.py
:language: python
```

実行する。

```console
$ python make_checkpoint.py
```

これで、`model.safetensors`、`optimizer.pt`、`trainer_state.json` を含む `checkpoint-1000` ディレクトリができた。

## ディレクトリを圧縮する

```console
$ jabara compress checkpoint-1000
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
checkpoint-1000/optimizer.pt.jbr: ... -> ... bytes (...% of original)
```

各行には、新しいアーカイブの名前、圧縮前と圧縮後のテンソルのバイト数、元のサイズに対する保存サイズの割合が並ぶ。

`model.safetensors` と `optimizer.pt` は削除されている。Jabara は、両方のアーカイブを書き出して検証してから、これらを削除した。`trainer_state.json` は変わらない。ディレクトリに対する `jabara compress` が対象にするのは、`*.safetensors` ファイルと `optimizer.pt` だけだからである。

## アーカイブの中身を確認する

```console
$ jabara ls checkpoint-1000
checkpoint-1000/model.safetensors.jbr: 4 tensors, ... -> ... bytes (...% of original)
  0.bias float32 [256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
  0.weight float32 [256, 256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
  2.bias float32 [256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
  2.weight float32 [256, 256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
checkpoint-1000/optimizer.pt.jbr: 12 tensors, ... -> ... bytes (...% of original)
  state/0/step float32 [] step bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/0/exp_avg float32 [256, 256] adam_m bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/0/exp_avg_sq float32 [256, 256] adam_v bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/1/step float32 [] step bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/1/exp_avg float32 [256] adam_m bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/1/exp_avg_sq float32 [256] adam_v bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/2/step float32 [] step bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/2/exp_avg float32 [256, 256] adam_m bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/2/exp_avg_sq float32 [256, 256] adam_v bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/3/step float32 [] step bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/3/exp_avg float32 [256] adam_m bytegroup-zstd/1 ... -> ... bytes (...% of original)
  state/3/exp_avg_sq float32 [256] adam_v bytegroup-zstd/1 ... -> ... bytes (...% of original)
```

Jabara は、状態の中での位置から、各テンソルに `weight` や `adam_m` といった役割を付ける。Assigner が各テンソルのコーデックを選び、Assigner を指定しなければ `DefaultAssigner` が使われる。テンソルの行には、名前、dtype、形状、役割、コーデックが順に並ぶ。safetensors ファイルのテンソルの役割は、すべて `weight` である。オプティマイザ状態では、`exp_avg` の役割が `adam_m`、`exp_avg_sq` の役割が `adam_v` になる。これらのテンソルはすべて `float32` なので、既定の Assigner は、どれにも `bytegroup-zstd/1` を選んだ。

## アーカイブを検証する

```console
$ jabara verify checkpoint-1000
ok checkpoint-1000/model.safetensors.jbr
ok checkpoint-1000/optimizer.pt.jbr
```

`verify` はすべてのチャンクを復号し、CRC-32 を検査する。アーカイブが壊れていると、`jabara: <message>` を出力して終了ステータス 1 で終了する。

## ディレクトリを復元する

```console
$ jabara decompress checkpoint-1000
checkpoint-1000/model.safetensors
checkpoint-1000/optimizer.pt
```

`model.safetensors` は、スクリプトが書いたファイルとバイト単位で同一である。`optimizer.pt` には、同じ入れ子の状態が、すべてのテンソルで同じビットのまま入っている。ファイルのバイト列は異なることがある。`torch.save` がファイルを書き直すからである。アーカイブは削除される。`compress` または `decompress` に `--keep` を付けると、入力のファイルを残せる。

## 同じことを Python で行う

`save_state` は、テンソルと単純な値からなる入れ子の状態を、アーカイブに書き出す。`optimizer.pt` からオプティマイザ状態を読み込み、保存する。

```{testsetup}
import runpy

runpy.run_path(f"{SNIPPETS}/make_checkpoint.py")
```

```{testcode}
import torch
from jabara.torch import save_state

state = torch.load("checkpoint-1000/optimizer.pt", weights_only=True)
info = save_state(state, "optimizer.jbr")
print(info.path)
```

```{testoutput}
optimizer.jbr
```

アーカイブを開いて、中身の確認と検証を行う。`stats()` はテンソルごとに一つの要素を返し、`verify()` はチェックサムが一致しないチャンクがあると、エラーを発生させる。

```{testcode}
from jabara.container import Archive

with Archive.open("optimizer.jbr") as archive:
    archive.verify()
    for stat in archive.stats():
        print(stat.meta.name, stat.meta.role, stat.codec)
```

```{testoutput}
state/0/step step bytegroup-zstd/1
state/0/exp_avg adam_m bytegroup-zstd/1
state/0/exp_avg_sq adam_v bytegroup-zstd/1
state/1/step step bytegroup-zstd/1
state/1/exp_avg adam_m bytegroup-zstd/1
state/1/exp_avg_sq adam_v bytegroup-zstd/1
state/2/step step bytegroup-zstd/1
state/2/exp_avg adam_m bytegroup-zstd/1
state/2/exp_avg_sq adam_v bytegroup-zstd/1
state/3/step step bytegroup-zstd/1
state/3/exp_avg adam_m bytegroup-zstd/1
state/3/exp_avg_sq adam_v bytegroup-zstd/1
```

`load_state` は同じ入れ子の状態を返す。保存した状態と比べる。

```{testcode}
from jabara.torch import load_state

restored = load_state("optimizer.jbr")
print(restored["param_groups"] == state["param_groups"])
print(all(
    torch.equal(restored["state"][i][key], state["state"][i][key])
    for i in state["state"]
    for key in state["state"][i]
))
```

```{testoutput}
True
True
```

復元した状態は、`torch.load` の出力と同じように、オプティマイザに読み込める。

```{testcode}
model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256))
optimizer = torch.optim.AdamW(model.parameters())
optimizer.load_state_dict(restored)
```

## 次のステップ

- {doc}`../reference/cli` には、すべてのコマンドとオプションがある。
- {doc}`../reference/codecs` には、組み込みのコーデックがある。
- {doc}`../reference/api` には、`save_state`、`load_state`、`Archive` などの Python API がある。
