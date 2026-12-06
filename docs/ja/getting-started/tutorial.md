% translated-from: blob b499a188ffed
# チュートリアル: チェックポイントを圧縮して復元する

このチュートリアルでは、小さなチェックポイントのディレクトリを `jabara` コマンドで圧縮し、中身を確認し、検証し、復元する。そのあと、`save_state` と `load_state` を使って同じ手順を Python から行う。

有効にした仮想環境に、`torch` extra 付きの Jabara をインストールしておく必要がある。手順は {doc}`installation` を参照。チェックポイントを作るスクリプトには `safetensors` パッケージも要るので、同じ環境にインストールする。

```console
$ pip install safetensors
```

uv の環境には `pip` が含まれないので、uv のプロジェクトでは代わりに `uv add safetensors` を実行する。

## チェックポイントのディレクトリを作る

空のディレクトリで、次のスクリプトを `make_checkpoint.py` として保存する。リポジトリの `docs/_snippets/make_checkpoint.py` をコピーするか、[GitHub](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) から取得してもよい。このスクリプトは、256 × 256 の線形層二つからなるモデルを、シードを固定して AdamW で 3 ステップ学習させる。そのあと、重み、オプティマイザ状態、`Trainer` の状態を、Hugging Face の `Trainer` のチェックポイントと同じファイル名で書き出す。

```{literalinclude} ../../_snippets/make_checkpoint.py
:language: python
```

スクリプトを実行する。

```console
$ python make_checkpoint.py
```

これで、`model.safetensors`、`optimizer.pt`、`trainer_state.json` が入った `checkpoint-1000` ディレクトリができる。

## ディレクトリを圧縮する

```console
$ jabara compress checkpoint-1000
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
checkpoint-1000/optimizer.pt.jbr: ... -> ... bytes (...% of original)
```

各出力行には、新しいアーカイブの名前、圧縮前と圧縮後のテンソルのバイト数、元のサイズに対する保存サイズの割合が並ぶ。

Jabara は両方のアーカイブを書き出して検証し、そのあと `model.safetensors` と `optimizer.pt` を削除する。ディレクトリを渡したとき、`jabara compress` が処理するのは `*.safetensors` ファイルと `optimizer.pt` だけなので、`trainer_state.json` はそのまま残る。

## アーカイブの中身を確認する

```console
$ jabara ls checkpoint-1000
checkpoint-1000/model.safetensors.jbr: 4 tensors, ... -> ... bytes (...% of original)
  0.bias float32 [256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
  0.weight float32 [256, 256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
  2.bias float32 [256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
  2.weight float32 [256, 256] weight bytegroup-zstd/1 ... -> ... bytes (...% of original)
checkpoint-1000/optimizer.pt.jbr: 13 tensors, ... -> ... bytes (...% of original)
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
  (remainder) uint8 [...] other bytegroup-zstd/1 ... -> ... bytes (...% of original)
```

テンソルの各行には、名前、dtype、形状、役割、コーデックが表示される。Jabara は、チェックポイントの状態におけるパスから各テンソルに役割を割り当てる。safetensors ファイルのテンソルの役割は `weight` である。FP8 など Jabara に対応する型がない dtype のテンソルは、役割 `other` の生バイト列として保存する。オプティマイザ状態では、`exp_avg` に `adam_m`、`exp_avg_sq` に `adam_v` が割り当てられる。

各テンソルのコーデックは Assigner が選ぶ。Assigner を指定しない場合、Jabara は `DefaultAssigner` を使い、これらの `float32` テンソルには `bytegroup-zstd/1` を選ぶ。

## アーカイブを検証する

```console
$ jabara verify checkpoint-1000
ok checkpoint-1000/model.safetensors.jbr
ok checkpoint-1000/optimizer.pt.jbr
```

`verify` はすべてのチャンクを復号し、CRC-32 チェックサムを検査する。アーカイブが壊れていると、`jabara: <message>` を出力して終了ステータス 1 で終了する。

## ディレクトリを復元する

```console
$ jabara decompress checkpoint-1000
checkpoint-1000/model.safetensors
checkpoint-1000/optimizer.pt
```

`model.safetensors` と `optimizer.pt` は元のファイルとバイト単位で同一であり、アーカイブは削除される。`compress` や `decompress` に `--keep` を付けると入力ファイルを残せる。`--recursive` を付けると、`checkpoint-1000` と `checkpoint-2000` のように複数のチェックポイントが入った親ディレクトリをまとめて処理できる。

## 同じことを Python で行う

`save_state` は、テンソルと単純な Python の値からなる入れ子の状態辞書をアーカイブに書き出す。`optimizer.pt` からオプティマイザ状態を読み込み、保存する。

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

アーカイブを開いて中身を確認し、検証する。`stats()` はテンソルごとに一つの要素を返し、`verify()` はチェックサム検査に失敗したチャンクがあるとエラーを発生させる。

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

`load_state` は同じ入れ子の状態を復元する。保存した状態と比較する。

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

復元した状態は、`torch.load` の出力と同じようにオプティマイザへ読み込める。

```{testcode}
model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256))
optimizer = torch.optim.AdamW(model.parameters())
optimizer.load_state_dict(restored)
```

## 次のステップ

- {doc}`../reference/cli` には、すべてのコマンドとオプションがある。
- {doc}`../reference/codecs` には、組み込みのコーデックがある。
- {doc}`../reference/api` には、`save_state`、`load_state`、`Archive` などの Python API がある。
