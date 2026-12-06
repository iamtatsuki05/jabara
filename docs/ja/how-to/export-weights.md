% translated-from: blob 13a87d1dff62
# 重みを標準の safetensors ファイルに書き出す

チェックポイント全体を復元しなくても、Jabara のアーカイブからモデルの重みだけを取り出し、どのツールでも読み込める標準の safetensors ファイルに書き出せる。`jabara export-weights ARCHIVE OUT` と `jabara.files.export_weights(archive_path, out)` は、役割が `weight` のテンソルだけを書き出す。CLI コマンドは、`OUT` がすでに存在すると上書きを拒み、`jabara: OUT: already exists` を出力して終了ステータス 1 で終了する。これに対し、`export_weights` は既存の `out` ファイルをエラーなしで置き換える。

## 始める前に

空のディレクトリを用意する。[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこに保存して実行する。{doc}`../getting-started/tutorial` と同じく `torch` extra と `safetensors` が必要であり、実行すると例で使う `checkpoint-1000/` が作られる。

```console
$ python make_checkpoint.py
```

## safetensors ファイルのアーカイブを書き出す

`*.safetensors` ファイルから作ったアーカイブでは、`export-weights` はアーカイブに保持されたヘッダからファイル全体を組み立て直す。出力は元のファイルとバイト単位で同一になり、アーカイブはそのまま残る。`checkpoint-1000/model.safetensors.jbr` がすでに存在して元のファイルに復元できる場合、下の `compress` コマンドは `checkpoint-1000/model.safetensors: skipped, already compressed` を出力して何も変更しない。内容が異なる場合は実行を止め、検出した状態と対処手順を出力する（{doc}`../reference/cli` を参照）。

```console
$ jabara compress checkpoint-1000/model.safetensors --keep
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
$ jabara export-weights checkpoint-1000/model.safetensors.jbr exported.safetensors
```

成功時、`export-weights` は何も出力しない。チェックポイントを圧縮したままモデルを共有するには、Hugging Face の `Trainer` アダプタが書き出す `model.safetensors.jbr` に対してこのコマンドを実行する。

Python でも同じ書き出しを行い、出力が元のファイルと一致することを確かめられる。

```{testsetup}
import runpy

runpy.run_path(f"{SNIPPETS}/make_checkpoint.py")
```

```{testcode}
import filecmp

from jabara.files import compress_file, export_weights

compress_file("checkpoint-1000/model.safetensors", keep=True)
export_weights("checkpoint-1000/model.safetensors.jbr", "exported.safetensors")
print(filecmp.cmp("checkpoint-1000/model.safetensors", "exported.safetensors", shallow=False))
```

```{testoutput}
True
```

同じ `out` パスで `export_weights` をもう一度呼ぶと、既存のファイルが置き換えられる。

```{testcode}
from pathlib import Path

Path("exported.safetensors").write_bytes(b"not a safetensors file")
export_weights("checkpoint-1000/model.safetensors.jbr", "exported.safetensors")
print(filecmp.cmp("checkpoint-1000/model.safetensors", "exported.safetensors", shallow=False))
```

```{testoutput}
True
```

## `save_state` から書き出す

safetensors ファイル以外から作ったアーカイブでは、`export-weights` は役割が `weight` のテンソルだけをアーカイブ内の名前と順序のまま書き出し、それ以外のテンソルは省く。モデルの `state_dict` に含まれるすべてのテンソルに役割 `weight` を付けるには、`WeightsSchema` を指定して保存する（{doc}`pytorch-loop` を参照）。

```{testcode}
import torch
from safetensors.torch import load_file

from jabara.schemas import WeightsSchema
from jabara.torch import save_state

model = torch.nn.Linear(4, 2)
save_state(model.state_dict(), "model.jbr", schema=WeightsSchema())
export_weights("model.jbr", "linear.safetensors")

exported = load_file("linear.safetensors")
print(sorted(exported))
print(all(torch.equal(exported[name], tensor) for name, tensor in model.state_dict().items()))
```

```{testoutput}
['bias', 'weight']
True
```

safetensors のヘッダは 8 バイトの倍数になるまで空白で埋められる。safetensors が保持できない dtype が含まれていると、`UnsupportedDtypeError` が発生する。

## 書き出すものがないとき

`weight` のテンソルを含まないアーカイブでは、`export_weights` が `ArchiveFormatError` を発生させる。CLI コマンドは `jabara: <archive>: no tensors with role 'weight'` を出力して終了ステータス 1 で終了する。既定では、次の二種類のアーカイブには `weight` のテンソルが入らない。

- `optimizer.pt` のアーカイブ。含まれるテンソルはオプティマイザ状態である。
- `jabara compress` が `.pt` または `.pth` ファイルから作ったアーカイブ。`compress` はこれらのファイルにオプティマイザの役割を割り当てるため、モデルの `state_dict` のテンソルには役割 `other` が付く。

`.pt` ファイルから重みを書き出すには、Python で読み込んでから、上と同様に `WeightsSchema` を指定して `save_state` で保存する。`export-weights` はベースを受け取らないため、差分アーカイブは読み出せない（{doc}`delta-checkpoints` を参照）。
