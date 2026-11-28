% translated-from: blob 3cd14ddee5d1
# 重みを標準の safetensors ファイルに書き出す

このガイドでは、Jabara のアーカイブの重みを、チェックポイント全体を復元せずに、どのツールでも読める safetensors ファイルに戻す方法を説明する。例では、スクリプトが書く小さなチェックポイントを使う。

`jabara export-weights ARCHIVE OUT` と `jabara.files.export_weights(archive_path, out)` は、役割が `weight` のテンソルを書き出す。コマンドは、存在する `OUT` を拒否し、`jabara: OUT: already exists` を出力して終了ステータス 1 で終了する。`export_weights` は、既存の `out` ファイルをエラーなしで置き換える。

## 始める前に

このガイドは、空のディレクトリで、これだけで完結する。{doc}`../getting-started/tutorial` と同じように、[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこに保存して実行する。これは、例で使うチェックポイント `checkpoint-1000/` を書き出す。必要なものは、チュートリアルと同じく、`torch` extra と `safetensors` である。

```console
$ python make_checkpoint.py
```

## safetensors ファイルのアーカイブを書き出す

`*.safetensors` ファイルから作ったアーカイブのテンソルは、すべて役割が `weight` で、アーカイブはファイルのヘッダを保持している。出力は、元のファイルとバイト単位で同一になる。アーカイブはそのまま残る。`checkpoint-1000/model.safetensors.jbr` がすでにあるなら、最初のコマンドは省くこと。`jabara compress` は、ファイルとそのアーカイブが両方あるディレクトリを拒否するからである。

```console
$ jabara compress checkpoint-1000/model.safetensors --keep
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
$ jabara export-weights checkpoint-1000/model.safetensors.jbr exported.safetensors
```

`export-weights` は何も出力しない。Hugging Face の `Trainer` アダプタが書く `model.safetensors.jbr` について、チェックポイントを圧縮したままモデルを共有したいときは、このコマンドを使う。

Python では、同じ呼び出しと、ファイルが元のものと同一であることの確認は次のようになる。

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

同じ `out` で二回目を呼び出すと、ファイルは置き換えられる。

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

それ以外のアーカイブでは、出力には役割が `weight` のテンソルが、アーカイブでの名前と順序のままで入る。ほかのテンソルは含まれない。モデルの `state_dict` を `WeightsSchema` で保存すると、すべてのテンソルの役割が `weight` になる（{doc}`pytorch-loop` を参照）。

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

ヘッダは、8 バイトの倍数になるまで空白で埋められる。safetensors が保持できない dtype では、`UnsupportedDtypeError` が発生する。

## 書き出すものがないとき

`weight` のテンソルがないアーカイブは、`ArchiveFormatError` を発生させ、コマンドは `jabara: <archive>: no tensors with role 'weight'` を出力して終了ステータス 1 で終了する。既定では、次の二つのアーカイブがこれに当たる。

- `optimizer.pt` のアーカイブ。テンソルはオプティマイザ状態である。
- `.pt` ファイルまたは `.pth` ファイルから `jabara compress` が作るアーカイブ。`compress` は、これらのファイルをオプティマイザの役割で保存するので、モデルの `state_dict` のテンソルには役割 `other` が付く。

`.pt` ファイルでは、読み込んでから、上と同じように `WeightsSchema` を指定して `save_state` を呼ぶ。`export-weights` はベースを受け取らないので、差分アーカイブは読めない（{doc}`delta-checkpoints` を参照）。
