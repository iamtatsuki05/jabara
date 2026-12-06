% translated-from: blob 3dba1cacc678
# 役割ごとにコーデックを選ぶ

Assigner を使うと、モデルの重みと各種類のオプティマイザ状態にそれぞれ別のコーデックを指定できる。Assigner は各テンソルの `TensorMeta`（テンソルの役割を含む。{doc}`../explanation/tensor-roles` を参照）を見て `CodecChoice` を返す。Assigner は `assign=` 引数として `save_state`、`write_archive`、`compress_file`、`compress_dir`、`jabara.hf.attach`、`JabaraCheckpointIO` に渡す。`assign` を省略すると Jabara は `DefaultAssigner` を使い、浮動小数点の dtype に `bytegroup-zstd/1`、それ以外の dtype に `zstd/1` を選ぶ。

## 始める前に

空のディレクトリで始め、[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこへ保存して実行する。{doc}`../getting-started/tutorial` と同じく、`torch` extra と `safetensors` が必要である。スクリプトを実行すると、以下の例で使う `checkpoint-1000/` が作成される。

```console
$ python make_checkpoint.py
```

## `RoleAssigner` でコーデックを選ぶ

`RoleAssigner` は、役割の名前と `CodecChoice` オブジェクトの対応表を持つ。対応表にない役割は `default` に渡され、`default` を省略すると `DefaultAssigner()` が使われる。

```{testsetup}
import runpy

runpy.run_path(f"{SNIPPETS}/make_checkpoint.py")
```

```{testcode}
import torch

from jabara.assign import CodecChoice, RoleAssigner
from jabara.container import Archive
from jabara.torch import save_state

state = torch.load("checkpoint-1000/optimizer.pt", weights_only=True)
assigner = RoleAssigner(
    {
        "adam_m": CodecChoice(codec_id="zstd/1", params={"level": 9}),
        "adam_v": CodecChoice(codec_id="zstd/1", params={"level": 9}),
    }
)
save_state(state, "optimizer.jbr", assign=assigner)

with Archive.open("optimizer.jbr") as archive:
    for role, codec in sorted({(s.meta.role, s.codec) for s in archive.stats()}):
        print(role, codec)
```

```{testoutput}
adam_m zstd/1
adam_v zstd/1
step bytegroup-zstd/1
```

この例では、一次モーメントと二次モーメントに圧縮レベル 9 の `zstd/1` を使う。`step` は対応表にないため、`DefaultAssigner` により `bytegroup-zstd/1` が割り当てられる。`params` にはコーデック固有のパラメータを渡し、コーデックの `Params` モデルで検査される。省略した項目には既定値が入る。アーカイブにはテンソルごとのコーデック ID と確定したパラメータが記録されるため、読み出し側は同じコーデックを復元できる。組み込みのコーデックとパラメータ一覧は {doc}`../reference/codecs` を参照すること。

未知のコーデックを指定すると `UnknownCodecError`、不正なパラメータを渡すと `pydantic.ValidationError` が発生する。どちらのエラーも Assigner の作成時ではなく、アーカイブの書き出し時に発生する。

## そのほかの組み込みの Assigner

- `UniformAssigner(choice)` は、すべての浮動小数点テンソルに単一の `CodecChoice` を適用し、それ以外のテンソルは `DefaultAssigner` に任せる。
- `RoleAssigner(by_role, default=...)` の `default` には別の Assigner を渡せる。たとえば `RoleAssigner({"weight": ...}, default=UniformAssigner(...))` とすると、重みには一つのコーデックを、それ以外のすべての役割には別のコーデックを割り当てられる。

役割には任意の文字列を使える。組み込みのスキーマが割り当てる役割は `weight`、`adam_m`、`adam_v`、`adam_vmax`、`momentum`、`muon_momentum`、`step`、`other` である。独自のスキーマで新しい役割を追加することもできる（{doc}`extend` を参照）。

## コマンドラインで選ぶ

`jabara compress` には役割ごとにコーデックを選ぶオプションがない。常に `DefaultAssigner` を使い、`--base` を渡したときは `xor-delta/1` を使う（{doc}`delta-checkpoints` を参照）。`RoleAssigner` を使いたい場合は、Python から `compress_file` または `save_state` を呼ぶ。

どの役割にどのコーデックが適しているかを計測するには、`jabara bench` を実行する。チェックポイント内のすべての役割に対して各候補コーデックを実行し、候補と役割の組ごとに 1 行ずつ出力するため、一次モーメントと二次モーメントを別々に比較できる。

```console
$ jabara bench checkpoint-1000/optimizer.pt --candidates zstd/1,bytegroup-zstd/1 --repeats 1
... threads, best of 1, 1 warm-up, chunk ... bytes
zstd/1 step: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
zstd/1 adam_m: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
zstd/1 adam_v: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 step: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 adam_m: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 adam_v: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

計測結果の読み方は {doc}`compare-codecs` を参照すること。アーカイブ内の各テンソルに使われたコーデックを確認するには、`jabara ls` を実行する。
