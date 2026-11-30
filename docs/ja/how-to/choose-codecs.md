% translated-from: blob 7d24eedfcf7d
# 役割ごとにコーデックを選ぶ

Assigner を使うと、重みと、オプティマイザ状態の種類ごとに、それぞれ別のコーデックを使える。Assigner は、各テンソルの `TensorMeta` から `CodecChoice` を選ぶ。`TensorMeta` にはテンソルの役割が含まれる（{doc}`../explanation/tensor-roles` を参照）。Assigner は、`save_state`、`write_archive`、`compress_file`、`compress_dir`、`jabara.hf.attach`、`JabaraCheckpointIO` に `assign=` として渡す。Assigner を指定しなければ、Jabara は `DefaultAssigner` を使う。`DefaultAssigner` は、浮動小数点の dtype には `bytegroup-zstd/1` を、それ以外には `zstd/1` を選ぶ。

## 始める前に

空のディレクトリで始める。[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこに保存して実行する。{doc}`../getting-started/tutorial` と同じく、`torch` extra と `safetensors` が必要である。このスクリプトは、例で使う `checkpoint-1000/` を書き出す。

```console
$ python make_checkpoint.py
```

## `RoleAssigner` でコーデックを選ぶ

`RoleAssigner` は、役割の名前ごとに `CodecChoice` を対応付ける。対応表にない役割は `default` に渡される。`default` を省略すると `DefaultAssigner()` になる。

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

一次モーメントと二次モーメントには、レベル 9 の `zstd/1` を使う。対応表に `step` はないので、既定の Assigner がこれらのテンソルに `bytegroup-zstd/1` を選ぶ。`params` には、コーデックのパラメータを入れる。パラメータはコーデックの `Params` モデルが検査し、省略したものにはコーデックの既定値が入る。アーカイブには、テンソルごとにコーデックの ID と全パラメータが記録されるので、読み出し側は同じコーデックを作れる。コーデックとそのパラメータの一覧は、{doc}`../reference/codecs` にある。

未知のコーデックを指定した選択では `UnknownCodecError` が、コーデックが受け付けないパラメータでは `pydantic.ValidationError` が発生する。どちらのエラーも、Assigner を作るときではなく、アーカイブを書くときに発生する。

## そのほかの組み込みの Assigner

- `UniformAssigner(choice)` は、すべての浮動小数点のテンソルに一つの選択を適用し、残りには `DefaultAssigner` を適用する。
- `RoleAssigner(by_role, default=...)` は、`default` に別の Assigner を取れる。そのため `RoleAssigner({"weight": ...}, default=UniformAssigner(...))` は、ほかのすべての役割を一つのコーデックに振り分ける。

役割は任意の文字列である。組み込みのスキーマが生成するのは、`weight`、`adam_m`、`adam_v`、`adam_vmax`、`momentum`、`muon_momentum`、`step`、`other` である。自分で書くスキーマは、さらに追加できる（{doc}`extend` を参照）。

## コマンドラインで選ぶ

`jabara compress` には、コーデックを選ぶオプションがない。既定の Assigner を使い、`--base` を渡したときは、ベースに対する `xor-delta/1` を使う（{doc}`delta-checkpoints` を参照）。`RoleAssigner` を使うには、Python から `compress_file` または `save_state` を呼ぶ。

どれを選ぶか決めるには、`jabara bench` を実行する。`jabara bench` は、チェックポイントのすべての役割に対して各候補のコーデックを実行し、候補と役割の組ごとに一行を出力する。そのため、一次モーメントと二次モーメントで、コーデックを別々に比較できる。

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

これらの行の読み方は、{doc}`compare-codecs` で説明している。アーカイブに対して `jabara ls` を実行すると、すべてのテンソルのコーデックが表示される。
