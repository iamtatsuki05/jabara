% translated-from: blob 0159c6c14130
# 多数の学習のチェックポイントを圧縮する

シードのスイープやハイパーパラメータの探索を行うと、学習ごとに一つのフォルダができ、その中にチェックポイントのディレクトリがいくつも残る。このガイドでは、それらをすべて圧縮し、アーカイブを検証し、別の学習に対する差分が役に立つかを測る。`jabara compress` と `jabara verify` を知っていることを前提にする（{doc}`../getting-started/tutorial` を参照）。

学習の実行中にチェックポイントを圧縮するなら、代わりに各学習に Jabara をアタッチする（{doc}`hugging-face-trainer` と {doc}`pytorch-lightning` を参照）。

## 始める前に

空のディレクトリで始める。[make_runs.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_runs.py) をそこに保存する。{doc}`../getting-started/tutorial` と同じく、`torch` extra と `safetensors` が必要である。このスクリプトは、シード 0 と 1 で小さな学習を二つ行い、それぞれの学習が Hugging Face の `Trainer` と同じ構成のチェックポイントを二つ残す。

```{literalinclude} ../../_snippets/make_runs.py
:language: python
```

```console
$ python make_runs.py
```

これで、`runs/seed-0/checkpoint-2`、`runs/seed-0/checkpoint-4`、`runs/seed-1/checkpoint-2`、`runs/seed-1/checkpoint-4` ができる。

## チェックポイントのディレクトリを一つ圧縮する

```console
$ jabara compress runs/seed-0/checkpoint-2
runs/seed-0/checkpoint-2/model.safetensors.jbr: ... -> ... bytes (...% of original)
runs/seed-0/checkpoint-2/optimizer.pt.jbr: ... -> ... bytes (...% of original)
```

`jabara compress` が受け取るのは、チェックポイントのディレクトリ一つである。サブディレクトリの中は見ないので、`jabara compress runs` は `jabara: runs: no *.safetensors files or optimizer.pt to compress` と表示して、終了ステータス 1 で終わる。圧縮済みのディレクトリを渡したときも同じである。

## すべてのチェックポイントのディレクトリを圧縮する

Python でチェックポイントのディレクトリを順に回し、それぞれに `compress_dir` を呼ぶ。

```{testsetup}
import runpy

from jabara.files import compress_dir

runpy.run_path(f"{SNIPPETS}/make_runs.py")
compress_dir("runs/seed-0/checkpoint-2")
```

```{testcode}
from pathlib import Path

from jabara.files import compress_dir

for checkpoint in sorted(Path("runs").glob("*/checkpoint-*")):
    for info in compress_dir(checkpoint):
        print(info.path)
```

```{testoutput}
runs/seed-0/checkpoint-4/model.safetensors.jbr
runs/seed-0/checkpoint-4/optimizer.pt.jbr
runs/seed-1/checkpoint-2/model.safetensors.jbr
runs/seed-1/checkpoint-2/optimizer.pt.jbr
runs/seed-1/checkpoint-4/model.safetensors.jbr
runs/seed-1/checkpoint-4/optimizer.pt.jbr
```

出力に `runs/seed-0/checkpoint-2` はない。このディレクトリにはもう圧縮するものがないので、`compress_dir` は空のリストを返す。ループが途中で止まったら、もう一度実行すればよい。済んだディレクトリは飛ばし、残りを圧縮する。

各呼び出しは、そのディレクトリのアーカイブをすべて書き出して検証してから、元のファイルを削除する。一つのファイルで失敗すると、元のファイルはすべて残り、その呼び出しが書き出したアーカイブは削除される。元のファイルを残したいとき、たとえばアーカイブを別のストレージにコピーしてコピーを検証するまで残したいときは、`keep=True` を渡し、あとで元のファイルを自分で削除する。

## アーカイブを検証する

一つのディレクトリはコマンドラインから検証する。

```console
$ jabara verify runs/seed-0/checkpoint-2
ok runs/seed-0/checkpoint-2/model.safetensors.jbr
ok runs/seed-0/checkpoint-2/optimizer.pt.jbr
```

すべての学習のすべてのアーカイブは Python から検証する。`verify` は、チェックサムが一致しない最初のチャンクでエラーを送出する。

```{testcode}
from jabara.container import Archive

archives = sorted(Path("runs").glob("*/checkpoint-*/*.jbr"))
for path in archives:
    with Archive.open(path) as archive:
        archive.verify()
print(len(archives), "archives verified")
```

```{testoutput}
8 archives verified
```

## 別の学習に対する差分を測る

差分アーカイブは、チェックポイントをベースとの差分として保存する（{doc}`delta-checkpoints` を参照）。ある学習のチェックポイントを別の学習のチェックポイントに対して圧縮したときにどれだけ小さくなるかは、Jabara ではまだ測っていない。異なるランダムな重みから始めた学習どうしでは、小さくなると考える理由がない。差分で保存する前に、自分のチェックポイントで測る。`jabara bench` は二つのディレクトリを圧縮済みかどうかにかかわらず読み、ファイルは書き出さない。

```console
$ jabara bench runs/seed-1/checkpoint-4 --base runs/seed-0/checkpoint-4 --candidates bytegroup-zstd/1,xor-delta/1 --repeats 1
... threads, best of 1, 1 warm-up, chunk ... bytes
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 step: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 adam_m: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 adam_v: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
xor-delta/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
xor-delta/1 step: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
xor-delta/1 adam_m: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
xor-delta/1 adam_v: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

差分で保存するのは、`xor-delta/1` の行が `bytegroup-zstd/1` の行より小さい役割だけにする。同じ事前学習済みの重みから始めた学習なら、その重みを圧縮してベースにする。`jabara compress DIR --base BASE` は、チェックポイントのディレクトリ全体を、アーカイブか圧縮済みのディレクトリとの差分にする。ベースに対して書き出したアーカイブを読み出すには、必ずそのベースが要る。

## 学習の一つを再開する

チェックポイントのディレクトリに `jabara decompress` を実行して元のファイルを書き戻し、いつものようにフレームワークで再開する。`Trainer` アダプタをアタッチしていれば、`Trainer` はアーカイブから直接再開する（{doc}`hugging-face-trainer` を参照）。アダプタは差分アーカイブを読めないので、差分アーカイブは先に `jabara decompress FILE --base ARCHIVE` で復元する。
