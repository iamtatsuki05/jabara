% translated-from: blob 73b0ddd63ce1
# 多数の学習のチェックポイントを圧縮する

シードのスイープやハイパーパラメータの探索を行うと、学習ごとに一つのディレクトリができ、その中にチェックポイントのディレクトリがいくつも残る。このガイドでは、`--recursive` でそれらをすべて圧縮し、アーカイブを検証し、別の学習に対する差分が役に立つかを測る。`jabara compress` と `jabara verify` を知っていることを前提にする（{doc}`../getting-started/tutorial` を参照）。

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

`jabara compress` が受け取るのは、チェックポイントのディレクトリ一つである。`runs/seed-0` を渡すと、`jabara: runs/seed-0: no *.safetensors files or optimizer.pt to compress; it holds 2 checkpoint directories (checkpoint-2, checkpoint-4), pass --recursive to take them all` を出力し、終了ステータス 1 で終了する。

## 学習一つのすべてのチェックポイントを圧縮する

`--recursive` は、`PATH` の一階層下にあるチェックポイントのディレクトリを対象にする。ここでの構成は二階層なので、学習ごとにコマンドを一度ずつ実行する。`runs` 自身にはチェックポイントのディレクトリがないので、`jabara compress runs --recursive` は何も見つけない。

```console
$ jabara compress runs/seed-0 --recursive
runs/seed-0/checkpoint-2: skipped, already compressed
runs/seed-0/checkpoint-4/model.safetensors.jbr: ... -> ... bytes (...% of original)
runs/seed-0/checkpoint-4/optimizer.pt.jbr: ... -> ... bytes (...% of original)
runs/seed-0/checkpoint-4: 2 archives, ... -> ... bytes (...% of original)
total: 2 checkpoints, 1 skipped, ... -> ... bytes (...% of original)
$ jabara compress runs/seed-1 --recursive
runs/seed-1/checkpoint-2/model.safetensors.jbr: ... -> ... bytes (...% of original)
runs/seed-1/checkpoint-2/optimizer.pt.jbr: ... -> ... bytes (...% of original)
runs/seed-1/checkpoint-2: 2 archives, ... -> ... bytes (...% of original)
runs/seed-1/checkpoint-4/model.safetensors.jbr: ... -> ... bytes (...% of original)
runs/seed-1/checkpoint-4/optimizer.pt.jbr: ... -> ... bytes (...% of original)
runs/seed-1/checkpoint-4: 2 archives, ... -> ... bytes (...% of original)
total: 2 checkpoints, 0 skipped, ... -> ... bytes (...% of original)
```

`runs/seed-0/checkpoint-2` は前の節で圧縮したので、飛ばされる。コマンドが止まったら、もう一度実行すればよい。完了したチェックポイントは飛ばす。失敗すると、実行はそのチェックポイントで止まる。それより前のチェックポイントは完了しており、残りは元のままである。各チェックポイントは、その中のすべてのアーカイブを書き出して検証してから、元のファイルを削除する。元のファイルを残したいとき、たとえばアーカイブを別のストレージにコピーするまで残したいときは、`--keep` を渡す。`--keep` を付けてもう一度実行すると、元のファイルがどれもそれを元に戻せるアーカイブの隣にあるチェックポイントは飛ばす。その確認のために、残したアーカイブをすべて復元して元のファイルと比べる。`jabara verify` と同程度の時間がかかるので、アーカイブを安全な場所に移したら元のファイルは削除するとよい。`--dry-run` は圧縮するファイルを一覧し、何も変更しない。確認するのはファイルの名前で、中身ではない。実際の実行が読めないファイルも一覧に出て、実際の実行ではそのチェックポイント全体が失敗する。`--keep` を付けたときは、実際の実行と同じように、残したアーカイブも復元して元のファイルと比べる。

## アーカイブを検証する

```console
$ jabara verify runs/seed-0 --recursive
ok runs/seed-0/checkpoint-2/model.safetensors.jbr
ok runs/seed-0/checkpoint-2/optimizer.pt.jbr
ok runs/seed-0/checkpoint-4/model.safetensors.jbr
ok runs/seed-0/checkpoint-4/optimizer.pt.jbr
$ jabara verify runs/seed-1 --recursive
ok runs/seed-1/checkpoint-2/model.safetensors.jbr
ok runs/seed-1/checkpoint-2/optimizer.pt.jbr
ok runs/seed-1/checkpoint-4/model.safetensors.jbr
ok runs/seed-1/checkpoint-4/optimizer.pt.jbr
```

`verify --recursive` はすべてのアーカイブを検査し、最初の失敗では止まらない。失敗したアーカイブには `FAILED <path>: <reason>` を出力し、終了ステータス 1 で終了する。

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

チェックポイントのディレクトリに `jabara decompress` を、学習全体なら `jabara decompress runs/seed-0 --recursive` を実行して元のファイルを書き戻し、いつものようにフレームワークで再開する。`Trainer` アダプタをアタッチしていれば、`Trainer` はアーカイブから直接再開する（{doc}`hugging-face-trainer` を参照）。アダプタは、ベースのチェックポイントが隣のディレクトリにあれば差分アーカイブを読める。そうでなければ、先に `jabara decompress FILE --base ARCHIVE` で復元する。
