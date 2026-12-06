% translated-from: blob 0338ae044e92
# 多数の学習のチェックポイントを圧縮する

シードスイープやハイパーパラメータ探索を行うと、学習ごとにディレクトリが作られ、それぞれの中に複数のチェックポイントのディレクトリが並ぶ。このガイドでは、`--recursive` で学習内の全チェックポイントをまとめて圧縮し、アーカイブを検証し、別の学習に対する差分圧縮で容量を削減できるかを測る手順を示す。`jabara compress` と `jabara verify` の基本を把握していることを前提とする（{doc}`../getting-started/tutorial` を参照）。

学習の実行中にチェックポイントを圧縮したい場合は、各学習スクリプトへ直接 Jabara をアタッチする（{doc}`hugging-face-trainer` と {doc}`pytorch-lightning` を参照）。

## 始める前に

空のディレクトリで始め、[make_runs.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_runs.py) をそこへ保存する。{doc}`../getting-started/tutorial` と同じく、`torch` extra と `safetensors` が必要である。このスクリプトはシード 0 と 1 で小さな学習を二つ実行し、それぞれ Hugging Face の `Trainer` と同じ配置でチェックポイントを二つ保存する。

```{literalinclude} ../../_snippets/make_runs.py
:language: python
```

```console
$ python make_runs.py
```

これで `runs/seed-0/checkpoint-2`、`runs/seed-0/checkpoint-4`、`runs/seed-1/checkpoint-2`、`runs/seed-1/checkpoint-4` の四つのチェックポイントのディレクトリが作成される。

## チェックポイントのディレクトリを一つ圧縮する

```console
$ jabara compress runs/seed-0/checkpoint-2
runs/seed-0/checkpoint-2/model.safetensors.jbr: ... -> ... bytes (...% of original)
runs/seed-0/checkpoint-2/optimizer.pt.jbr: ... -> ... bytes (...% of original)
```

`--recursive` を付けない場合、`jabara compress` はチェックポイントのディレクトリを一つだけ受け取る。`runs/seed-0` のような学習全体のディレクトリを渡すと、`jabara: runs/seed-0: no checkpoint files to compress (...); it holds 2 checkpoint directories (checkpoint-2, checkpoint-4), pass --recursive to take them all` と表示して終了ステータス 1 で終了する。

## 学習一つのすべてのチェックポイントを圧縮する

`--recursive` は `PATH` の一階層下にあるチェックポイントのディレクトリを圧縮する。この例では `runs/<run>/<checkpoint>` の二階層になっているため、学習ごとのディレクトリに対してコマンドを一度ずつ実行する。`runs` の直下にはチェックポイントのディレクトリがないため、`jabara compress runs --recursive` は何も見つけない。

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

`runs/seed-0/checkpoint-2` は前の手順で圧縮済みのため飛ばされる。一括処理が途中で止まった場合は、同じコマンドを再実行すれば圧縮済みのチェックポイントを飛ばして続行できる。エラーが起きるとそのチェックポイントで処理が止まり、それより前のチェックポイントは圧縮済みのまま、後ろのチェックポイントは変更されずに残る。各チェックポイントの元のファイルは、そのディレクトリ内の全アーカイブを書き出して検証してから削除される。

アーカイブをリモートストレージへコピーするまでなど、元のファイルをディスク上に残したいときは `--keep` を渡す。`--keep` 付きで再実行すると、すべての元のファイルが既存のアーカイブと一致するチェックポイントは飛ばされる。この確認では残したアーカイブをすべて復元して元のファイルと比較するため、`jabara verify` と同程度の時間がかかる。アーカイブを安全に保管できたら元のファイルは削除するとよい。

何も変更せずに圧縮対象のファイル一覧だけを確認するには `--dry-run` を渡す。`--dry-run` はファイルの中身ではなく名前だけを見るため、実際には読めないファイルも一覧に出て、本番実行でそのチェックポイント全体が失敗する。`--keep` と組み合わせた場合は、本番実行と同じく、残したアーカイブを復元して元のファイルと比較する。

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

`verify --recursive` は最初のエラーで止まらず、学習内のすべてのアーカイブを検査する。失敗したアーカイブごとに `FAILED <path>: <reason>` を表示し、一つでも失敗があれば終了ステータス 1 で終了する。

## 別の学習に対する差分を測る

差分アーカイブは、チェックポイントをベースアーカイブとの差分として保存する（{doc}`delta-checkpoints` を参照）。別の学習どうしの差分圧縮は Jabara でまだ測定しておらず、異なるランダムな重みから始めた学習どうしでは小さくなりにくい。別の学習に対する差分で保存する前に、自分のチェックポイントで測定すること。`jabara bench` は圧縮済み・未圧縮のどちらのディレクトリも読み込め、ファイルは一切書き出さない。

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

差分圧縮を使うのは、`xor-delta/1` の行が `bytegroup-zstd/1` の行より小さくなったテンソルの役割だけにする。複数の学習が同じ事前学習済みの重みから始まっている場合は、その事前学習済みの重みを圧縮してベースにするとよい。`jabara compress DIR --base BASE` は、チェックポイントのディレクトリ全体をベースアーカイブまたは圧縮済みベースディレクトリに対して符号化する。生成された差分アーカイブを読み出すには、そのベースが必要である。

## 学習の一つを再開する

未圧縮ファイルを読み込むフレームワークで再開する場合は、`jabara decompress` でチェックポイントを一つ復元するか、`jabara decompress runs/seed-0 --recursive` で学習全体を復元してから通常どおり再開する。Hugging Face の `Trainer` アダプタを使っているなら、アーカイブから直接再開できる（{doc}`hugging-face-trainer` を参照）。ベースのチェックポイントが同じ階層のディレクトリにあればアダプタが自動で差分アーカイブを読み出す。そうでない場合は、先に `jabara decompress FILE --base ARCHIVE` でアーカイブを復元する。
