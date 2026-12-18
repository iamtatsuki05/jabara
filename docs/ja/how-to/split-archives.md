% translated-from: blob 12f5791d9bae
# アーカイブを分割・結合する

`.jbr` アーカイブは既定では 1 つのファイルである。1 部品あたりの最大サイズまたは部品数を指定すると、複数のファイルに分けて置ける。分割したアーカイブは、ストレージサービス、転送ツール、ファイルシステムのサイズ制限に合わせたい場合や、大きなチェックポイントを小分けにしてコピーしたい場合に役立つ。分割ではテンソルを符号化し直さない。結合すると元のアーカイブがバイト単位で同一に戻る。

分割と結合には、`jabara compress --part-size`、`jabara compress --parts`、`jabara split`、`jabara join`、および Python 関数の `jabara.files.split_archive` と `jabara.files.join_archive` を使う。

## 始める前に

空のディレクトリを用意する。[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこに保存して実行する。{doc}`../getting-started/tutorial` と同じく `torch` extra と `safetensors` が必要であり、実行すると例で使う `checkpoint-1000/` が作られる。

```console
$ python make_checkpoint.py
```

## 圧縮しながら分割する

`compress` に部品数か 1 部品あたりの最大バイト数を渡すと、その呼び出しで作られるすべてのアーカイブに同じ分割設定が適用される。`--parts 2` を指定した場合、各アーカイブは 2 つのファイルになる。

```console
$ jabara compress checkpoint-1000 --parts 2
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
checkpoint-1000/optimizer.pt.jbr: ... -> ... bytes (...% of original)
$ python -c "import os; print(*sorted(f for f in os.listdir('checkpoint-1000') if '.jbr' in f), sep='\n')"
model.safetensors.jbr
model.safetensors.jbr.002
optimizer.pt.jbr
optimizer.pt.jbr.002
```

最初の部品は元のアーカイブ名 `model.safetensors.jbr` のままである。残りの部品はその隣に、`.002`、`.003` と連番を付けた名前で置かれる。アーカイブを受け取るコマンドには最初の部品かディレクトリを渡せばよく、すべての部品が 1 つのアーカイブとして読み出される。

```console
$ jabara verify checkpoint-1000
ok checkpoint-1000/model.safetensors.jbr
ok checkpoint-1000/optimizer.pt.jbr
```

`ls`、`verify`、`decompress`、`--base`、Python の `Archive.open` はすべて同様に分割アーカイブを読み出せる。`decompress` は、`--keep` を付けない限りアーカイブのすべての部品を削除する。

## 既存のアーカイブを結合し、分割する

`jabara join` は部品を元の 1 つのアーカイブファイルに結合し、残りの部品を削除する。`jabara split` は既存の単一ファイルアーカイブを、符号化し直さずに分割する。どちらもアーカイブのパスかディレクトリを受け取る。ディレクトリを指定すると、すでに目的の状態にあるアーカイブはスキップされる（`skipped, already split`、`skipped, not split`）。

```console
$ jabara join checkpoint-1000
checkpoint-1000/model.safetensors.jbr: joined 2 parts
checkpoint-1000/optimizer.pt.jbr: joined 2 parts
$ jabara split checkpoint-1000/model.safetensors.jbr --part-size 300KB
checkpoint-1000/model.safetensors.jbr: 2 parts
$ jabara join checkpoint-1000/model.safetensors.jbr
checkpoint-1000/model.safetensors.jbr: joined 2 parts
```

単一のファイルを直接指定した場合、分割済みのアーカイブをさらに分割しようとしたり、未分割のアーカイブを結合しようとしたりするとエラーになる。打ち間違いが黙って通るのを防ぐためである。部品のサイズを変えたいときは、一度結合してから分割し直す。

`compress` と同じく、`split` と `join` もリンクされたアーカイブを変更しない。Hugging Face hub のスナップショットに含まれるファイルのようなシンボリックリンクと、ハードリンクが 2 つ以上あるファイルが対象である。リンクを分割または結合すると、リンクが新しいファイルに置き換わり、古いデータが別名で残ってしまう。

ディレクトリを指定した場合、リンクされたアーカイブごとに `jabara: <path>: ...; left alone` が 1 行出力される。`join` では、リンクされた部品を 1 つでも含む分割アーカイブも同様に扱われ、最初のリンク部品の名前が出力される。すでに目的の状態にあるアーカイブには `skipped` の行が出る。ディレクトリ内のすべてのアーカイブがリンクのため残された場合、コマンドは終了ステータス 1 で終了する。リンクされたアーカイブを直接指定すると、何も変更せずエラーで終了する。リンク先のファイルか、そのコピーに対して分割や結合を実行する。

## サイズの書き方

`--part-size` は Hugging Face の `max_shard_size` と同じ形式で、整数と単位を受け取る。単位によって基数が決まる。

- `KB`、`MB`、`GB`、`TB` は 1000 のべき乗で数える。たとえば `2GB` は 2,000,000,000 バイトである。
- `KiB`、`MiB`、`GiB`、`TiB` は 1024 のべき乗で数える。たとえば `500MiB` は 524,288,000 バイトであり、16 MiB のチャンクサイズもこの単位である。
- 単位を省くか `B` を付けるとバイト数になる。単位の大文字・小文字は区別されない。`2G`、`1.5GB`、`0` はエラーになる。

上限は 52 バイトのヘッダを含む各部品のファイルサイズ全体に適用される。したがって、`--part-size 2GB` の部品は合計 2,000,000,000 バイト以下である。`--parts N` はほぼ同じサイズの部品をちょうど N 個作る。N は 2 以上を指定する。

## 切る位置

分割位置は常にチャンクの境界に置かれ、チャンクの途中で切られることはない。そのため各チャンクは 1 つの部品に丸ごと収まり、CRC-32 チェックサムがそのまま保たれる。アーカイブのインデックスとトレーラは最後の部品に入る。この構造から次の 2 つの制約が生じる。

- 部品は、その中に収めるチャンクやインデックスより小さくできない。最大のチャンクやインデックスより小さいサイズを指定すると、`jabara: a chunk (or the index) of 7103 bytes cannot be cut, and it does not fit in a part of 3000 bytes ...` のように収まらないサイズを示して拒否される。既定のチャンクサイズ（符号化前で 16 MiB）なら、64 MiB 以上を指定すれば必ず収まる。
- `--parts N` には少なくとも N-1 か所の切れ目が必要である。16 MiB 未満のテンソルは 1 チャンクになるため、小さなテンソルが数個しかないアーカイブには切れ目が少なく、切れ目より多い部品数は拒否される。

アーカイブがそのまま `--part-size` に収まる場合、1 つのファイルのまま保たれる。`compress` も `split` も、1 部品だけの分割アーカイブは作らない。

## 壊れた部品と欠けた部品

分割アーカイブを開くと、チャンクを読み出す前にすべての部品の整合性を検査する。部品が欠けている、配置が違う、ヘッダの値より長短がある、別アーカイブの部品が混ざっているといった場合、`ArchiveFormatError` が発生し、CLI はファイル名を含む `jabara:` の行を 1 行出力する。

```text
jabara: checkpoint-1000/model.safetensors.jbr.002: part 2 of 3 is missing
```

部品内部の破損は単一ファイルアーカイブと同じ仕組みで検出される。部品ヘッダ、インデックス、各チャンクに CRC-32 が付いており、`jabara verify` はすべてのチャンクを復号してこれらを検査する。`join` はコピーしながら各部品のデータをヘッダの CRC-32 で検査する。この検査では復号しない。差分アーカイブも含め、部品内の 1 バイトの変化でも検出すると停止する。エラー時はファイルを変更しない。結合したアーカイブは一時ファイルに書き出してから最初の部品にリネームし、その後に残りの部品を削除するため、途中でクラッシュしても元の部品か結合後のアーカイブのどちらかが残る。

## 時間、エラー、ディスク容量

切れ目は符号化が終わるまで決まらないため、`compress` はアーカイブ全体を符号化してから分割する。`--part-size` が小さすぎる場合や `--parts` が切れ目より多い場合、エラーは符号化後に報告され、元のファイルは残る。ピーク時には、分割付き `compress` と `split` がアーカイブ全体と分割部品を同時に保持し、`join` が部品と結合後ファイルを同時に保持する。ディスクにはアーカイブの約 2 倍の空き容量を見込む。

`split` と `compress` は、新しい部品をリネームで所定の場所に置き、最後に最初の部品を置く（単一ファイルアーカイブは最初の部品 1 つとして扱われる）。`compress` が既存の分割アーカイブを置き換えるときは、先に古い部品を脇に移す。途中で失敗するか Ctrl-C を押すと、Jabara はディスク上の最初の部品を確認する。新しい最初の部品が置かれていれば新しいアーカイブはそろっているため、古い部品を削除する。そうでなければ古い部品を戻して新しい部品を削除するので、コマンドを再実行できる。

リネームの途中でプロセスが強制終了されたり電源が落ちたりした場合、あるいは後始末中に 2 度目のエラーや Ctrl-C が起きた場合は、後始末が途中で止まり `.tmp` ファイルが残ることがある。

`split` が中断されると、元のアーカイブはそのまま残り、隣に新しい部品がいくつか残る。これらを削除するまで、次の `split` や `compress` は最初の残骸で停止する。

`compress` が中断されると、古い部品が `<part>.old.<hex>.tmp` という名前で残ることがある。復旧にはアーカイブへ `jabara verify` を実行する。検証に通れば新しいアーカイブは強制終了前に完成しているため、`.old.` ファイルは削除してよい。失敗した場合は、各 `.old.` ファイルを `<part>` に戻せば古いアーカイブが再び読めるようになる。元のソースファイルも残っている。

inode 番号として 0 を返すファイルシステムでは、ディスク上の最初の部品が新旧どちらか判断できないため、失敗や Ctrl-C の後も強制終了時と同じ状態でファイルが残る。

Windows では、開かれているファイルを置き換えられない。別のプログラムや自分の Python コードで開いた `Archive` オブジェクトがアーカイブや部品を掴んでいる間、`split` と分割付き `compress` は `jabara: [WinError 5] Access is denied: ...` のような権限エラーで停止し、アーカイブは変更されない。ファイルを閉じてから再実行する。`join` は結合ファイルを置いた後に残りの部品を削除するため、その時点で開かれている部品は残り、削除するまで次の `split` がそこで止まる。Windows ではディレクトリをディスクに同期できないため、コマンド終了直後に電源が落ちた場合、新旧どちらのアーカイブが残るかはファイルシステムに依存する。

## 差分アーカイブ

分割アーカイブをベースにすることも、差分アーカイブを分割することもできる。差分アーカイブは、ファイル名とインデックスの CRC-32 でベースを識別する。分割しても、この二つは変わらない。`--base` には通常どおり、最初の部品かディレクトリを渡せる。ベース保護の仕組みも変わらない。`compress` は差分アーカイブから参照されているアーカイブの上書きを拒み、`decompress` はその削除を拒む（{doc}`delta-checkpoints` を参照）。

## Python から使う

`compress_file` と `compress_dir` は、`part_size`（整数または `"2GiB"` のような文字列）と `parts` を受け取る。既存のアーカイブには `split_archive` と `join_archive` を使う。

```{testsetup}
import runpy

runpy.run_path(f"{SNIPPETS}/make_checkpoint.py")
```

```{testcode}
from pathlib import Path

from jabara.files import compress_file, join_archive, split_archive

compress_file("checkpoint-1000/model.safetensors", keep=True)
archive = Path("checkpoint-1000/model.safetensors.jbr")
whole = archive.read_bytes()

made = split_archive(archive, parts=2)
print([p.name for p in made])
print(join_archive(archive) == archive, archive.read_bytes() == whole)
```

```{testoutput}
['model.safetensors.jbr', 'model.safetensors.jbr.002']
True True
```

`split_archive` は、アーカイブ自身を先頭とする全部品のパスを返す。1 部品に収まっている場合は `[archive]` を返す。`part_size` と `parts` はどちらか一方だけを渡す。サイズ文字列の解釈には `jabara.parts.parse_size` が使われる。

## 設定ファイルに書く

`part_size` と `parts` は、ほかのオプションと同様に `compress` と `split` の設定キーとして書ける（{doc}`run-from-a-config-file` を参照）。サイズは `part_size = "2GiB"` のように文字列で書く。
