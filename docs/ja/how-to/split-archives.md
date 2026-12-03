% translated-from: blob 94617da2164e
# アーカイブを分割し、結合して戻す

`.jbr` アーカイブは、既定では 1 つのファイルである。これを複数のファイルに分けて置くこともできる。1 つが指定したサイズまでの部品にするか、指定した数の部品にする。分割したアーカイブは、ストレージサービス、転送ツール、ファイルシステムのサイズ制限に合わせたいときや、大きなチェックポイントを小分けにしてコピーしたいときに向く。分割では何も符号化し直さず、結合すると元のアーカイブがバイト単位で同一に戻る。`jabara compress --part-size`、`jabara compress --parts`、`jabara split`、`jabara join`、関数 `jabara.files.split_archive` と `jabara.files.join_archive` がこれを行う。

## 始める前に

空のディレクトリで始める。[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこに保存して実行する。{doc}`../getting-started/tutorial` と同じく、`torch` extra と `safetensors` が必要である。このスクリプトは、例で使う `checkpoint-1000/` を書き出す。

```console
$ python make_checkpoint.py
```

## 圧縮しながら分割する

`compress` に部品の数か、1 つの部品に入れてよい最大バイト数を渡す。その呼び出しのすべてのアーカイブが、その形で置かれる。`--parts 2` なら、各アーカイブは 2 つのファイルになる。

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

最初の部品は、アーカイブの名前 `model.safetensors.jbr` のままである。残りはその隣に、`.002`、`.003` と続けた名前で置かれる。アーカイブを受け取るどのコマンドも、最初の部品かそのディレクトリを渡せば、部品をまとめて 1 つのアーカイブとして読み出す。

```console
$ jabara verify checkpoint-1000
ok checkpoint-1000/model.safetensors.jbr
ok checkpoint-1000/optimizer.pt.jbr
```

`ls`、`verify`、`decompress`、`--base`、Python の `Archive.open` はすべてこのように動く。`decompress` は、`--keep` を付けない限り、アーカイブのすべての部品を削除する。

## 既存のアーカイブを結合し、分割する

`jabara join` は、部品を元の 1 つのファイルに書き戻し、残りの部品を削除する。`jabara split` は、1 つのファイルであるアーカイブを、符号化し直さずに分割する。どちらもアーカイブかディレクトリを受け取る。ディレクトリでは、すでにその状態にあるアーカイブを飛ばす（`skipped, already split`、`skipped, not split`）。

```console
$ jabara join checkpoint-1000
checkpoint-1000/model.safetensors.jbr: joined 2 parts
checkpoint-1000/optimizer.pt.jbr: joined 2 parts
$ jabara split checkpoint-1000/model.safetensors.jbr --part-size 300KB
checkpoint-1000/model.safetensors.jbr: 2 parts
$ jabara join checkpoint-1000/model.safetensors.jbr
checkpoint-1000/model.safetensors.jbr: joined 2 parts
```

すでに分割したファイルをもう一度分割することと、分割していないファイルを結合することは、ファイルを名前で指定したときはエラーになる。打ち間違いが黙って通らないようにするためである。部品のサイズを変えるには、先に結合してから分割し直す。

`split` と `join` は、`compress` がリンクしたファイルに触れないのと同じく、リンクしたアーカイブに触れない。Hugging Face hub のスナップショットのファイルのようなシンボリックリンクと、ハードリンクが 2 つ以上あるファイルである。分割や結合をするとリンクが新しいファイルに置き換わり、古いデータは別の名前に残る。ディレクトリではそのようなアーカイブごとに `jabara: <path>: ...; left alone` の 1 行を出力し、`join` ではリンクした部品を 1 つでも持つ分割済みのアーカイブも同じ扱いにする（行は最初のリンクした部品を示す）。すでにコマンドが作る状態にあるアーカイブには `skipped` の行を出力し、すべてのアーカイブがリンクのために残ったディレクトリでは終了ステータス 1 で終了する。名前で指定したときは何も変えずにエラーになる。リンク先のファイルかそのコピーを分割、結合する。

## サイズの書き方

`--part-size` は、Hugging Face の `max_shard_size` と同じく、整数と単位を受け取る。基数は単位で決まる。

- `KB`、`MB`、`GB`、`TB` は 1000 のべき乗で数える。`2GB` は 2,000,000,000 バイトである。
- `KiB`、`MiB`、`GiB`、`TiB` は 1024 のべき乗で数える。`500MiB` は 524,288,000 バイトである。チャンクサイズの 16 MiB もこの単位である。
- 単位なし、または `B` はバイト数である。単位の大文字と小文字は区別しない。`2G`、`1.5GB`、`0` はエラーである。

このサイズはファイルのサイズなので、`--part-size 2GB` の部品は、52 バイトのヘッダを含めて 2,000,000,000 バイト以下である。`--parts N` は、ほぼ同じサイズの部品をちょうど N 個作る。N は 2 以上である。

## 切る位置

切る位置は 2 つのチャンクの間で、チャンクの途中では切らない。そのため、どのチャンクもいずれか 1 つの部品に収まり、CRC-32 は引き続きそのチャンクを守る。アーカイブの末尾にあるインデックスとトレーラは、最後の部品に入る。このことから次の 2 つが言える。

- 部品は、中に入れるチャンクより小さくできない。最大のチャンクより小さいサイズや、インデックスより小さいサイズは、収まらないサイズを示すメッセージで拒否される。`jabara: a chunk (or the index) of 7103 bytes cannot be cut, and it does not fit in a part of 3000 bytes ...` がその例である。既定のチャンクサイズ（符号化前で 16 MiB）なら、64 MiB 以上のサイズは必ず収まる。
- `--parts N` には、N-1 か所の切れ目が要る。テンソルは 16 MiB より小さければ 1 チャンクなので、小さなテンソルが数個のアーカイブには切れ目が少なく、それより多い部品数の要求は拒否される。

`--part-size` に収まるアーカイブは 1 つのファイルのままで、`compress` と `split` が 1 部品の分割アーカイブを作ることはない。

## 壊れた部品と欠けた部品

分割したアーカイブを開くと、チャンクを読む前に、すべての部品を互いに照らして検査する。部品が欠けている、置き場所が違う、ヘッダの値より短いか長い、別のアーカイブから切り出されたものである、のいずれかなら `ArchiveFormatError` が上がり、コマンドはファイル名を含む 1 行の `jabara:` を出力する。

```text
jabara: checkpoint-1000/model.safetensors.jbr.002: part 2 of 3 is missing
```

部品の中の 1 バイトの破損は、1 つのファイルの場合と同じように見つかる。部品のヘッダ、インデックス、すべてのチャンクに CRC-32 があり、`jabara verify` はすべてのチャンクを復号する。`join` は、コピーしながら各部品のデータをヘッダの CRC-32 と照らして検査する。復号はしないので、部品の中の 1 バイトの変化でも止まり、差分アーカイブも検査でき、部品に誤りがあれば何も変更しない。結合したアーカイブを一時的な名前で書き、最初の部品の上にリネームしてから、残りの部品を削除するので、途中で止まっても、部品か結合後のアーカイブのどちらかが残る。

## 時間、エラー、ディスク容量

`compress` は、アーカイブ全体を符号化してから切る。切る位置はそのときにしか分からないからである。小さすぎるサイズや、アーカイブが許すより大きい `--parts` は、符号化の後に報告され、元のファイルは残る。ピーク時には、部品を指定した `compress` と `split` はアーカイブとその部品を同時に持ち、`join` は部品と結合後のファイルを同時に持つので、ディスクにはアーカイブの約 2 倍の容量を見込む。

`split` と `compress` は、新しい部品をリネームで所定の場所に置き、最初の部品を最後に置く。1 つのファイルのアーカイブは、最初の部品だけからなるものとして扱う。`compress` がすでに分割されているアーカイブを置き換えるときは、部品を指定してもしなくても、その前に古い部品を脇に移す。途中の手順が失敗したり Ctrl-C を押したりすると、Jabara はディスク上の最初の部品を見る。それが新しい部品なら、新しいアーカイブはそろっており、古い部品を削除する。そうでなければ、古い部品を戻してから新しい部品を削除するので、アーカイブは元のままで、コマンドをもう一度実行できる。これらのリネームの間にプロセスが強制終了されたり電源が落ちたりした場合や、後始末の途中で 2 度目のエラーや Ctrl-C が起きた場合は、後始末が行われないか途中で止まり、`.tmp` で終わるファイルが残る。`split` ではアーカイブは元のまま残るが、隣に新しい部品がいくつか残り、それを削除するまで次の `split` や `compress` は最初の 1 つで止まる。`compress` では、古い部品が `<part>.old.<hex>.tmp` という名前でアーカイブの隣に残ることもある。アーカイブに `jabara verify` を実行する。成功すれば、新しいアーカイブは強制終了の前にそろっており、`.old.` のファイルは不要なので削除してよい。失敗すれば、`.old.` のファイルをそれぞれ `<part>` に戻すと、古いアーカイブがまた読める。元のファイルは残っている。inode 番号を返さない (inode 番号が 0 の) ファイルシステムでは、Jabara はディスク上の最初の部品がどちらか判断できないので、失敗や Ctrl-C の後もファイルを強制終了のときと同じ状態のまま残す。

Windows では、プログラムが開いているファイルを置き換えられない。別のプログラム、または開いた `Archive` を通じて自分の Python コードが、アーカイブかその部品のどれかを開いている間は、`split` と部品を指定した `compress` は `jabara: [WinError 5] Access is denied: ...` のような権限のエラーで止まり、アーカイブは元のまま残る。ファイルを閉じてから、コマンドをもう一度実行する。`join` は、結合したファイルを置いた後で残りの部品を削除する。そのとき開かれている部品は削除されずに残り、次の `split` は、それを削除するまでそこで止まる。また Windows はディレクトリをディスクに同期できないので、コマンドが終わった直後に電源が落ちた場合、ディスク上に古いアーカイブと新しいアーカイブのどちらが残るかはファイルシステムによる。

## 差分アーカイブ

分割したアーカイブはベースにでき、差分アーカイブも分割できる。差分アーカイブは、ベースをファイル名とベースのインデックスの CRC-32 で指定する。分割はそのどちらも変えないので、`--base` には従来どおり最初の部品かディレクトリを渡せる。ベースを守る仕組みも同じように働く。`compress` は、別のアーカイブが依存しているアーカイブの置き換えを拒否し、`decompress` はその削除を拒否する（{doc}`delta-checkpoints` を参照）。

## Python から使う

`compress_file` と `compress_dir` は `part_size`（整数、または `"2GiB"` のような文字列）と `parts` を受け取る。`split_archive` と `join_archive` は、既存のアーカイブに対して働く。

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

`split_archive` は部品のパスを返す。最初の部品がアーカイブ自身で、すでに収まっているときは `[archive]` を返す。`part_size` と `parts` はどちらか一方を渡す。サイズの文字列は `jabara.parts.parse_size` が読む。

## 設定ファイルに書く

`part_size` と `parts` は、`compress` と `split` のほかのオプションと同じく、設定ファイルのキーになる（{doc}`run-from-a-config-file` を参照）。サイズは文字列で書く。`part_size = "2GiB"` である。
