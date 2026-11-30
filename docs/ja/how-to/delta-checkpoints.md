% translated-from: blob 352e92c13d22
# ベースとの差分としてチェックポイントを保存する

差分アーカイブは、チェックポイントを、以前のチェックポイントであるベースとの差分として保存する。このガイドは、`jabara compress` と `jabara decompress` を知っていることを前提にする（{doc}`../getting-started/tutorial` を参照）。

差分コーデックは、浮動小数点テンソルの各チャンクを、ベースにある同じ名前のテンソルの同じチャンクを基準にして符号化する。既定の `xor-delta/1` は、二つのチャンクのバイト列の XOR を取り、その結果を `bytegroup-zstd/1` で符号化する。復元したテンソルは元のテンソルと完全に一致する。ベースは完全なアーカイブで、別の差分アーカイブをベースにすることはない。

## 始める前に

空のディレクトリで始める。[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこに保存して実行する。{doc}`../getting-started/tutorial` と同じく、`torch` extra と `safetensors` が必要である。このスクリプトは、例で使う `checkpoint-1000/` を書き出す。

```console
$ python make_checkpoint.py
```

## 二つ目のチェックポイントを作る

次のスクリプトを `make_next_checkpoint.py` として保存する（クローンでは `docs/_snippets/make_next_checkpoint.py` にあり、[GitHub](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_next_checkpoint.py) でも読める）。このスクリプトは、`checkpoint-1000` から AdamW でさらに 3 ステップ学習し、同じファイル名で `checkpoint-1100` を書き出す。

```{literalinclude} ../../_snippets/make_next_checkpoint.py
:language: python
```

```console
$ python make_next_checkpoint.py
```

## コマンドラインを使う

以前のチェックポイントは単独で圧縮し、元のファイルを残す。後のチェックポイントは、そのアーカイブをベースにして圧縮する。同じ `--base` を指定して復元し、そのうえでコーデックを比較する。

```console
$ jabara compress checkpoint-1000/model.safetensors --keep
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
$ jabara compress checkpoint-1100/model.safetensors --base checkpoint-1000/model.safetensors.jbr
checkpoint-1100/model.safetensors.jbr: ... -> ... bytes (...% of original)
$ jabara decompress checkpoint-1100/model.safetensors.jbr --base checkpoint-1000/model.safetensors.jbr
checkpoint-1100/model.safetensors
$ jabara bench checkpoint-1100/model.safetensors --base checkpoint-1000/model.safetensors.jbr --repeats 1
... threads, best of 1, 1 warm-up, chunk ... bytes
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
raw/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
sub-delta/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
xor-delta/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
$ jabara bench checkpoint-1100/ --candidates zstd/1,quant8-linear/1 --repeats 1 --json
{"bench":1,"environment":...,"rows":...}
```

1. 最初のコマンドは `model.safetensors` を残す。このコマンドが書き出すアーカイブが、次のアーカイブのベースになるからである。
2. 二つ目のコマンドは、差分アーカイブを書き出して検証し、`checkpoint-1100/model.safetensors` を削除する。`--base` にはアーカイブかディレクトリを指定できる（次の節を参照）。このコマンドにはコーデックを指定するオプションがない。浮動小数点のテンソルには `xor-delta/1`、それ以外のテンソルには `zstd/1` が使われる。
3. `decompress` にも `verify` にも、同じベースが必要である。`decompress` は元のファイルを書き戻し、アーカイブを削除する。
4. `--base` を指定すると、`bench` は候補に差分コーデックを加える。`xor-delta/1` の後に `zipnn/1` の行が続くのは、オプションの `zipnn` パッケージをインストールしているときだけである。インストールしていなければ、`bench` は標準エラー出力に `jabara: skipped zipnn/1: ...` を出力する。
5. 二つ目の `bench` はディレクトリを読み、指定した二つのコーデックを実行して、キー `bench`、`environment`、`rows` を持つ一行の JSON としてレポートを出力する。`...` は、実行ごとに変わる部分を表す。`bench` はアーカイブを書き出さないので、`quant8-linear/1` のような非可逆な候補にも明示的な許可は要らない。

`bench` のベースには、アーカイブ、safetensors ファイル、torch のファイル、ディレクトリなど、`bench` が読めるパスならどれでも使える。一部のコーデックだけを比べるには、比べたいコーデックを指定する。

```console
$ jabara bench checkpoint-1100/model.safetensors --base checkpoint-1000/model.safetensors.jbr --candidates xor-delta/1,bytegroup-zstd/1 --repeats 1
... threads, best of 1, 1 warm-up, chunk ... bytes
xor-delta/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

## チェックポイントのディレクトリ全体を圧縮する

後のチェックポイントのファイルをすべてまとめて差分にするには、以前のチェックポイントのディレクトリを `--base` に指定する。ベースのディレクトリでは、チェックポイントのファイルごとにアーカイブが必要である。`checkpoint-1000/model.safetensors.jbr` は前の節で作ったので、オプティマイザ状態も圧縮する。

```console
$ jabara compress checkpoint-1000/optimizer.pt --keep
checkpoint-1000/optimizer.pt.jbr: ... -> ... bytes (...% of original)
$ jabara compress checkpoint-1100 --base checkpoint-1000
checkpoint-1100/model.safetensors.jbr: ... -> ... bytes (...% of original)
checkpoint-1100/optimizer.pt.jbr: ... -> ... bytes (...% of original)
$ jabara decompress checkpoint-1100 --base checkpoint-1000
checkpoint-1100/model.safetensors
checkpoint-1100/optimizer.pt
```

- 各テンソルは、ベースのディレクトリにあるどれかのアーカイブの中で、名前、dtype、形状が等しいテンソルとの差分として書かれる。そのため、二つのチェックポイントで重みのファイルへの分け方が違ってもよい。たとえば、別の `max_shard_size` で保存したモデルである。
- ベースのディレクトリは圧縮済みでなければならない。アーカイブのないチェックポイントのファイルがあると、何も書き出す前に拒否される。
- `decompress` と `verify` には同じディレクトリを指定する。各ベースのアーカイブは、インデックスの CRC-32 で探す。見つからないか中身が変わっていれば、そのアーカイブの名前を示し、終了ステータス 1 で終了し、ファイルはすべて元のまま残る。
- 一つのファイルにもベースのディレクトリを指定できる。`jabara compress checkpoint-1100/optimizer.pt --base checkpoint-1000` のように使う。

## 実行全体を最初のチェックポイントとの差分にする

学習を実行すると、一つのディレクトリに `checkpoint-1000`、`checkpoint-1100` などが残る。`--recursive` はそのすべてを対象にし、`--delta first` は最初のものを完全なアーカイブとして、ほかのすべてをそれとの差分として保存する。

```text
$ jabara compress run --recursive --delta first
$ jabara verify run --recursive
$ jabara decompress run --recursive
```

`verify --recursive` と `decompress --recursive` は、ベースのアーカイブを他のチェックポイントのアーカイブの中から見つけ、`decompress --recursive` は最初のチェックポイントを最後に復元する。`first` しかないので、どの差分アーカイブも完全なアーカイブを指す。`compress` に `--dry-run` を付けると、何をするかを先に確認できる。チェックポイントの順序、失敗したときに出力される行、コマンドを再実行できるようにする飛ばしたチェックポイントなどの詳細は、{doc}`../reference/cli` にある。

ほかのチェックポイントが必要な間は、最初のチェックポイントを残しておく。ほかのものが圧縮されている間は、削除も移動もしないこと。最初のチェックポイントだけを `decompress` すると、ほかのものを復元するか `--keep` を渡すまで拒否される。Hugging Face のアダプタは同じ配置を書け、`Trainer` が古いチェックポイントを回転させるときも最初のチェックポイントを残す（{doc}`hugging-face-trainer` を参照）。

## Python を使う

`compress_file`、`decompress_file`、`compress_dir`、`decompress_dir` は `base` をアーカイブかディレクトリのパスとして受け取り、`save_state` と `load_state` は開いた `Archive` かそのリストとして受け取る。次の例は、後のチェックポイントのオプティマイザ状態を、以前のチェックポイントとの差分として保存する。

```{testsetup}
import runpy

runpy.run_path(f"{SNIPPETS}/make_checkpoint.py")
runpy.run_path(f"{SNIPPETS}/make_next_checkpoint.py")
```

```{testcode}
import torch

from jabara.assign import CodecChoice, UniformAssigner
from jabara.container import Archive
from jabara.torch import load_state, save_state

earlier = torch.load("checkpoint-1000/optimizer.pt", weights_only=True)
later = torch.load("checkpoint-1100/optimizer.pt", weights_only=True)
save_state(earlier, "optimizer-1000.jbr")

delta = UniformAssigner(CodecChoice(codec_id="xor-delta/1", fallback=CodecChoice(codec_id="bytegroup-zstd/1")))
with Archive.open("optimizer-1000.jbr") as base:
    save_state(later, "optimizer-1100.jbr", assign=delta, base=base)
    restored = load_state("optimizer-1100.jbr", base=base)

print(all(
    torch.equal(restored["state"][i][key], later["state"][i][key])
    for i in later["state"]
    for key in later["state"][i]
))
```

```{testoutput}
True
```

ベースに対応するテンソルがない場合に備えて、差分の `CodecChoice` には `fallback` を指定する（後述の「ベースと一致しないテンソル」を参照）。指定しないと、そのようなテンソルを書き込むときに `MissingBaseError` が発生する。

## アーカイブがベースについて記録すること

差分アーカイブは、ベースのファイル名（ディレクトリは含まない）と、ベースのインデックスの CRC-32 を記録する。テンソルが複数のベースのアーカイブを参照するときは、それらのリストを記録し、アーカイブ形式 2 になる。Jabara 0.1.0 は形式 2 を `ArchiveFormatError` で拒否する。`jabara ls` ではどちらも表示されないので、インデックスから `base_refs()` で読む。`base_refs()` はどちらの場合もリストを返す。

```{testcode}
with Archive.open("optimizer-1100.jbr") as archive, Archive.open("optimizer-1000.jbr") as base:
    (ref,) = archive.index.base_refs()
    print(ref.name)
    print(ref.index_crc == base.index_crc)
```

```{testoutput}
optimizer-1000.jbr
True
```

読み出し側が検査するのは名前ではなく CRC なので、ベースのアーカイブは名前を変えても移動してもよい。差分になったテンソルが一つもないアーカイブは、ベースを記録せず、読むときにもベースは要らない。

## ベースがない、または違うとき

```{testcode}
from jabara.errors import JabaraError

other = {key: value + 1 for key, value in earlier["state"][0].items()}
save_state(other, "other.jbr")

for base_path in [None, "other.jbr"]:
    base = None if base_path is None else Archive.open(base_path)
    try:
        load_state("optimizer-1100.jbr", base=base)
    except JabaraError as error:
        print(type(error).__name__)
    finally:
        if base is not None:
            base.close()
```

```{testoutput}
MissingBaseError
BaseMismatchError
```

- ベースを渡さずに差分のテンソルを読むと、`MissingBaseError` が発生する。コマンドラインでは、`decompress` と `verify` が `jabara: <archive>: tensor '<name>' is a delta and needs its base archive` を出力し、終了ステータス 1 で終了する。
- インデックスの CRC が記録された値と異なるベースを渡すと、アーカイブを開くときに `BaseMismatchError` が発生する。エラーには両方の CRC の値が含まれる。チェックポイントを書き出したときにベースにしたアーカイブを使う。
- 差分アーカイブをベースにして書き出そうとすると `BaseMismatchError` が発生するので、差分を連鎖させることはできない。後のチェックポイントは、すべて同じ完全なチェックポイントをベースにして保存する。そうすれば、復元に必要なのは、そのアーカイブと、それが名前を挙げる完全なアーカイブだけで、どれもそのチェックポイントのものになる。

ベースのアーカイブは、それを参照するアーカイブを使う間は残しておく。ベースがなければ、それらのアーカイブは読めない。

## ベースと一致しないテンソル

名前、dtype、形状がすべて等しいとき、ベースのテンソルはそのテンソルの参照になる。役割は関係しない。参照のないテンソルには `CodecChoice` の `fallback` が使われ、アーカイブにはそのテンソルのコーデックとしてフォールバックのコーデックが記録される。

```{testcode}
earlier = {"a": torch.randn(64), "b": torch.randn(64)}
later = {"a": torch.randn(64), "b": torch.randn(32), "c": torch.randn(64)}
save_state(earlier, "small-1.jbr")
with Archive.open("small-1.jbr") as base:
    save_state(later, "small-2.jbr", assign=delta, base=base)
with Archive.open("small-2.jbr") as archive:
    for stat in archive.stats():
        print(stat.meta.name, stat.codec)
```

```{testoutput}
a xor-delta/1
b bytegroup-zstd/1
c bytegroup-zstd/1
```

`b` は形状が変わり、`c` は新しく加わったテンソルなので、どちらにもフォールバックが使われる。コマンドラインでは、浮動小数点のテンソルのフォールバックは `bytegroup-zstd/1` で、それ以外のテンソルには `zstd/1` が使われる。

`jabara.bench.compare` は、これらのテンソルを `fallback_tensors` に数える。差分の候補で、どのテンソルにも参照が見つからないときは、`MissingBaseError` が発生する。その候補の行は、フォールバックだけを測ることになるからである。行の意味は {doc}`compare-codecs` で説明する。
