% translated-from: blob 89a624cfb1a4
# ベースとの差分としてチェックポイントを保存する

このガイドでは、チェックポイントを以前のチェックポイントとの差分として保存する方法を説明する。以前のチェックポイントが見つからないときと、アーカイブを書いたときにベースにしたものと違うときに何が起きるかも説明する。前提は、`jabara compress` と `jabara decompress` を知っていることである（{doc}`../getting-started/tutorial` を参照）。

差分コーデックは、浮動小数点テンソルの各チャンクを、ベースのチェックポイントにある同じ名前のテンソルの、同じチャンクに対して符号化する。既定は `xor-delta/1` で、二つのチャンクのバイト列を XOR し、その結果を `bytegroup-zstd/1` で符号化する。復元したテンソルは元と完全に一致する。ベースは完全なアーカイブで、別の差分アーカイブがベースになることはない。

## 始める前に

このガイドは、空のディレクトリで、これだけで完結する。{doc}`../getting-started/tutorial` と同じように、[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこに保存して実行する。これは、例で使うチェックポイント `checkpoint-1000/` を書き出す。必要なものは、チュートリアルと同じく、`torch` extra と `safetensors` である。

```console
$ python make_checkpoint.py
```

## 二つ目のチェックポイントを作る

次のスクリプトを `make_next_checkpoint.py` として保存する（クローンでは `docs/_snippets/make_next_checkpoint.py`、[GitHub](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_next_checkpoint.py) でも読める）。これは、`checkpoint-1000` からさらに 3 ステップ AdamW で学習し、同じファイル名で `checkpoint-1100` を書き出す。

```{literalinclude} ../../_snippets/make_next_checkpoint.py
:language: python
```

```console
$ python make_next_checkpoint.py
```

## コマンドラインを使う

以前のチェックポイントは、単独で圧縮してファイルを残す。後のチェックポイントは、そのアーカイブをベースにして圧縮する。復元には同じ `--base` を使い、そのうえでコーデックを比較する。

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

1. 最初のコマンドは `checkpoint-1000/model.safetensors.jbr` を書き、`model.safetensors` を残す。このアーカイブが、次のアーカイブのベースになるからである。
2. 二つ目のコマンドは差分アーカイブを書き、アーカイブを書いて検証した後で `checkpoint-1100/model.safetensors` を削除する。`--base` が使えるのは一つのファイルに対してで、ディレクトリには使えない。このコマンドにコーデックのオプションはない。浮動小数点のテンソルは `xor-delta/1` に、残りは `zstd/1` になる。
3. `decompress` には同じベースが必要である。元のファイルを書き戻し、アーカイブを削除する。`verify` にも `--base` が必要である。
4. 最初の `bench` は、`--base` が指定されているので、候補に差分コーデックを加え、ヘッダと、候補と役割の組ごとに一行を出力する。このブロックの行は、オプションのパッケージを必要としないものである。オプションの `zipnn` パッケージをインストールしていれば、`xor-delta/1` の後に `zipnn/1` の行が続く。インストールしていなければ、`bench` はそのコーデックを除き、標準エラー出力に `jabara: skipped zipnn/1: ...` を一行出す。
5. 二つ目の `bench` はディレクトリを読み、候補を指定しているので、その二つのコーデックを実行し、キー `bench`、`environment`、`rows` を持つ一行の JSON としてレポートを出力する。`...` は、実行ごとに異なる部分を表す。`quant8-linear/1` のような非可逆な候補は、`bench` がアーカイブを書かないので、明示的な許可なしに実行される。

`bench` のベースには、`bench` が読めるどのパスも使える。アーカイブ、safetensors ファイル、torch のファイル、ディレクトリである。差分コーデックだけを見るには、それらを指定する。そうすると `jabara bench` は、ヘッダと、候補ごとに一行を出力する。

```console
$ jabara bench checkpoint-1100/model.safetensors --base checkpoint-1000/model.safetensors.jbr --candidates xor-delta/1,bytegroup-zstd/1 --repeats 1
... threads, best of 1, 1 warm-up, chunk ... bytes
xor-delta/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

## Python を使う

`compress_file` と `decompress_file` は、`base` をパスとして受け取る。`save_state` と `load_state` は、開いた `Archive` を受け取る。この例は、後のチェックポイントのオプティマイザ状態を、以前のものに対する差分として保存する。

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

差分の `CodecChoice` には、ベースが提供できないテンソルのために `fallback` を指定する。指定しないと、そのようなテンソルがあるとき、書き込みは `MissingBaseError` を発生させる。

## アーカイブがベースについて記録すること

差分アーカイブは、ディレクトリを除いたベースのファイル名と、ベースのインデックスの CRC-32 を記録する。`jabara ls` の一覧にはどちらも表示されない。インデックスから読む。

```{testcode}
with Archive.open("optimizer-1100.jbr") as archive, Archive.open("optimizer-1000.jbr") as base:
    print(archive.index.base.name)
    print(archive.index.base.index_crc == base.index_crc)
```

```{testoutput}
optimizer-1000.jbr
True
```

読み出し側が比較するのは名前ではなく CRC なので、ベースのアーカイブは、名前を変えても移動してもよい。差分になったテンソルが一つもないアーカイブはベースを記録せず、読み出し側にもベースは要らない。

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

- ベースがないと、差分のテンソルを読むときに `MissingBaseError` が発生する。コマンドラインでは、`decompress` と `verify` が `jabara: <archive>: tensor '<name>' is a delta and needs its base archive` を出力して、終了ステータス 1 で終了する。
- インデックスの CRC が記録されたものと異なるベースを使うと、アーカイブを開くときに、両方の CRC の値を添えて `BaseMismatchError` が発生する。チェックポイントを書いたときにベースにしたアーカイブを使うこと。
- ベース自体が差分アーカイブである場合は、書くときに `BaseMismatchError` が発生するので、差分を連鎖させることはできない。以降のすべてのチェックポイントは、同じ完全なアーカイブに対して保存し、復元に必要なファイルは、ちょうど二つである。ベースのアーカイブは、それを参照するアーカイブが必要な間は保管すること。削除すると、それらは読めなくなる。

## ベースと一致しないテンソル

名前、dtype、形状が等しいとき、ベースのテンソルはそのテンソルの参照になる。役割は関係しない。参照のないテンソルには、その選択の `fallback` が使われ、アーカイブにはそのテンソルのフォールバックのコーデックが記録される。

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

`b` は形状が変わり、`c` は新しいテンソルなので、どちらもフォールバックを使う。コマンドラインで Assigner を指定しない場合、フォールバックは浮動小数点のテンソルでは `bytegroup-zstd/1` で、ほかのテンソルは `zstd/1` を使う。`fallback` のない選択では、そのようなテンソルがあると、書き込みが `MissingBaseError` を発生させる。

`jabara.bench.compare` は、これらのテンソルを `fallback_tensors` に数える。差分の候補が、どのテンソルにも参照を見つけられないときは、フォールバックだけを測った行を報告する代わりに、`MissingBaseError` を発生させる。行の読み方は、{doc}`compare-codecs` で説明している。
