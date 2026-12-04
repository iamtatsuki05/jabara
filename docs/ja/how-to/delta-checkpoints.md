% translated-from: blob 0f30707b0a38
# ベースとの差分としてチェックポイントを保存する

差分アーカイブは、チェックポイントを、以前のチェックポイントであるベースとの差分として保存する。このガイドは、`jabara compress` と `jabara decompress` を知っていることを前提にする（{doc}`../getting-started/tutorial` を参照）。

差分コーデックは、浮動小数点テンソルの各チャンクを、ベースにある同じ名前のテンソルの同じチャンクとの差分として符号化する。既定の `xor-delta/1` は、二つのチャンクのバイト列の XOR を取り、その結果を `bytegroup-zstd/1` で符号化する。復元したテンソルは元のテンソルとビット単位で同一になる。ベースは完全なアーカイブである。各チェックポイントを一つ前のものとの差分にするときは、別の差分アーカイブがベースになる（「各チェックポイントを一つ前のものとの差分にする」を参照）。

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
- `decompress` と `verify` には同じディレクトリを指定する。各ベースのアーカイブは、インデックスの CRC-32 で探す。見つからないか、中身が変わっているか、あっても壊れていれば、そのアーカイブの名前を示し、終了ステータス 1 で終了し、ファイルはすべて元のまま残る。
- 一つのファイルにもベースのディレクトリを指定できる。`jabara compress checkpoint-1100/optimizer.pt --base checkpoint-1000` のように使う。

## 実行全体を最初のチェックポイントとの差分にする

学習を実行すると、一つのディレクトリに `checkpoint-1000`、`checkpoint-1100` などが残る。`--recursive` はそのすべてを対象にし、`--delta first` は最初のものを完全なアーカイブとして、ほかのすべてをそれとの差分として保存する。

```text
$ jabara compress run --recursive --delta first
$ jabara verify run --recursive
$ jabara decompress run --recursive
```

`verify --recursive` と `decompress --recursive` は、ベースのアーカイブを、インデックスの CRC-32 で、親ディレクトリの他のチェックポイント、親ディレクトリ自身、アーカイブ自身のチェックポイントのサブディレクトリから見つけるので、名前を変えたベースや移動したベースも見つかる。また、`decompress --recursive` は最初のチェックポイントを最後に復元する。`first` では、どの差分アーカイブも完全なアーカイブを指す。`compress` に `--dry-run` を付けると、何をするかを先に確認できる。チェックポイントの順序、失敗したときに出力される行、コマンドを再実行できるようにする飛ばしたチェックポイントなどの詳細は、{doc}`../reference/cli` にある。

ほかのチェックポイントが必要な間は、最初のチェックポイントを残しておく。ほかのものが圧縮されている間は、削除も移動もしないこと。最初のチェックポイントだけを `decompress` すると、ほかのものを復元するか `--keep` を渡すまで拒否される。Python の `decompress_file` と `decompress_dir` も、`keep=True` を渡さない限り同じように拒否する。Hugging Face のアダプタは `first` と同じ配置を書け、`Trainer` が古いチェックポイントを回転させるときも最初のチェックポイントを残す（{doc}`hugging-face-trainer` を参照）。

## 各チェックポイントを一つ前のものとの差分にする

`--delta previous` は、各チェックポイントを一つ前のチェックポイントとの差分にするので、アーカイブは連鎖になる。二つ目は一つ目の差分、三つ目は二つ目の差分、というふうに続く。コマンドは `first` と同じである。

```text
$ jabara compress run --recursive --delta previous
$ jabara verify run --recursive
$ jabara decompress run --recursive
```

実行に後から加わったチェックポイントは、次の `compress --recursive --delta previous` が最後のものとの差分にする。アーカイブ形式に新しいフィールドはない。各アーカイブは自分のベースだけを指し、読み手はその名前とインデックスの CRC-32 の値で連鎖をたどる。Jabara 0.1.0 は連鎖を書かない。

連鎖の代償は次のとおりである。

- 復元は連鎖をたどる。位置 *k* のチェックポイントを復元すると、テンソルごとに *k* 個のアーカイブを復号し、親ディレクトリ全体の `decompress --recursive` と `verify --recursive` は、*n* 個のチェックポイントでテンソルごとに約 *n*²/2 個のアーカイブを復号する。`first` では、どのチェックポイントを復元しても、テンソルごとに復号するアーカイブは一つ増えるだけである。
- アーカイブを一つ失う、または壊すと、それ以降のすべてのチェックポイントを失う。`first` で同じように重要なのは、最初のチェックポイントだけである。
- 連鎖には長さの上限がある。一つのアーカイブの先にあってよいアーカイブは 100 個まで（`jabara.container.MAX_CHAIN`）なので、一つの連鎖に入るチェックポイントは 101 個までである。`compress --delta previous` は、上限を超えるチェックポイントで、そのチェックポイントについて何も書く前に止まり、メッセージの末尾は `keep a long run as several parents` になる。Python では、`write_archive` と `save_state` がそうしたアーカイブを書く前に `BaseMismatchError` を発生させる。以前のバージョンが `write_archive` で書いた、それより長い連鎖も、ライブラリからなら Python のスタックが足りる限り開いて読める。それを超えると、`Archive.open` は成功するが、読み出しで `BaseMismatchError` が発生し、この深さでは連鎖が長すぎて読めないことが示される。コマンドは、これまでどおりそうした連鎖を拒否する。
- 後のチェックポイントがベースにしているチェックポイントを `decompress` すると、後のものを復元するか `--keep` を渡すまで拒否される。最後のチェックポイントだけを復元するには、その一つ前をベースとして渡す。連鎖の残りは Jabara がその隣から見つける。`jabara decompress run/checkpoint-3000 --base run/checkpoint-2000`
- 連鎖が途切れていると、コマンドは何も復元も削除もせずに止まり、メッセージが欠けているアーカイブを挙げる。アーカイブ自身のベースより先にあるものが欠けているときは `jabara: <archive>: <owner>: base <name> (index crc <c>) is missing or changed` で、`<owner>` はそのベースを指して書かれたアーカイブである。

どちらを使うか。測定が示すように、実行が最初のチェックポイントからずれ続けるなら、`previous` のほうが小さくなる。多くのチェックポイントがめったに読まれず、ディスクが制約になっているときに使い、連鎖が長くならないよう、長い実行は複数の親ディレクトリに分ける。どのチェックポイントがいつ必要になるか分からないとき、または連鎖の危険を負えないときは、`first` を使う。

以下は Jabara 0.2.1 を使った説明用の測定であり、Jabara のベンチマークではない。条件は次のとおりである。Apple シリコンのノート PC 一台、Python 3.13、スレッド数 2、実行ごとに八つのチェックポイント、すべてのアーカイブを既定の差分コーデックで書き、サイズと時間はそれぞれ一回だけ測った（復元の時間は三回の中央値で、ファイルはキャッシュに載っている）。二つの合成データの実行は、標準偏差 0.02 の正規分布から取った 1024 × 1024 の行列を三つ持ち、各チェックポイントは、一つ前の全要素に標準偏差 0.0001 の正規分布の値を足したもので、`float32` と `bfloat16` の二通りがある。三つ目の実行は、4 層、幅 192、語彙 2048 トークンの GPT-2 をランダムに初期化し、固定した 64 個のランダムなトークン列を、学習率 0.0001 の AdamW で 10 ステップごとに `model.safetensors` と `optimizer.pt` を保存しながら学習する。サイズはアーカイブのバイト数をファイルのバイト数で割ったもの、復元は最後のチェックポイントの `jabara decompress`、検証は実行全体の `jabara verify --recursive` である。

| 実行（八つのチェックポイントのファイル） | 符号化 | 保存サイズ（ファイルに対する %） | 最後のチェックポイントの復元（秒） | 実行全体の検証（秒） |
| --- | --- | --- | --- | --- |
| `float32` のステップ、101 MB | full | 85.5 | 0.02 | 0.08 |
| | `first` | 69.6 | 0.04 | 0.21 |
| | `previous` | 67.6 | 0.13 | 0.53 |
| `bfloat16` のステップ、50 MB | full | 71.1 | 0.02 | 0.06 |
| | `first` | 39.2 | 0.03 | 0.15 |
| | `previous` | 35.3 | 0.10 | 0.40 |
| オプティマイザ付きの GPT-2、210 MB | full | 83.8 | 0.04 | 0.22 |
| | `first` | 82.2 | 0.10 | 0.58 |
| | `previous` | 79.2 | 0.45 | 1.85 |

どの実行でも `previous` は `first` より小さく、差は `float32` で 2 ポイント、`bfloat16` で 4 ポイント、GPT-2 で 3 ポイントである。復元の時間は連鎖の長さとともに伸び、八つ目のチェックポイントでは full の 5 倍から 11 倍で、`first` は 1.5 倍から 2.5 倍である。GPT-2 の実行は、保存の間に全重みが大きく動くので、差分の効果は小さい。保存の間の変化が小さい実行ほど、効果は大きい。サイズはチェックポイントの間隔と dtype に左右されるので、自分のチェックポイントで `jabara bench CHECKPOINT --base EARLIER` を使って測ること。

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
- 自分のベースを付けずに開いた差分アーカイブをベースにして書き出そうとすると `BaseMismatchError` が発生する。ベースを復号するには、そのベースが必要だからである。ベースの奥にあるどのアーカイブについても同じである。ベースを付けて開く（`Archive.open(delta, base=...)`）か、ディレクトリを渡す。コマンドラインと `jabara.files` は、差分アーカイブのベースを隣のアーカイブの中から見つける。ベースがないときは、そのベースを指して書かれたアーカイブと欠けているベースを挙げて `BaseMismatchError` が発生する。
- `write_archive` と `save_state` では、ベースのパス、またはその奥にあるアーカイブ（ベースのベースなど）のパスへ書き出そうとすると `ValueError` が発生し、どのファイルも変わらない。新しいアーカイブが、ベースを読むのに必要なアーカイブを置き換えてしまうからである。チェックポイントを毎回ひとつ前との差分として保存すると、それまでのアーカイブはすべて最新のアーカイブの奥にあるので、どの名前を使い回してもこのエラーになる。保存ごとに新しいファイル名を使うか、名前を使い回す前に完全なアーカイブ（`base` なし）を保存する。
- `jabara.files.compress_file` と `compress_dir` も同じ出力先を拒否し（分割されたアーカイブの部品も含む）、どのアーカイブも置き換える前に `ValueError` を送出する。`compress_file` はさらに、出力先をベースとして必要とする差分アーカイブがあるときも拒否する。調べるのは、その差分アーカイブが出力先を見つけられる場所、つまり同じディレクトリ、そのサブディレクトリ、親ディレクトリのすべてのディレクトリ（隠しディレクトリとリンクも含む）、親ディレクトリ自身である。壊れたアーカイブも数える。拒否が解けるのは、出力先を置き換えた後にその差分アーカイブがベースの代わりに読むコピーを、全体を復号して検査し、復元できると確かめたときだけである。それより遠くにあって、ベースを見つけられない差分アーカイブは調べない。`jabara compress` は、出力先がすでにあれば拒否する。チェックポイントのファイルとそのアーカイブが両方そろってしまうからである。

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
