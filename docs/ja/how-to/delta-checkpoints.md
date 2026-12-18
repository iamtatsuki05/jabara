% translated-from: blob 3bca90aa737b
# 差分を保存する

差分アーカイブには、以前のチェックポイント（ベース）からの変化を保存する。**復元にはベースのアーカイブも必要なので、削除せずに残しておく。** `jabara compress` と `jabara decompress` の基本操作は {doc}`../getting-started/tutorial` を参照。

Jabara は浮動小数点テンソルごとに、ベースから同じ名前のテンソルを探す。既定の `xor-delta/1` は、対応するチャンク同士のビット単位の XOR を取り、結果を `bytegroup-zstd/1` で圧縮する。復元した値は元の値とビット単位で一致する。

ベースには完全なアーカイブを使える。差分を連鎖させる場合は、一つ前の差分アーカイブをベースにする。

## 始める前に

空のディレクトリで始め、[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこへ保存して実行する。{doc}`../getting-started/tutorial` と同じく、`torch` extra と `safetensors` が必要である。スクリプトを実行すると、以下の例で使う `checkpoint-1000/` が作成される。

```console
$ python make_checkpoint.py
```

## 二つ目のチェックポイントを作る

次のスクリプトを `make_next_checkpoint.py` として保存する（クローンでは `docs/_snippets/make_next_checkpoint.py` にあり、[GitHub](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_next_checkpoint.py) でも確認できる）。このスクリプトは `checkpoint-1000` から AdamW でさらに 3 ステップ学習し、同じファイル名で `checkpoint-1100` を書き出す。

```{literalinclude} ../../_snippets/make_next_checkpoint.py
:language: python
```

```console
$ python make_next_checkpoint.py
```

## コマンドラインを使う

次のコマンドで、二つのチェックポイントを圧縮・復元し、コーデックを比較する。

1. 以前のチェックポイントを `--keep` 付きで圧縮する。
2. 後のチェックポイントを、そのアーカイブとの差分として圧縮する。
3. 同じ `--base` を指定して復元する。
4. 差分コーデックと通常のコーデックを比較する。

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

1. 最初のコマンドは、次のコマンドのベースになるアーカイブを書き出しつつ、元の `model.safetensors` も残す。
2. 二つ目のコマンドは差分アーカイブを書き出して検証し、`checkpoint-1100/model.safetensors` を削除する。`--base` にはアーカイブでもディレクトリでも指定できる（次の節を参照）。CLI にはコーデック指定オプションがないため、浮動小数点テンソルは `xor-delta/1`、それ以外のテンソルは `zstd/1` で符号化される。
3. `decompress` と `verify` のどちらも同じベースを必要とする。`decompress` は元のファイルを復元し、差分アーカイブを削除する。
4. `--base` を指定すると、`bench` は差分コーデックを候補一覧に加える。オプションの `zipnn` パッケージがインストールされている場合のみ `xor-delta/1` の次に `zipnn/1` の行が出力され、未インストールの場合は標準エラー出力に `jabara: skipped zipnn/1: ...` が表示される。
5. 二つ目の `bench` はディレクトリを読み込み、指定した二つのコーデックを計測して、キー `bench`、`environment`、`rows` を持つ 1 行の JSON を出力する（`...` は実行ごとに変わる部分を表す）。`bench` はアーカイブを書き出さないため、`quant8-linear/1` のような非可逆候補でも明示的な許可は要らない。

`bench` の `--base` には、アーカイブ、safetensors ファイル、torch ファイル、ディレクトリなど `bench` が読み込める任意のパスを指定できる。一部のコーデックだけを比較するには `--candidates` で列挙する。

```console
$ jabara bench checkpoint-1100/model.safetensors --base checkpoint-1000/model.safetensors.jbr --candidates xor-delta/1,bytegroup-zstd/1 --repeats 1
... threads, best of 1, 1 warm-up, chunk ... bytes
xor-delta/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

## チェックポイントのディレクトリ全体を圧縮する

後のチェックポイント内の全ファイルをまとめて差分圧縮するには、以前のチェックポイントのディレクトリを `--base` に指定する。ベースディレクトリ内のすべてのチェックポイントファイルは圧縮済みである必要がある。前の節で `checkpoint-1000/model.safetensors.jbr` は作成済みなので、`optimizer.pt` も圧縮する。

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

- 各テンソルは、ベースディレクトリ内のいずれかのアーカイブに含まれる、名前・dtype・形状が一致するテンソルに対して符号化される。そのため、異なる `max_shard_size` で保存した場合など、二つのチェックポイント間で重みの分割方法が違っていてもよい。
- ベースディレクトリ内のすべてのチェックポイントファイルにアーカイブが存在しなければならない。未圧縮のファイルがあると、何も書き出す前に拒否される。
- `decompress` と `verify` にも同じベースディレクトリを指定する。Jabara はインデックスの CRC-32 で各ベースアーカイブを探す。ベースアーカイブが欠けているか、変更されているか、壊れている場合は、そのアーカイブ名を示して終了ステータス 1 で終了し、すべてのファイルを変更せず残す。
- 単一ファイルを圧縮するときも、`jabara compress checkpoint-1100/optimizer.pt --base checkpoint-1000` のようにベースディレクトリを指定できる。

## 実行全体を最初のチェックポイントとの差分にする

学習を実行すると、通常は一つの親ディレクトリ内に `checkpoint-1000`、`checkpoint-1100` などが並ぶ。`--recursive` と `--delta first` を組み合わせると、最初のチェックポイントを完全なアーカイブとして保存し、以降のチェックポイントをすべて最初のものとの差分として保存する。

```text
$ jabara compress run --recursive --delta first
$ jabara verify run --recursive
$ jabara decompress run --recursive
```

`verify --recursive` と `decompress --recursive` は、同じ階層のチェックポイント、親ディレクトリ自身、アーカイブ自身のチェックポイントのサブディレクトリからインデックスの CRC-32 でベースアーカイブを探すため、ベースをリネームまたは移動しても見つけられる。`decompress --recursive` は最初のチェックポイントを最後に復元する。`first` ではすべての差分アーカイブが完全なアーカイブを参照する。`compress` に `--dry-run` を付けると実行内容を事前に確認できる。チェックポイントの処理順、失敗時の出力行、中断したコマンドを再実行するためのスキップ動作などの詳細は {doc}`../reference/cli` を参照すること。

以降のチェックポイントを使う間は最初のチェックポイントを保持し、圧縮されたままの状態で削除・移動しないこと。最初のチェックポイントだけを単独で `decompress` しようとすると、依存するチェックポイントを復元するか `--keep` を渡すまで拒否される。Python の `decompress_file` と `decompress_dir` でも、`keep=True` を渡さない限り同じ検査が働く。Hugging Face アダプタも同じ配置に対応しており、`Trainer` のローテーション時にも最初のチェックポイントを保持する（{doc}`hugging-face-trainer` を参照）。

## 各チェックポイントを一つ前のものとの差分にする

`--delta previous` を指定すると、各チェックポイントが直前のチェックポイントとの差分として符号化され、二つ目は一つ目の差分、三つ目は二つ目の差分という連鎖になる。コマンドは `first` と同じである。

```text
$ jabara compress run --recursive --delta previous
$ jabara verify run --recursive
$ jabara decompress run --recursive
```

あとから新しいチェックポイントが追加された場合、再度 `compress --recursive --delta previous` を実行すると最後の圧縮済みチェックポイントとの差分として符号化される。各アーカイブが記録するのは直前のベースだけである。読み出し側はその名前とインデックスの CRC-32 をたどって連鎖を解決する。このため、アーカイブ形式に新しいフィールドを追加する必要はない。Jabara 0.1.0 は連鎖を書き出さない。

連鎖を使う場合は次の点に注意する。

- **復元時間が長くなる。** 位置 *k* のチェックポイントを復元するにはテンソルごとに *k* 個のアーカイブを復号する。*n* 個のチェックポイントに対して `decompress --recursive` や `verify --recursive` を実行すると、テンソルごとに約 *n*²/2 個のアーカイブを復号する。`first` ではどのチェックポイントを復元しても、テンソルごとに復号するアーカイブは 1 個増えるだけである。
- **破損時の影響範囲が広い。** アーカイブを一つ失うか壊すと、それより後のチェックポイントがすべて読めなくなる。`first` で単一障害点になるのは最初のチェックポイントだけである。
- **連鎖の長さ制限がある。** 一つのアーカイブが依存できる先行アーカイブは最大 100 個（`jabara.container.MAX_CHAIN`）であり、1 本の連鎖に含められるチェックポイントは最大 101 個である。`compress --delta previous` は上限を超えるチェックポイントを書き出す前に停止し、末尾が `keep a long run as several parents` のメッセージを表示する。Python では `write_archive` と `save_state` が上限を超えるアーカイブを書き出す前に `BaseMismatchError` を発生させる。以前のバージョンが `write_archive` で書いたより長い連鎖は、Python の再帰スタック上限に達するまでライブラリから開いて読み出せる。上限を超えると `Archive.open` 自体は成功するが、読み出し時にこの深さでは連鎖が長すぎて読めない旨の `BaseMismatchError` が発生する。CLI は常に上限を超える連鎖を拒否する。
- **途中のチェックポイントの単独復元が制限される。** 後のチェックポイントが依存しているチェックポイントへの `decompress` は、後のチェックポイントを復元するか `--keep` を渡すまで拒否される。最後のチェックポイントだけを復元するには、`jabara decompress run/checkpoint-3000 --base run/checkpoint-2000` のように直前のチェックポイントを `--base` に渡せば、連鎖の残りを Jabara が隣のディレクトリから自動で見つける。
- **途切れた連鎖の検出。** 連鎖の途中でアーカイブが欠けているか変更されていると、何も復元・削除せずに停止し、欠けているアーカイブ名を示す。直前のベースよりさらに前のアーカイブが欠けている場合は `jabara: <archive>: <owner>: base <name> (index crc <c>) is missing or changed` と表示され、`<owner>` にはそのベースを参照しているアーカイブ名が入る。

重みが最初のチェックポイントから離れ続け、ディスク容量が厳しく、ほとんどのチェックポイントをめったに読み込まない場合は `previous` を選ぶ。連鎖が長くなりすぎないよう、長い学習は複数の親ディレクトリへ分割するとよい。どのチェックポイントも素早く復元したい場合や、連鎖破損のリスクを避けたい場合は `first` を選ぶ。

以下の参考測定は、Apple シリコン搭載ノート PC（Python 3.13、スレッド数 2）上で Jabara 0.2.1 を用いて行ったものであり、Jabara の公式ベンチマークではない。各学習は 8 チェックポイントで、既定の差分コーデックを用いた。サイズと検証時間は 1 回計測した。復元時間は、ファイルが OS キャッシュに載った状態で 3 回計測した中央値である。

二つの合成データ実行では、標準偏差 0.02 の正規分布から生成した 1024 × 1024 行列を三つ持ち、チェックポイントごとに標準偏差 0.0001 の正規分布ステップを加算した（`float32` と `bfloat16` の 2 通り）。三つ目の実行では、ランダムに初期化した 4 層 GPT-2（幅 192、語彙 2048 トークン）を、固定のランダムトークン列 64 本に対して学習率 0.0001 の AdamW で学習し、10 ステップごとに `model.safetensors` と `optimizer.pt` を保存した。

保存サイズは、アーカイブのバイト数を元のファイルのバイト数で割った値である。復元は最後のチェックポイントに対する `jabara decompress`、検証は実行全体に対する `jabara verify --recursive` である。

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

いずれの実行でも `previous` は `first` より保存サイズが小さく、差は `float32` で 2 ポイント、`bfloat16` で 4 ポイント、GPT-2 で 3 ポイントであった。一方で復元時間は連鎖の長さに応じて増え、8 番目のチェックポイントでは full の 5 倍から 11 倍（`first` は 1.5 倍から 2.5 倍）になった。GPT-2 の実行では保存間隔ごとに全重みが大きく変化するため差分の削減幅は小さいが、チェックポイント間の変化が小さい学習ほど効果が大きくなる。削減率はステップ幅と dtype に依存するため、自分のチェックポイントで `jabara bench CHECKPOINT --base EARLIER` を実行して測ること。

## Python を使う

`compress_file`、`decompress_file`、`compress_dir`、`decompress_dir` は `base` としてアーカイブまたはディレクトリのパスを受け取る。`save_state` と `load_state` は開いた `Archive` またはそのリストを受け取る。次の例では、後のチェックポイントのオプティマイザ状態を以前のチェックポイントとの差分として保存する。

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

ベースと一致しないテンソルに備え、差分の `CodecChoice` には必ず `fallback` を指定する（後述の「ベースと一致しないテンソル」を参照）。`fallback` がないと、一致しないテンソルを書き込むときに `MissingBaseError` が発生する。

## アーカイブがベースについて記録すること

差分アーカイブは、ベースのファイル名（ディレクトリは除く）と、ベースのインデックスの CRC-32 を記録する。複数のベースアーカイブを参照するテンソルがある場合はそれらのリストを記録し、アーカイブ形式 2 になる。Jabara 0.1.0 は形式 2 を `ArchiveFormatError` で拒否する。`jabara ls` はベース参照を表示しないため、常にリストを返す `base_refs()` でインデックスから確認する。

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

読み出し側はファイル名ではなく CRC でベースを検査するため、ベースアーカイブをリネームまたは移動しても壊れない。差分符号化されたテンソルを一つも含まないアーカイブはベースを記録せず、開くときにもベースを必要としない。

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

- **ベースを指定しない場合。** ベースなしで差分テンソルを読み出そうとすると `MissingBaseError` が発生する。コマンドラインでは `decompress` と `verify` が `jabara: <archive>: tensor '<name>' is a delta and needs its base archive` と表示して終了ステータス 1 で終了する。
- **異なるベースを指定した場合。** 記録された値とインデックスの CRC が一致しないベースで差分アーカイブを開くと、両方の CRC を示す `BaseMismatchError` が発生する。符号化時に使ったベースアーカイブを指定すること。
- **自身のベースなしで開いた差分アーカイブをベースにした場合。** 差分アーカイブをベースに使うには、そのアーカイブ自身も復号できなければならない。自身のベースなしで開いた場合や、連鎖内の祖先が欠けている場合は、書き出し時に `BaseMismatchError` が発生する。`Archive.open(delta, base=...)` でベース付きで開くか、CLI や `jabara.files` が隣のアーカイブから連鎖のベースを解決できるようディレクトリを渡すこと。祖先が欠けている場合、`BaseMismatchError` は対象のアーカイブと欠けているベースの両方を示す。
- **ベースをその場で上書きしようとした場合。** `write_archive` と `save_state` で、ベースやその連鎖内の先行アーカイブのパスへ書き出そうとすると `ValueError` が発生し、どのファイルも変更されない。ベースを読むのに必要なアーカイブを上書きしてしまうのを防ぐためである。チェックポイントを連鎖させると先行するすべてのアーカイブが最新アーカイブの祖先になるため、それらのパスを再利用するとこのエラーになる。保存ごとに新しいファイル名を使うか、パスを再利用する前に `base` なしの完全なアーカイブを保存すること。
- **`jabara.files` で参照中のベースを上書きしようとした場合。** `jabara.files.compress_file` と `compress_dir` も同様に上書きを拒否し（分割アーカイブの部品も含む）、何も置き換える前に `ValueError` を発生させる。さらに `compress_file` は、出力先をベースとして自動検出できる差分アーカイブが存在する場合も上書きを拒否する（対象は同じディレクトリ、そのサブディレクトリ、親ディレクトリ、および隠しディレクトリやシンボリックリンクを含む同じ階層のすべてのディレクトリ）。壊れたアーカイブも依存先として数えられる。上書きが許可されるのは、出力先の代わりにその差分アーカイブが読み出す別コピーが存在し、Jabara が代替コピーの全体を復号して検査したあとに限られる。ベースを自動検出できないほど離れた場所にある差分アーカイブは調べない。`jabara compress` は、チェックポイントのファイルとそのアーカイブが両方残ってしまうため、すでに出力先が存在すれば常に拒否する。

ベースアーカイブは、それを参照する差分アーカイブが必要な間ずっと保持すること。ベースがなければそれらのアーカイブは読み出せない。

## ベースと一致しないテンソル

名前、dtype、形状がすべて一致するベースのテンソルが参照として使われる。テンソルの役割は一致条件に含まれない。一致するベーステンソルがないテンソルには `CodecChoice` の `fallback` コーデックが使われ、アーカイブにもそのフォールバックコーデックが記録される。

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

この例では、`b` は形状が変わり、`c` は新しく追加されたテンソルであるため、どちらもフォールバックコーデックが使われる。コマンドラインでは、浮動小数点テンソルは `bytegroup-zstd/1` にフォールバックし、それ以外のテンソルは `zstd/1` を使う。

`jabara.bench.compare` は一致しなかったテンソルの数を `fallback_tensors` に記録する。差分候補で一致するベーステンソルが一つも見つからない場合は、計測結果がフォールバックコーデックだけの数値になってしまうため `MissingBaseError` が発生する。ベンチマークの行の詳細は {doc}`compare-codecs` を参照すること。
