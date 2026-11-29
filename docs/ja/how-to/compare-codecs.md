% translated-from: blob 35a8d4c87873
# 自分のチェックポイントでコーデックを比較する

このガイドでは、`jabara bench` と `jabara.bench.compare` で、自分のテンソルに対してコーデックを実行する方法と、レポートの読み方を説明する。例では、スクリプトが書く小さなチェックポイントを使う。

比較では、すべての候補のコーデックを、同じテンソルに、同じチャンク分割と同じスレッドプールで、メモリ上で実行する。アーカイブもファイルも書かない。レポートには、候補と役割の組ごとに一行がある。

## 始める前に

このガイドは、空のディレクトリで、これだけで完結する。{doc}`../getting-started/tutorial` と同じように、[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこに保存して実行する。これは、例で使うチェックポイント `checkpoint-1000/` を書き出す。必要なものは、チュートリアルと同じく、`torch` extra と `safetensors` である。

```console
$ python make_checkpoint.py
```

## コマンドラインで実行する

候補を指定し、`--repeats` を指定する。`--candidates` を省くと、`bench` は、ベースを必要としないすべての可逆なコーデックを実行し、`--base` を渡したときは差分コーデックも実行する。オプションのパッケージがないコーデックは省き、そのコーデックの名前を含む `jabara: skipped ...` を標準エラー出力に一行出す。標準出力のレポートは変わらない。

```console
$ jabara bench checkpoint-1000/model.safetensors --candidates raw/1,zstd/1,bytegroup-zstd/1 --repeats 3
... threads, best of 3, 1 warm-up, chunk ... bytes
raw/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

`--base` を加えると差分コーデックが含まれる（{doc}`delta-checkpoints` を参照）。`--json` を加えると、レポートを JSON で出力する。`PATH` には、アーカイブ、safetensors ファイル、torch のファイル、ディレクトリを指定できる。

## Python で実行する

`load_records` は、コマンドと同じ入力を読む。`candidates_for` はコーデックの ID ごとに候補を一つ作り、`compare` がそれらを実行する。

```{testsetup}
import runpy

runpy.run_path(f"{SNIPPETS}/make_checkpoint.py")
runpy.run_path(f"{SNIPPETS}/make_next_checkpoint.py")
```

```{testcode}
from jabara.bench import BenchReport, candidates_for, compare
from jabara.files import load_records

new = load_records("checkpoint-1100/model.safetensors")
old = load_records("checkpoint-1000/model.safetensors")
candidates = candidates_for(["bytegroup-zstd/1", "xor-delta/1"])
report = compare(new, candidates, base=old, repeats=3, threads=1)

for row in report.rows:
    print(row.candidate, row.role, row.needs_base, row.check_decode, row.bit_exact, row.fallback_tensors)
print(report.environment.threads, report.environment.repeats, report.environment.warmup_passes)
print(BenchReport.model_validate_json(report.model_dump_json()) == report)
```

```{testoutput}
bytegroup-zstd/1 weight False False True 0
xor-delta/1 weight True False True 0
1 3 1
True
```

`report.model_dump_json()` は、`jabara bench --json` が出力する JSON である。スキーマは {doc}`../reference/schemas` にある。

## 秒数に含まれるものと含まれないもの

`encode_seconds` と `decode_seconds` が計測するのは、コーデック自身の処理である。符号化では `Codec.encode` を、復号では `Codec.decode` と、復号した各チャンクの長さと CRC-32 の検査を計測する。対象はその役割に属するテンソルの全チャンクで、メモリ上のバイト列から始めて、スレッドプール上で実行する。スループットは、元のバイト数をこの秒数で割った値である。

スレッドプールの作成、コーデックの構築、チャンクの結合、出力の比較、ファイルへのアクセスは、含まれない。この秒数は、保存や読み込みのうちコーデックが占める部分であり、保存や読み込み全体のコストではない。実際の保存と読み込みには、どの行も計測していない処理が加わる。どの行が影響を受けるかは、二つのフラグで分かる。

- `needs_base` は、その行のテンソルに差分コーデックを使うものがあるとき、真になる。保存と読み込みは、先にベースのテンソル全体を復号する。
- `check_decode` は、その行のテンソルに非可逆なコーデックを使うものがあるとき、真になる。保存では、検査と `max_abs_err` の計算のために、もう一度復号する。

保存では、入力の CRC-32 の計算とファイルへの書き込みも行われ、読み込みではファイルを読む。保存や読み込み全体の時間を測るには、自分のファイルに対する `compress_file` と `decompress_file` を計測すること。

## ウォームアップ、ラウンドの順序、繰り返し

最初の行の前に、パラメータまで含めて異なるコーデックごとに、そのコーデックが最初に符号化するテンソルの先頭から最大 64 KiB を、一度符号化して復号する。これは、スレッドプールのスレッドの起動やコーデックの遅延インポートにかかる時間を、どの行にも含めないためである。次に、役割ごとに、計測しないラウンドを `warmup_passes` 回（1 回）、計測するラウンドを `repeats` 回実行する。一つのラウンドでは、各候補が順に符号化を行い、続けて、符号化したばかりのペイロードを復号する。計測するラウンドでは、候補の順序を一回おきに逆にする。マシンの速度が一定の向きに変化し続けても、すべてのラウンドで特定の候補が有利にならないようにするためである。

計測する符号化と復号の直前には、スレッドプールのスレッドと呼び出し元のスレッドが、計測せずに 0.1 秒間ビジーループを実行する。レポートは、この長さを `spin_seconds` に記録する。計測したマシンでは、これによって、一部の候補では時間のプロセスごとのばらつきが小さくなり、ほかの候補では小さくならなかった。秒数は、上で述べたとおり保存や読み込みのうちコーデックが占める部分であり、保存や読み込みにかかる時間の予測ではない。

`encode_seconds` と `decode_seconds` は、計測した実行のうち最小のものである。`encode_seconds_all` と `decode_seconds_all` には、すべての実行が順に入っている。使い方は次のとおりである。

- `repeats=1` では、計測するラウンドが一つで、指定した順序で実行されるので、候補の位置が時間に影響する。`repeats` が奇数のときは、順方向のラウンドが、逆方向より一回多い。
- ウォームアップと順序の逆転は、位置による影響を抑えるためのものである。その効果は測定していないので、小さな差に頼る比較では、それぞれの順序で実行するか、実行を繰り返すこと。
- 二つの候補の差が、`_all` のリストのばらつきより小さいなら、その差で順位は決められない。
- `jabara bench` の既定は `--repeats 3` である。`compare` の既定は `repeats=1` である。

## 注意して読む行

- **`fallback_tensors`。** 候補が差分コーデックを選んだが、ベースに参照が見つからず、フォールバックを使ったテンソルの数である。その行は、これらのテンソルについてはフォールバックのコーデックを測っていることになる。どのテンソルにも参照がない差分の候補は、行を作らず `MissingBaseError` を発生させる。
- **`decode_error`。** どれかの回の復号で `ChecksumError` が発生すると、その行は読み出し側が出したメッセージを保持し、`decode_seconds` は `None`、`bit_exact` は偽、`max_abs_err` は `None` になる。コマンドは、復号のスループットの代わりに `decode failed (<message>)` を出力する。壊れたコーデックには時間が付かないので、速いコーデックとして順位に入ることはない。
- **`bit_exact` と `lossless`。** `lossless` はコーデック自身のフラグで、`bit_exact` は復号したバイト列から再計算した値である。`NOT EXACT` の行があっても、終了ステータスは 0 なので、行を読むこと。
- **`stored_bytes`。** チャンクのペイロードの長さの合計である。アーカイブのインデックスとマジックバイトは含まないので、ファイルサイズではない。
- **`threads`。** `threads` は、チャンクを符号化するスレッドプールの大きさを決める。`threads` を変えたときに行の時間がどう変わるかは、コーデック自身の挙動で決まる。そのため、行を比べるのは、同じ `threads` で作ったレポートどうしに限ること。

レポートにはメモリの数値がない。

## 公開する数値は、候補ごとに別のプロセスで測る

一つの呼び出しに入った候補どうしは、互いの時間を変えることがある。ビジーループを入れる前にわかった原因の一つは、メモリアロケータである。ある候補が解放したメモリによって、次の候補が新しく割り当てるページの数が決まる。計測する各パスの前のビジーループは、候補どうしが互いに与える影響の大きさを変える。影響がなくなる方向に変わる候補もあれば、大きくなる方向に変わる候補もあるので、一つの呼び出しが公平になるわけではない。一台のマシンで、ビジーループがある場合とない場合について測ったこれらの影響の大きさは、[DESIGN.md の「Comparison」](https://github.com/iamtatsuki05/jabara/blob/main/DESIGN.md#comparison-jabarabench) にある。プロセスは自分のアロケータを元に戻せない。公開する数値は、候補ごとに別のプロセスで測ること。`jabara bench` のコマンドは一回が一つのプロセスなので、コマンドごとに候補を一つだけ指定する。

```console
$ jabara bench checkpoint-1000/model.safetensors --candidates zstd/1 --repeats 3
... threads, best of 3, 1 warm-up, chunk ... bytes
zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
$ jabara bench checkpoint-1000/model.safetensors --candidates bytegroup-zstd/1 --repeats 3
... threads, best of 3, 1 warm-up, chunk ... bytes
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

レポートを残すには `--json` を付ける。サイズ、`bit_exact`、`decode_error` は、すべての候補を一つの呼び出しで実行したときと同じである。時間はプロセスごとにばらつくので、各コマンドを複数回実行し、二つの候補に順位を付ける前にばらつきを比べること。

## 時間は、マシンや設定が違うと比べられない

時間は、プロセッサ、マシンの負荷、`threads`、`repeats`、チャンクサイズ、ライブラリのバージョンに依存する。レポートの `environment` は、これらを記録している。`cpu_model`、`cpu_count`、`load_average_1m`、`threads`、`repeats`、`warmup_passes`、`spin_seconds`、`chunk_size`、そして Python、numpy、zstandard、オプションのパッケージのバージョンである。二つのレポートを比べてよいのは、これらのフィールドで `environment` が一致するときだけである。サイズは、マシンの速度や負荷に依存しない。別のバージョンの `zstandard` では変わることがあり、これも `environment` に記録される。
