% translated-from: blob 6899fe00d4f6
# 自分のチェックポイントでコーデックを比較する

`jabara bench` と `jabara.bench.compare` は、自分のテンソルで候補のコーデックを実行する。比較では、すべての候補を、同じテンソルに対して、同じチャンク分割と同じスレッドプールで、メモリ上で実行する。アーカイブもファイルも書き出さない。レポートには、候補と役割の組ごとに一行がある。

## 始める前に

空のディレクトリで始める。[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこに保存して実行する。{doc}`../getting-started/tutorial` と同じく、`torch` extra と `safetensors` が必要である。このスクリプトは、例で使う `checkpoint-1000/` を書き出す。

```console
$ python make_checkpoint.py
```

## コマンドラインで実行する

候補を指定し、`--repeats` を設定する。`--candidates` を省くと、`bench` はベースを必要としない可逆なコーデックをすべて実行し、`--base` を渡したときは差分コーデックも実行する。オプションのパッケージがないコーデックは実行せず、標準エラー出力の `jabara: skipped <id>: <reason>` の行でそのことを示す。テンソルの dtype をコーデックが受け付けない候補（float64 のテンソルに対する `zipnn/1` など）は、そのテンソルの役割の行を持たず、標準エラー出力に `jabara: skipped <candidate> on role <role>: <reason>` の行が出る。理由の部分は、受け付けなかった最初のテンソルの名前を示し、ほかにもあれば末尾に `(and <n> more tensors)` が付く。safetensors ファイルのテンソルは、FP8 など役割 `other` のバイト列として保持するものを除き、すべて役割 `weight` に入る。そのため float64 のテンソルが一つあれば、そのファイルの `weight` のテンソルすべてで `zipnn/1` は実行されない。欠けた行には必ずこの行がある。行がないことを計測の欠落と読む前に、標準エラー出力を確認する。どの候補もどのテンソルも受け付けないときは、`bench` は終了ステータス 1 で終わる。標準出力にはレポートだけが出る。

```console
$ jabara bench checkpoint-1000/model.safetensors --candidates raw/1,zstd/1,bytegroup-zstd/1 --repeats 3
... threads, best of 3, 1 warm-up, chunk ... bytes
raw/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

`--base` を指定すると差分コーデックが加わり（{doc}`delta-checkpoints` を参照）、`--json` を指定するとレポートを JSON で出力する。`PATH` には、アーカイブ、safetensors ファイル、torch のファイル、ディレクトリのどれでも指定できる。

## Python で実行する

`load_records` はコマンドと同じ入力を読み、`candidates_for` はコーデックの ID ごとに候補を一つ作り、`compare` がそれらを実行する。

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

`report.model_dump_json()` は、`jabara bench --json` が出力する JSON である。JSON スキーマは {doc}`../reference/schemas` にある。

## 秒数に含まれるものと含まれないもの

`encode_seconds` と `decode_seconds` は、メモリ上のチャンクに対するコーデックの処理の時間である。符号化では `Codec.encode` を、復号では `Codec.decode` と、復号した各チャンクの長さと CRC-32 の検査を測る。スループットは、元のバイト数をこの秒数で割った値である。スレッドプールの作成、コーデックの構築、チャンクの連結、出力の比較、ファイルの読み書きは含まない。この秒数は保存や読み込みのうちコーデックが占める部分で、処理全体の時間ではない。保存や読み込みでは、どの行も計測しない処理がほかにも行われる。その処理が入る行は、次の二つのフラグで分かる。

- `needs_base` は、その行のテンソルに差分コーデックを使うものがあるときに真になる。保存でも読み込みでも、チャンクが参照するベースのテンソルのチャンクも復号する。
- `check_decode` は、その行のテンソルに非可逆なコーデックを使うものがあるときに真になる。保存では、検査と `max_abs_err` の計算のために、もう一度復号する。

保存では毎回、入力の CRC-32 の計算とファイルの書き出しも行い、読み込みでは毎回ファイルを読む。`jabara compress` と `compress_file` は、さらに書いたアーカイブをそれぞれ確かめる。アーカイブを復号してファイルを組み立て直し、その CRC-32 を元のファイルの CRC-32 と比べる。どの行もこの時間を測らない。保存や読み込み全体の時間を測るには、自分のファイルで `compress_file` と `decompress_file` の時間を測る。

## ウォームアップ、ラウンドの順序、繰り返し

最初の行の前に、コーデックとパラメータの組ごとに、最大 64 KiB の一部分を符号化しておく。これで、プールのスレッドの起動やコーデックの遅延インポートの時間が、どの行にも入らない。そのあと役割ごとに、計測しないラウンドを `warmup_passes` 回（1 回）実行し、続けて計測するラウンドを `repeats` 回実行する。一つのラウンドでは、各候補が順に一回ずつ符号化と復号を行う。計測するラウンドでは候補の順序を一回おきに逆にするので、マシンの速度が一定の向きに変わり続けても、毎回同じ候補が有利になることはない。計測する符号化と復号の直前に、スレッドプールのスレッドと呼び出し元のスレッドは、計測しないビジーループを 0.1 秒間実行し、レポートはその長さを `spin_seconds` に記録する。出力の行の形式は {doc}`../reference/cli` にある。

`encode_seconds` と `decode_seconds` は計測した実行のうち最小の値で、`encode_seconds_all` と `decode_seconds_all` にはすべての実行が順に入る。次の制限に注意する。

- `repeats=1` では、一回だけの計測ラウンドが指定した順序で実行されるので、候補の位置が時間に影響する。`repeats` が奇数のときは、順方向のラウンドが逆方向より一回多い。
- ウォームアップと順序の逆転は位置による影響を抑えるためのものだが、その効果は測定していない。小さな差に基づいて結論を出すときは、それぞれの順序で実行するか、実行を繰り返す。
- 二つの候補の差が、それぞれの `_all` のリストのばらつきより小さいなら、その差で順位は決められない。
- `jabara bench` の既定は `--repeats 3`、`compare` の既定は `repeats=1` である。

## 注意して読む行

- **`fallback_tensors`。** 候補が差分コーデックを選んだものの、ベースに参照が見つからず、フォールバックを使ったテンソルの数である。それらのテンソルについては、その行はフォールバックのコーデックを測っている。どのテンソルにも参照がない差分の候補では、行は作られず `MissingBaseError` が発生する。
- **`decode_error`。** 復号で `ChecksumError` が発生したことを示す。その行は読み出し側のメッセージを保持し、`decode_seconds` と `max_abs_err` は `None`、`bit_exact` は false になる。壊れたコーデックには復号の時間がないので、速いものとして順位に入ることはない。コマンドは、復号のスループットの代わりに `decode failed (<message>)` を出力する。
- **`bit_exact` と `lossless`。** `lossless` はコーデック自身のフラグで、`bit_exact` は復号したバイト列から計算し直した値である。`NOT EXACT` の行があってもコマンドは終了ステータス 0 で終了するので、各行を読む。
- **`stored_bytes`。** チャンクのペイロードの長さの合計である。アーカイブのインデックスとマジックバイトは含まないので、ファイルサイズではない。
- **`threads`。** チャンクの符号化と復号を行うスレッドプールの大きさである。`threads` に応じて行の時間がどう変わるかはコーデック自身の挙動なので、行を比べるのは、同じ `threads` で作ったレポートどうしに限る。

このレポートでは、メモリの使用量は測らない。

## 公開する数値は、候補ごとに別のプロセスで測る

一つの呼び出しで実行する候補どうしは、互いの時間を変えることがある。原因の一つはメモリアロケータである。ある候補が解放したメモリによって、次の候補がページフォールトで新たに確保しなければならないページの数が決まる。ビジーループは、この影響を一部の候補では小さくし、ほかの候補では大きくするので、一つの呼び出しで比べてもやはり公平にはならない。一台のマシンで、ビジーループがある場合とない場合について測ったこれらの影響の大きさは、[DESIGN.md の「Comparison」](https://github.com/iamtatsuki05/jabara/blob/main/DESIGN.md#comparison-jabarabench) にある。プロセスは自分のアロケータを初期状態に戻せないので、公開する数値は、候補ごとに別のプロセスで測る。`jabara bench` のコマンドは一回が一つのプロセスなので、コマンドごとに候補を一つだけ指定する。

```console
$ jabara bench checkpoint-1000/model.safetensors --candidates zstd/1 --repeats 3
... threads, best of 3, 1 warm-up, chunk ... bytes
zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
$ jabara bench checkpoint-1000/model.safetensors --candidates bytegroup-zstd/1 --repeats 3
... threads, best of 3, 1 warm-up, chunk ... bytes
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

レポートを残すには `--json` を付ける。サイズ、`bit_exact`、`decode_error` は、すべての候補を一つの呼び出しで実行したときと同じである。それでも時間はプロセスごとにばらつくので、各コマンドを複数回実行し、ばらつきを比べてから二つの候補に順位を付ける。

## 時間は、マシンや設定が違うと比べられない

時間は、プロセッサ、マシンの負荷、`threads`、`repeats`、チャンクサイズ、ライブラリのバージョンによって変わる。レポートの `environment` には、`cpu_model`、`cpu_count`、`load_average_1m`、`threads`、`repeats`、`warmup_passes`、`spin_seconds`、`chunk_size` と、Python、`numpy`、`zstandard`、オプションのパッケージのバージョンが記録される。二つのレポートを比べるのは、これらのフィールドで `environment` が一致するときに限る。サイズはマシンの速度や負荷に左右されないが、`zstandard` のバージョンが違うと変わることがある。このバージョンも `environment` に記録される。
