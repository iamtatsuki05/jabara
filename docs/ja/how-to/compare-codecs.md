% translated-from: blob e0cd0425e5ac
# 自分のチェックポイントでコーデックを比較する

`jabara bench` と `jabara.bench.compare` は、手元のテンソルを使って候補コーデックを計測する。すべての候補は、同じテンソル、同じチャンク分割、同じスレッドプールを使ってメモリ上で実行され、ディスクには何も書き出さない。レポートには候補とテンソル役割の組ごとに 1 行が出力される。

## 始める前に

空のディレクトリを用意する。[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこに保存して実行する。{doc}`../getting-started/tutorial` と同じく `torch` extra と `safetensors` が必要であり、実行すると例で使う `checkpoint-1000/` が作られる。

```console
$ python make_checkpoint.py
```

## コマンドラインで実行する

`--candidates` で候補コーデックを指定し、`--repeats` を設定する。`--candidates` を省くと、ベース不要の可逆コーデックがすべて実行され、`--base` を渡した場合は差分コーデックも加わる。オプションパッケージが入っていないコーデックはスキップされ、標準エラー出力に `jabara: skipped <id>: <reason>` と表示される。

候補コーデックがテンソルの dtype に対応していない場合（たとえば float64 のテンソルに対する `zipnn/1`）、その役割の行は出力されない。代わりに標準エラー出力へ `jabara: skipped <candidate> on role <role>: <reason>` が出力され、拒否された最初のテンソル名と、該当テンソルがほかにもある場合は末尾に `(and <n> more tensors)` が付く。safetensors ファイルでは、FP8 のようにバイト列として扱う役割 `other` のテンソルを除き、すべて役割 `weight` になる。そのため float64 のテンソルが 1 つでもあると、そのファイルの `weight` テンソル全体で `zipnn/1` がスキップされる。行が欠けていることを計測漏れと判断する前に、まず標準エラー出力を確認する。どの候補もテンソルを 1 つも受け付けない場合、`bench` は終了ステータス 1 で終了する。標準出力にはレポートだけが出る。

```console
$ jabara bench checkpoint-1000/model.safetensors --candidates raw/1,zstd/1,bytegroup-zstd/1 --repeats 3
... threads, best of 3, 1 warm-up, chunk ... bytes
raw/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

`--base` を渡すと差分コーデックを含められ（{doc}`delta-checkpoints` を参照）、`--json` を付けるとレポートを JSON で出力できる。`PATH` にはアーカイブ、safetensors ファイル、torch ファイル、ディレクトリのいずれも指定できる。

## Python で実行する

`load_records` は CLI と同じ入力を読み込み、`candidates_for` はコーデック ID ごとに候補を作り、`compare` が比較を実行する。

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

`report.model_dump_json()` は `jabara bench --json` と同じ JSON を返す。JSON スキーマは {doc}`../reference/schemas` を参照する。

## 秒数に含まれるものと含まれないもの

`encode_seconds` と `decode_seconds` は、メモリ上のチャンクに対するコーデック処理の時間だけを測る。具体的には、符号化では `Codec.encode`、復号では `Codec.decode` に加えて復号後チャンクの長さと CRC-32 の検査が含まれる。スループットは元のバイト数をこの秒数で割った値である。スレッドプールの作成、コーデックの構築、チャンクの連結、出力の比較、ファイル I/O は含まれない。これらの秒数は保存・読み込み全体のうちコーデックが占める時間であり、処理全体の所要時間ではない。実際の保存や読み込みで追加の未計測処理が発生する行は、次の二つのフラグで示される。

- `needs_base` は、その行のテンソルに差分コーデックを使うものがあるときに真になる。実際の保存と読み込みでは、参照先のベーステンソルのチャンクも復号する。
- `check_decode` は、その行のテンソルに非可逆なコーデックを使うものがあるときに真になる。実際の保存では、検証と `max_abs_err` の計算のためにもう一度復号する。

実際の保存では入力の CRC-32 計算とファイル書き出しも毎回行われ、読み込みではファイル読み出しが発生する。さらに `jabara compress` と `compress_file` は、書き出したアーカイブを復号してファイル全体の CRC-32 を組み立て直し、元ファイルの CRC-32 と比べて検証する。これらの時間はレポートに含まれない。保存や読み込み全体の時間を測るには、手元のファイルで `compress_file` と `decompress_file` の実行時間を計測する。

## ウォームアップ、ラウンドの順序、繰り返し

計測を始める前に、コーデックとパラメータの組ごとに最大 64 KiB の一部を符号化しておく。これにより、スレッドプールのスレッド起動やコーデックの遅延インポートの時間が各行に混入しない。続いて役割ごとに、未計測のラウンドを `warmup_passes` 回（既定は 1 回）、計測ラウンドを `repeats` 回実行する。1 ラウンド内で各候補が順に 1 回ずつ符号化と復号を行う。計測ラウンドでは候補の順序を 1 回おきに反転させるため、マシン速度が一方向にドリフトしても同じ候補ばかり有利にはならない。計測する符号化と復号の直前には、スレッドプールのスレッドと呼び出し元スレッドが 0.1 秒間の未計測ビジーループを実行し、その時間が `spin_seconds` に記録される。出力行の形式は {doc}`../reference/cli` を参照する。

`encode_seconds` と `decode_seconds` は計測ラウンドの最小値であり、`encode_seconds_all` と `decode_seconds_all` には全ラウンドの値が順に記録される。次の点に注意する。

- `repeats=1` では計測ラウンドが 1 回だけ指定順で実行されるため、候補の並び順が時間に影響する。`repeats` が奇数の場合、順方向のラウンドが逆方向より 1 回多い。
- ウォームアップと順序反転は位置の影響を抑えるための措置だが、その効果自体は計測していない。わずかな差で判断する場合は、順序を入れ替えて実行するか、計測自体を繰り返す。
- 二つの候補の差がそれぞれの `_all` リストのばらつきより小さい場合、その差で優劣は決められない。
- `jabara bench` の既定値は `--repeats 3` であり、`compare` の既定値は `repeats=1` である。

## 注意して読む行

- **`fallback_tensors`。** 差分候補をベースと比べた結果、参照が見つからずフォールバック先のコーデックを使ったテンソル数である。それらのテンソルについてはフォールバック先コーデックの計測値になる。どのテンソルにも参照が見つからない差分候補は、行を作らず `MissingBaseError` を発生させる。
- **`decode_error`。** 復号時に `ChecksumError` が発生したことを示す。行には読み出し側のメッセージが残り、`decode_seconds` と `max_abs_err` は `None`、`bit_exact` は偽になるため、壊れたコーデックが高速として並ぶことはない。CLI では復号スループットの代わりに `decode failed (<message>)` を表示する。
- **`bit_exact` と `lossless`。** `lossless` はコーデック自身が宣言するフラグであり、`bit_exact` は復号したバイト列から実際に検査した値である。`NOT EXACT` の行があっても CLI は終了ステータス 0 で終了するため、出力行を確認する。
- **`stored_bytes`。** チャンクのペイロード長の合計である。アーカイブのインデックスとマジックバイトを含まないため、最終的なファイルサイズより小さい。
- **`threads`。** チャンクの符号化・復号に使うスレッドプールの大きさである。並列化による伸び方はコーデックごとに異なるため、同じ `threads` で作ったレポートどうしで比較する。

このレポートではメモリ使用量は計測しない。

## 公開する数値は、候補ごとに別のプロセスで測る

同じプロセス内で実行する候補どうしは、互いの実行時間に影響することがある。原因の一つはメモリアロケータである。ある候補が解放したメモリによって、次の候補がページフォールトで新たに確保するページ数が変わる。ビジーループはこの影響を一部の候補では抑え、別の候補では大きくするため、1 回の呼び出しでは条件がそろわない。1 台のマシンでビジーループの有無による影響を測った結果は、[DESIGN.md の「Comparison」](https://github.com/iamtatsuki05/jabara/blob/main/DESIGN.md#comparison-jabarabench) にある。プロセスはアロケータを初期状態に戻せないため、公開する数値を測るときは候補ごとに別プロセスで実行する。`jabara bench` は 1 回の実行が 1 プロセスになるため、コマンドごとに候補を 1 つだけ指定する。

```console
$ jabara bench checkpoint-1000/model.safetensors --candidates zstd/1 --repeats 3
... threads, best of 3, 1 warm-up, chunk ... bytes
zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
$ jabara bench checkpoint-1000/model.safetensors --candidates bytegroup-zstd/1 --repeats 3
... threads, best of 3, 1 warm-up, chunk ... bytes
bytegroup-zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

各レポートを保存するには `--json` を付ける。サイズ、`bit_exact`、`decode_error` は複数候補をまとめて実行したときと変わらない。それでもプロセスごとに時間はばらつくため、各コマンドを複数回実行し、ばらつきを比べてから候補の順位を判断する。

## 時間は、マシンや設定が違うと比べられない

実行時間は CPU、マシンの負荷、`threads`、`repeats`、チャンクサイズ、ライブラリのバージョンに左右される。レポートの `environment` には、`cpu_model`、`cpu_count`、`load_average_1m`、`threads`、`repeats`、`warmup_passes`、`spin_seconds`、`chunk_size` に加え、Python、`numpy`、`zstandard`、オプションパッケージのバージョンが記録される。二つのレポートの時間を比べるのは、これらの `environment` フィールドが一致するときに限る。圧縮後サイズは CPU 速度や負荷には依存しないが、`zstandard` のバージョンが変わると変化することがあり、そのバージョンも `environment` に記録される。
