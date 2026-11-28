# LLM 実験

[English](README.md) / 日本語

二つの段階を順に実行する。`train/run_train.py` は因果言語モデルをファインチューニングしてチェックポイントを保存し、
`compare/run_compare.py` はそのチェックポイントに登録済みの全コーデックをかける。どちらのスクリプトも JSON の設定を一つ読み、
JSON の結果ファイルを一つ書く。結果ファイルが同じ設定と入力をすでに記録していれば、何もせずに終わる。
リポジトリのルートで実行する。

## train/run_train.py

```bash
uv run python scripts/llm/train/run_train.py config/llm/train/run_train/smollm2_135m_adamw.json
uv run python scripts/llm/train/run_train.py config/llm/train/run_train/smollm2_135m_muon.json
```

モデルを FP32 のまま `steps` ステップ学習する。学習率は一定で、ウォームアップはない。

- `adamw`: すべてのパラメータに `torch.optim.AdamW` を使う。
- `muon`: 隠れ層の 2 次元行列に `torch.optim.Muon`（torch の既定値、`adjust_lr_fn="match_rms_adamw"`）を使い、
  入力埋め込み、出力ヘッド、1 次元のパラメータには AdamW を使う。

学習テキストは Tiny Shakespeare である。初回に `dataset_path` へダウンロードし、実行のたびに `dataset_sha256` と照合する。
各ステップでは `(seed, step)` をシードにした乱数生成器で、`seq_len` トークンの窓を `batch_size` 個選ぶ。
`saves` 個の等間隔なステップで `<out_dir>/step-NNNNNN/model.safetensors` と `<out_dir>/step-NNNNNN/optimizer.pt` を書き、
最後に `<out_dir>/train.json` を書く。

`train.json` の中身は次のとおり。

- `config`、`environment`（各パッケージのバージョン、CPU、デバイス、git のコミットとソースがそこから変わっていたか、シード、ロードアベレージ、
  `code_sha256`）と、設定と `code_sha256` から求めた SHA-256 である `run_key`。
  `code_sha256` は `src/` 以下の Python ソースと、`environment.packages` に並ぶパッケージのバージョンから求める。
- `loss`: ステップごとに一つ。そのステップの更新前に計算した、バッチ内の予測トークンに対する交差エントロピーの平均（単位は nat）。
- `dataset`: テキストの URL、SHA-256、バイト数、トークン数。
- `parameters`: 重複を除いたパラメータの要素数（共有された埋め込みは一度だけ数える）。
  `unsaved_names`: `model.safetensors` に入らなかった `state_dict` の名前。safetensors は記憶領域を共有するテンソルについて名前を一つだけ残すからである。
- `checkpoints`: 保存したステップごとの、各ファイルのバイト数と SHA-256。

`train.json` が同じ `run_key` を記録し、そこに並ぶチェックポイントファイルがすべて記録どおりの SHA-256 で存在すれば、実行を省く。
CPU では同じ設定の二回の実行が同一のファイルを生む。MPS と CUDA では一致しないことがある。

## compare/run_compare.py

```bash
uv run python scripts/llm/compare/run_compare.py config/llm/compare/run_compare/smollm2_135m_adamw.json
uv run python scripts/llm/compare/run_compare.py config/llm/compare/run_compare/smollm2_135m_muon.json
```

`train_result` が指す `train.json` を読み、各チェックポイントファイルをそこに記録された SHA-256 と照合してから、
`<out_dir>/compare.json` を書く。`zstd` コマンドが `PATH` 上にある（または設定の `zstd` で指定されている）必要がある。
システムに zstd がなければ `nix shell nixpkgs#zstd --command uv run python scripts/llm/compare/run_compare.py ...` で実行できる。

チェックポイントごとに次のセクションを実行する。各セクションは `jabara.bench.compare` の呼び出し一回で、
その `BenchReport` をそのまま埋め込む。

| セクション | テンソル | 候補 |
|---|---|---|
| `lossless` | 両ファイルの全テンソル | ベースを必要としない登録済みの可逆コーデックすべて |
| `quant8` | `optimizer.pt` のテンソル | `quant8-linear/1`、`quant8-log/1` |
| `delta_prev` | 両ファイルの全テンソル | 直前のチェックポイントに対する `xor-delta/1`、`sub-delta/1` |
| `delta_first` | 両ファイルの全テンソル | 最初のチェックポイントに対する `xor-delta/1`、`sub-delta/1` |
| `bf16_cast` | bfloat16 にキャストした重み（ロール `weight_bf16_cast`） | `lossless` と同じ |

最初のチェックポイントには差分のセクションがない。二つ目は直前のチェックポイントが最初のものと同じなので、`delta_prev` だけを持つ。
`bf16_cast` は保存した重みをキャストしたもので、学習が書いたファイルではない。
その `raw_bytes` は bfloat16 のバイト数で、`weight` の行の半分になる。
これに加えて、保存されたままの二つのファイルを `tar` でまとめ、`-T<threads>` を付けた `zstd -3` と `zstd -19` に通す。

`compare.json` が同じ `run_key`（設定、`code_sha256`、チェックポイントファイルの SHA-256 から求めた値）を記録していれば、実行を省く。
したがってコードを変えるか学習をやり直すと、比較も再実行される。チェックポイントファイルは計測の前後に `train.json` と照合する。可逆な行がビット単位で一致しない、デコードが失敗する、
差分コーデックのテンソルが差分なしのコーデックにフォールバックした、`tar | zstd` の往復でバイト列が変わった、のいずれかが起きると、
`compare.json` を消し、代わりに `compare.failed.json` を書いてエラーで終了する。

## compare.json の読み方

各セクションの `report.rows` は候補とロールの組ごとに一行を持つ。ロールは次のとおり。
`weight` は `model.safetensors` のテンソル、`adam_m` と `adam_v` は AdamW の `exp_avg` と `exp_avg_sq`
（Muon の実行では埋め込みと 1 次元のパラメータの分だけ）、`muon_momentum` は Muon の `momentum_buffer`、
`step` は AdamW のステップカウンタ（パラメータごとに 4 バイトのテンソルが一つ）である。

- `raw_bytes`、`stored_bytes`: 単位はバイト。stored/raw は `stored_bytes / raw_bytes` で、元のサイズに対して残る割合を表す（小さいほど縮んでいる）。
  `stored_bytes` はチャンクのペイロードの合計で、アーカイブのインデックスは含まない。
  `step` のテンソルは 4 バイトしかなく、コーデックのフレームより小さい。そのため `step` ロールの比は `raw/1` 以外のどのコーデックでも 1 を超える。
- `encode_seconds_all`、`decode_seconds_all`: 単位は秒。計測したパス（`repeats` 回）ごとに一つで、
  それぞれ `threads` スレッドのプール上で、ロールの全テンソルの全チャンクをコーデックが処理した経過時間である。
  チャンクは 16 MiB なので、それより小さいテンソルは一つのスレッドで処理される。
  `encode_seconds` と `decode_seconds` はその最小値。スループットは `raw_bytes / seconds` で求める。
  この秒数に含まれないものは `DESIGN.md` の "Comparison" にある。
- `bit_exact`: デコード結果が入力とバイト単位で一致したか。`max_abs_err`: 非可逆な行の最大絶対誤差で、単位はテンソル自身の値と同じ（デコードが失敗した行では `null`）。
- `fallback_tensors`: 差分の候補がベースなしで符号化したテンソルの数。書き出された `compare.json` では常に 0 である。

`totals` は候補ごとに一つで、セクション内の全ロールについて `raw_bytes` と `stored_bytes` を合計したものと、
*i* 番目の要素が各ロールの *i* 回目のパスの合計である `encode_seconds_all` と `decode_seconds_all` を持つ。
`lossless` と差分のセクションではチェックポイント全体、`quant8` ではオプティマイザ状態全体にあたる。

`tar_zstd` は圧縮レベルごとに一つ持つ。

- `files_bytes` はディスク上の二つのファイル、`tar_bytes` は tar ストリーム、`stored_bytes` は zstd の出力のバイト数である。
  stored/raw は `stored_bytes / tar_bytes` なので、コーデックの行が含まない safetensors のヘッダと pickle のフレームも数える。
- `encode_seconds_all`、`decode_seconds_all`: 単位は秒。メモリ上の tar ストリームに対する zstd プロセスの経過時間で、
  プロセスの起動とパイプを含む。`threads` は圧縮時の `-T` で、展開は 1 スレッドで行う。レベル 3 は `repeats` 回実行する。レベル 19 は一回だけ実行する。
  見たいのはサイズであり、1.6 GB のチェックポイントでは一回に数分かかるからである。
- `bit_exact`: 展開すると元の tar ストリームに戻るか。

計測は他の作業と共有しているかもしれないマシンで行う。実行開始時の混み具合は、
`environment.load_average_1m` と各レポートの `load_average_1m` に記録される。
