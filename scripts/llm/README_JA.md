# LLM 実験

[English](README.md) / 日本語

二つの段階を順に実行する。`train/run_train.py` は因果言語モデルをファインチューニングしてチェックポイントを保存し、
`compare/run_compare.py` はそのチェックポイントに登録済みの全コーデックをかける。どちらのスクリプトも JSON の設定を一つ読み、
JSON の結果ファイルを一つ書く。結果ファイルが同じ `run_key` をすでに記録していれば、何もせずに終わる。
リポジトリのルートで実行する。

設定は `config/llm/<stage>/<script>/` の下にある。

| バリアント | デバイス | 内容 |
|---|---|---|
| `smoke_cpu` | CPU | SmolLM2 のトークナイザと乱数で初期化した 2 層のモデル、6 ステップ、チェックポイント 3 個。二つの段階で約 1 分 |
| `smollm2_135m_adamw`、`smollm2_135m_muon` | CUDA | 論文の実行。研究室クラスタの GPU 1 枚（RTX 3090）で行う |

```bash
uv run python scripts/llm/train/run_train.py config/llm/train/run_train/smoke_cpu.json
uv run python scripts/llm/compare/run_compare.py config/llm/compare/run_compare/smoke_cpu.json
```

## train/run_train.py

```bash
uv run python scripts/llm/train/run_train.py config/llm/train/run_train/smollm2_135m_adamw.json
uv run python scripts/llm/train/run_train.py config/llm/train/run_train/smollm2_135m_muon.json
```

モデルを FP32 のまま `steps` ステップ学習する。学習率は一定で、ウォームアップはない。`random_init` を指定すると、
モデルの設定のうち列挙したフィールドを置き換え、`seed` で引いた乱数の重みから始める。

- `adamw`: すべてのパラメータに `torch.optim.AdamW` を使う。
- `muon`: 隠れ層の 2 次元行列に `torch.optim.Muon`（torch の既定値、`adjust_lr_fn="match_rms_adamw"`）を使い、
  入力埋め込み、出力ヘッド、1 次元のパラメータには AdamW を使う。

学習テキストは Tiny Shakespeare である。初回に `dataset_path` へダウンロードし、実行のたびに `dataset_sha256` と照合する。
各ステップでは `(seed, step)` をシードにした乱数生成器で、`seq_len` トークンの窓を `batch_size` 個選ぶ。
`saves` 個の等間隔なステップで `<out_dir>/step-NNNNNN/model.safetensors` と `<out_dir>/step-NNNNNN/optimizer.pt` を書き、
最後に `<out_dir>/train.json` を書く。

再現性はデバイスによって変わる。どれに当たるかは `train.json` の `expected_bit_reproducible` に記録される。

- CPU: 同じ設定の二回の実行は、同一の損失と同一のチェックポイントファイルを書く。テストで確かめている。
- CUDA: 実行の最初に、PyTorch の再現性の説明が挙げるスイッチ（`torch.use_deterministic_algorithms`、
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`、`cudnn.benchmark = False`、`cudnn.deterministic = True`、FP32 行列積の精度 `highest`）を設定し、
  それぞれを GPU 名とドライバのバージョンとともに `environment` に記録する。`expected_bit_reproducible` はすべてが有効だったときだけ真になる。
  そのとき、同じ GPU の型番、ドライバ、ライブラリのバージョンなら同一のファイルになるはずだが、
  まだ確かめていない。論文の数値をこれに頼る前に、クラスタで確認すること。
- MPS（`--device=mps`）: 二回の実行は数ステップで食い違う。チェックポイントも、そこから求めるすべての数値も実行ごとに変わるので、
  試しに動かすときだけ使う。

`train.json` の中身は次のとおり。

- `config`、`expected_bit_reproducible`、`environment`、`run_key`。`environment` には、数値を計算するパッケージ
  （と CUDA ライブラリの `nvidia-*`）のバージョン、CPU、デバイス、GPU 名とドライバ、torch のスレッド数、決定性のスイッチ、
  `code_sha256`（`src/` 以下の Python ソースとパッケージのバージョンから求める）、シードを記録する。
  開始時刻、ロードアベレージ、git のコミット、ソースがそこから変わっていたかも記録するが、これらは記録のためだけにある。
  `run_key` は、設定、この四つを除く `environment` の全フィールド、モデルのファイル（Hub の `revision`、
  またはローカルのモデルディレクトリの全ファイルの SHA-256）から求めた SHA-256 である。
- `loss`: ステップごとに一つ。そのステップの更新前に計算した、バッチ内の予測トークンに対する交差エントロピーの平均（単位は nat）。
- `dataset`: テキストの URL、SHA-256、バイト数、トークン数。
- `parameters`: 重複を除いたパラメータの要素数（共有された埋め込みは一度だけ数える）。
  `unsaved_names`: `model.safetensors` に入らなかった `state_dict` の名前。safetensors は記憶領域を共有するテンソルについて名前を一つだけ残すからである。
  `optimizer_parameters`: オプティマイザごとのパラメータテンソルの数。
- `checkpoints`: 保存したステップごとの、各ファイルのバイト数と SHA-256。

`train.json` が同じ `run_key` を記録し、そこに並ぶチェックポイントファイルがすべて記録どおりの SHA-256 で存在すれば、実行を省く。
そうでなければ学習を始める前に `train.json` を消す。実行が途中で止まっても、後の段階が最新と取り違える結果は残らない。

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
| `quant8` | 両ファイルの全テンソル | `quant8-linear/1`、`quant8-log/1` |
| `delta_prev` | 両ファイルの全テンソル | 直前のチェックポイントに対する `xor-delta/1`、`sub-delta/1` |
| `delta_first` | 両ファイルの全テンソル | 最初のチェックポイントに対する `xor-delta/1`、`sub-delta/1` |

最初のチェックポイントには差分のセクションがない。二つ目は直前のチェックポイントが最初のものと同じなので、`delta_prev` だけを持つ。
セクションとは別に、各チェックポイントは次のものも持つ。

- `archive_checks`: 可逆な各候補で、また直前のチェックポイントに対する差分の各候補で、チェックポイントを `write_archive` で書き、
  全テンソルを `Archive.read` で読み戻した結果。`tensors` と `identical` はテンソルの数で、
  `errors` は読み戻した内容が違ったテンソルや読み出しで例外が出たテンソルを一つずつ挙げる。
- `bf16_cast`: 重みを bfloat16 にキャストしてから、可逆な各コーデックで符号化した結果。これは非可逆な変換で、学習が書いたファイルではない。
  各要素は `lossless: false` を持ち、FP32 の重みに対するキャストの `max_abs_err` と、何であるかを示す `label` を持つ。
  `raw_bytes` は `quant8` の行と同じく FP32 の重みのバイト数である。セクションにもセクションの合計にも含めない。
- `tar_zstd`: 保存されたままの二つのファイルを `tar` でまとめ、`-T<threads>` を付けた `zstd -3` と `zstd -19` に通した結果。
- `dtypes`: ファイルに保存されたとおりの、ロールごとのテンソルの dtype。

`compare.json` が同じ `run_key` を記録し、対象のファイル（`train.json` と全チェックポイントファイル）が記録どおりの SHA-256 のままなら、実行を省く。
`run_key` は、設定、学習と同じく求めた環境（`device` は `cpu`）、`train.json` の SHA-256（これが全チェックポイントファイルの SHA-256 を記録している）、
`zstd --version` の出力、zstd の実行ファイルの SHA-256 から求めた SHA-256 である。そうでなければ実行の前に `compare.json` と `compare.failed.json` を消す。
チェックポイントファイルは計測の前後に `train.json` と照合する。可逆な行がビット単位で一致しない、デコードが失敗する、
差分コーデックのテンソルが差分なしのコーデックにフォールバックした、bfloat16 へのキャスト後の符号化でバイト列が変わった、
`tar | zstd` の往復でバイト列が変わった、アーカイブから読み戻したテンソルが一致しない、のいずれかが起きると、
`compare.json` の代わりに `compare.failed.json` を書いてエラーで終了する。
`compare.json` を読むとき（`read_result`）も対象のファイルを照合し直し、入力が変わった結果は受け付けない。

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
  `encode_seconds` と `decode_seconds` はその最小値。この秒数に含まれないものは `DESIGN.md` の "Comparison" にある。
- `bit_exact`: デコード結果が入力とバイト単位で一致したか。`max_abs_err`: 非可逆な行の最大絶対誤差で、単位はテンソル自身の値と同じ（デコードが失敗した行では `null`）。
- `fallback_tensors`: 差分の候補がベースなしで符号化したテンソルの数。書き出された `compare.json` では常に 0 である。

デコードの秒数はコーデックだけでなくアロケータの状態にも左右される。エンコード直後の最初の計測デコードは、後の回よりかなり遅くなることがある。
デコードのスループットを示すときは、実行の `repeats`（各レポートの `environment.repeats`）と、
実行したコード（`environment.git_commit`、`git_dirty`、`code_sha256`）を添える。

`totals` は候補ごとに一つで、セクション内の全ロールをまとめる。

- `raw_bytes`、`stored_bytes`: 各行の合計。
- `encode_seconds`、`decode_seconds`: 各行の `encode_seconds`（または `decode_seconds`）、つまり `repeats` 回のパスの最小値の合計。
  デコードが失敗した行があれば `decode_seconds` は `null` になる。
- `encode_mb_per_s`、`decode_mb_per_s`: `raw_bytes / seconds / 1e6`。論文の MB/s の定義と `jabara` CLI の表示に合わせ、MB は 10^6 バイトである。
  複数のチェックポイントにわたるときは、MB/s の平均ではなく、`raw_bytes` の合計を秒数の合計で割る。
- `lossless`、`bit_exact`: すべての行がそうであれば真。`max_abs_err`: 各行の最大値。

`tar_zstd` は圧縮レベルごとに一つ持つ。

- `files_bytes` はディスク上の二つのファイル、`tar_bytes` は tar ストリーム、`stored_bytes` は zstd の出力のバイト数である。
  stored/raw は `stored_bytes / tar_bytes` なので、コーデックの行が含まない safetensors のヘッダと pickle のフレームも数える。
- `encode_process_seconds_all`、`decode_process_seconds_all`: 単位は秒。`tar | zstd` と同じ形で動かした zstd プロセスの、起動から終了までの経過時間である。
  tar は一時ファイルとして zstd の標準入力に渡し、zstd は標準出力の一時ファイルに書く。どちらもページキャッシュにある。
  コーデックの秒数と違い、プロセスの起動とファイルの読み書きを含む。`threads` は圧縮時の `-T` で、展開は 1 スレッドで行う。
  レベル 3 は `repeats` 回実行する。レベル 19 は一回だけ実行する。見たいのはサイズであり、1.6 GB のチェックポイントでは一回に数分かかるからである。
- `bit_exact`: 展開すると元の tar ストリームに戻るか。

計測は他の作業と共有しているかもしれないマシンで行う。実行開始時の混み具合は、
`environment.load_average_1m` と各レポートの `load_average_1m` に記録される。
