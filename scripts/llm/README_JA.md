# LLM 実験

[English](README.md) / 日本語

四つの段階がある。`train/run_train.py` は因果言語モデルをファインチューニングしてチェックポイントを保存する。
残りの三つはその `train.json` を読む。`compare/run_compare.py` はそのチェックポイントに登録済みの全コーデックをかけ、
`resume/run_resume.py` は Jabara のアーカイブと元のチェックポイントのそれぞれから学習を再開し、
`overhead/run_overhead.py` は `Trainer` のチェックポイント保存と読み込みの時間を Jabara の有無で測る。
どのスクリプトも JSON の設定を一つ読み、JSON の結果ファイルを一つ書く。結果ファイルが同じ `run_key` をすでに記録していれば、
何もせずに終わる。リポジトリのルートで実行する。

設定は `config/llm/<stage>/<script>/` の下にある。

| バリアント | デバイス | 内容 |
|---|---|---|
| `smoke_cpu` | CPU | SmolLM2 のトークナイザと乱数で初期化した 2 層のモデル、6 ステップ、チェックポイント 3 個。四つの段階で約 1 分 |
| `smollm2_135m_adamw`、`smollm2_135m_muon` | CUDA | 論文の実行。研究室クラスタの GPU 1 枚（RTX 3090）で行う |

```bash
uv run python scripts/llm/train/run_train.py config/llm/train/run_train/smoke_cpu.json
uv run python scripts/llm/compare/run_compare.py config/llm/compare/run_compare/smoke_cpu.json
uv run python scripts/llm/resume/run_resume.py config/llm/resume/run_resume/smoke_cpu.json
uv run python scripts/llm/overhead/run_overhead.py config/llm/overhead/run_overhead/smoke_cpu.json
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

## フレームワーク内での学習

`resume` と `overhead` は `train.json` の実行を Hugging Face の `Trainer` の中で、`resume` はさらに PyTorch Lightning
の中でも学習する（`src/jabara_experiments/llm/frameworks.py`）。モデルと初期重み、オプティマイザ、勾配クリッピング、
各ステップのバッチは学習段階と同じにする。オプティマイザは Muon の二つをまとめて進める `torch.optim.Optimizer` 一つで、
各フレームワークにはオプティマイザが一つに見え、`optimizer.pt` は学習段階と同じ `{名前: state_dict}` の形になる。
バッチは学習段階と同じくステップ番号で決まる。`Trainer` は `sequential` サンプラでステップ順に読み、再開時は学習済みの
ステップの分を読み飛ばす。Lightning のモジュールはステップ `global_step + 1` のバッチを自分で引く。各実行は各ステップの
`input_ids` の SHA-256 を記録し、同じステップの学習段階のバッチと一致しなければ段階は失敗する。CPU では記録した損失が
`train.json` の損失とビット単位で一致し、その差を `resume.json` に記録する。

## resume/run_resume.py

```bash
uv run python scripts/llm/resume/run_resume.py config/llm/resume/run_resume/smollm2_135m_adamw.json
uv run python scripts/llm/resume/run_resume.py config/llm/resume/run_resume/smollm2_135m_muon.json
```

各フレームワークは `from_step` まで学習し、そこで得た状態を条件（アーム）ごとに 1 回ずつ保存する。どの保存も同じメモリ上の
状態から行う。

| フレームワーク | アーム | 保存のしかた |
|---|---|---|
| `Trainer` | `original` | `Trainer` 自身の保存（`attach` が包むメソッド `Trainer._save_checkpoint`） |
| `Trainer` | `jabara` | 同じ保存を `jabara.hf.attach(trainer, threads=...)` 付きで行う。可逆 |
| `Trainer` | `lossy_codecs` の各コーデック | `attach(..., allow_lossy=True, assign=...)`。`lossy_roles` のロールにそのコーデックを使い、重みを含む他のテンソルは既定の可逆コーデックのまま |
| Lightning | `original` | 既定のチェックポイント IO での `Trainer.save_checkpoint` |
| Lightning | `jabara` | 同じ呼び出しを `JabaraCheckpointIO(threads=...)` で行う。非可逆コーデックは受け付けない |

`lossy_roles` のロール名は、`jabara.files` が `optimizer.pt` のテンソルに付ける名前に従う。`adam_m`、`adam_v`、
そして Muon の `momentum_buffer` は `momentum` になる（比較段階では同じバッファを `muon_momentum` として読む）。
論文用の設定は `adam_m` と `adam_v`、Muon ではさらに `momentum` を指定する。オプティマイザが持つすべてのモーメントに
同じコーデックを使い、重みと `step` は可逆のままにする。

続いて、実行ごとに新しいトレーナーが `from_step + resume_steps` まで学習を再開する。`original_a` と `original_b` は
`original` から Jabara なしで、他のアームはそれぞれ自分のチェックポイントから Jabara 付きで再開する。`original_a` と
`original_b` は同じファイルを読むので、両者の差はデバイスの実行ごとのばらつきの下限になる。`resume.json` は
フレームワーク（`hf`、`lightning`）ごとに次を持つ。

- `loss_before`、`batch_sha256_before`: チェックポイントを保存した実行のステップ 1 から `from_step` まで。
  `saved_state_sha256`: 保存したモデルとオプティマイザの状態の全テンソルにわたる SHA-256。
- `checkpoints`: アームごとのパス、全ファイルのサイズと SHA-256、アーカイブならロールごとのコーデック、サイズ、
  アーカイブが記録した最大誤差。
- `runs`: 再開した実行ごとの `loss`（ステップ `from_step + 1` 以降に記録した損失。定義は `train.json` と同じ。NaN や
  無限大の損失もそのまま残し、JSON の定数 `NaN`、`Infinity`、`-Infinity` として書く。Python の `json` はこれを読み戻せる）、
  `batch_sha256`、`read_archives`（再開中に Jabara の読み込み処理が読んだすべてのアーカイブを段階自身が記録したもの。元の
  ファイルからの再開では空）、`loaded_state_sha256`（読み込み後、学習開始時の状態）、`restored_state`（その状態を、`original_a` が読み込む保存時の状態と
  テンソルごとに比べた結果。比べた数 `tensors`、異なるテンソルの名前 `differing`、すべて一致したかを示す `identical`）、`optimizer_max_abs_err`（読み込んだオプティマイザの
  状態と `original_a` が読み込んだ状態との、ロールごとの最大絶対差）。
- `diffs`: 各実行と `original_a` の比較（`max_abs` は再開後の各ステップの損失の差の絶対値の最大、`final_abs` は最後の
  ステップでの差、`identical_steps` は損失が一致したステップ数）。最後に、`loss_before` と `original_a` の損失をつないだものと
  `train.json` の損失の比較（`against: train_stage`）。どちらかの損失があるステップで NaN か無限大なら、その実行は発散した
  とみなす。`diverged_at_step` はそのような最初のステップ、`max_abs` と `final_abs` は `null`、`max_abs_before_divergence`
  はそれより前のステップでの差の最大になる（最初のステップで発散した場合は `null`）。損失が一度有限でなくなると、
  `Trainer` の損失の累積値が NaN のままになるので、それ以降のステップはすべて NaN と記録される。発散していなければ `diverged_at_step` と `max_abs_before_divergence` は `null`。

`expected_bit_reproducible` は、この実行が数値をビット単位で再現すると見込めるかを、再開段階自身のデバイスと決定性の
設定から示す（`train.expected_bit_reproducible` は学習の実行についての値）。

論文の数値はこれらのフィールドから取る。値が一つのキーは AdamW の設定から取り、Muon の設定の値を併記する。

- `resume-steps` は `config.resume_steps`。
- `resume-maxdiff-hf` と `resume-maxdiff-lightning` は `hf.diffs` と `lightning.diffs` の `jabara` の `max_abs` で、
  その実行の `restored_state.identical` と合わせて引用する。小さなモデルでは、テンソルが変わってもすべての損失が
  一致することがあるからである。
- `resume-maxdiff-baseline` は `original_b` の `max_abs` で、フレームワークごとに記録する。論文は大きい方を引用する。
- `quant-resume-codec` と `quant-resume-loss-diff`: `lossy_codecs` の両方を実行し、論文はそれぞれについてデータが示す
  ことを述べる。引用する損失の差は `hf.diffs` の非可逆の実行の `max_abs`（再開後のステップでの最大）で、`final_abs` も
  併せて記録する。`diverged_at_step` が設定された実行には引用できる差がないので、論文はそのステップで発散したと書く。

次の場合、段階は `resume.json` の代わりに `resume.failed.json` を書いて失敗する。`train.json`、チェックポイントより前、
または `original_a`、`original_b`、`jabara` で損失が NaN か無限大になった（非可逆の実行は発散してよく、どこで発散したかを
`diffs` が記録する）、あるステップが別のバッチで学習した、
実行のステップ数が違う、可逆の実行が保存した状態と異なる状態を読み込んだ、非可逆の実行が保存した状態をそのまま読み込んだ、
Jabara のチェックポイントに元の `model.safetensors` や `optimizer.pt` が残っているかアームと異なるコーデックが入っている、
`lossy_roles` のロールにテンソルがない、非可逆の実行の読み込み後のオプティマイザの誤差（`optimizer_max_abs_err`）が
`lossy_roles` のロールについてアーカイブの記録した誤差と異なる、保存後にチェックポイントのファイルが変わった、実行の名前が読んだものと合わない
（`original_a` と `original_b` はアーカイブを読まず、他の実行は自分の名前のチェックポイントのアーカイブだけを読む）。チェックポイントは
`<out_dir>/hf/checkpoints` と `<out_dir>/lightning/checkpoints` に残る。`resume.json` が同じ `run_key`（設定、環境、
`train.json` の SHA-256）を記録していれば実行を省略し、そうでなければ先に `resume.json`、`resume.failed.json`、
両ディレクトリを削除する。CPU では可逆の差はすべて 0.0 になり、テストがそれを確かめる。

## overhead/run_overhead.py

```bash
export JABARA_LOCAL_SCRATCH=/path/to/node-local/dir  # 下の「work_dir の選び方」を参照
uv run python scripts/llm/overhead/run_overhead.py config/llm/overhead/run_overhead/smollm2_135m_adamw.json
uv run python scripts/llm/overhead/run_overhead.py config/llm/overhead/run_overhead/smollm2_135m_muon.json
```

`Trainer` が `train_steps` ステップ学習し、同じメモリ上の状態をアームごとに `saves` 回、`<work_dir>/hf` に保存する。
順序は plain、jabara、jabara、plain と交互にする。`plain` は `Trainer` 自身の保存、`jabara` は同じ保存を
`attach(trainer, threads=threads)` 付きで行う。

- 保存時間: 標本ごとに二つ記録する。`blocking_seconds` は、`Trainer` がチェックポイントのたびに呼ぶメソッド
  `Trainer._save_checkpoint` 1 回の実時間で、学習が保存を待つ時間にあたる。どちらのアームも `Trainer` によるモデル、
  オプティマイザ、スケジューラ、乱数状態、トレーナー状態の書き出しを含む。`jabara` はさらに `model.safetensors` と
  `optimizer.pt` の圧縮、各アーカイブの fsync と検証、元ファイルの削除を含む。`durable_seconds` は、同じ開始時点から、
  チェックポイントの全ファイルとそのディレクトリの fsync が終わるまでの時間で、両方のアームで測る。plain の `Trainer` は
  ファイルをページキャッシュに残したまま戻るが、`attach` はアーカイブを fsync 済みなので、ストレージに書き終えた保存どうしを
  比べるなら `durable_seconds` を使う。各保存は新しいチェックポイントのディレクトリに書き（直前の保存のディレクトリは別の
  場所に移してある）、その前に `os.sync()` で未書き込みのページをすべてストレージに書き出すので、別の保存の書き戻しを負担する
  標本はない。CUDA では計測する各呼び出しの最後に `torch.cuda.synchronize()` を行う。
- 読み込み時間: 新しい `Trainer` がそのアームの最後のチェックポイントから再開し（`jabara` は `attach` 付き）、
  `attach` が包む二つの読み込み処理の時間を測る。`_load_from_checkpoint`（`model_seconds`）と
  `_load_optimizer_and_scheduler`（`optimizer_seconds`）で、Jabara の場合はアーカイブからの元ファイルの復元
  （アーカイブの隣に書いて fsync する）と、読み込み後の削除を含む。アームと `page_cache` の状態ごとに `loads` 回、
  順序を交互にして測る。
- 標本の前に、アームごとに計測しない保存と読み込みを 1 回ずつ行う。プロセス内の最初の呼び出しにかかる費用を、
  どちらのアームの最初の標本も負担しないようにするためである。
- ページキャッシュ: `warm` は読み込みの前にチェックポイントの全ファイルを 1 回読む。`cold` は `os.sync()` の後、
  `posix_fadvise(POSIX_FADV_DONTNEED)` でファイルのページを捨てる（Linux のみ）。`resident_fraction` は読み込みの直前に
  `mincore(2)` がキャッシュ済みと報告したページの割合である。`warm` で 1.0 未満、`cold` で 0.0 を超える標本があれば
  段階は失敗する。ページを捨てた後に 1 ページでもキャッシュに残っていれば、その標本は cold ではないからである。
  `mincore` が見るのはこのノードのページキャッシュだけなので、ネットワークファイルシステム（NFS、Lustre、GPFS、BeeGFS、
  CIFS、Ceph、FUSE など）ではサーバーが自分のキャッシュからページを返しうる。そこでは段階は実行前に `cold` を拒否する。
  論文用の設定は両方の状態を測る。

`overhead.json` は全標本（`saves`、`loads`。それぞれ `order` と `arm` を持つ）、要約（`save_blocking_seconds[arm]`、
`save_durable_seconds[arm]`、
`load_seconds[page_cache][arm]`。`samples`、`mean`、標本標準偏差 `stdev`、`min`、`max`）、保存した各チェックポイントの
ファイルサイズ（`saves[i].files`。圧縮前と圧縮後）、`raw_tensor_bytes`（`model.safetensors` と `optimizer.pt` の
テンソルの大きさ）、`storage`（解決済みの `work_dir` と、そのマウントポイント、ファイルシステムの種類、デバイス）、
`config.threads` を持つ。論文の `save-checkpoint-gb` は `raw_tensor_bytes / 1e9`、`save-seconds-plain` と
`save-seconds-jabara` は `Trainer` が待つ時間 `save_blocking_seconds[arm].mean` で、`save_durable_seconds[arm].mean` を
併記する。`load-seconds-plain` と `load-seconds-jabara` は
`load_seconds[state][arm].mean` で、ノードローカルの `work_dir` 上で `warm` と `cold` の両方を記録する。`setup-threads` の `attach` の分は `config.threads` である。plain の保存がアーカイブを
書いたか元ファイルを欠く、jabara の保存が元ファイルを残したかアーカイブを欠く、読み込みが保存したものと異なる状態を復元した、
読み込み時のページキャッシュが標本の示す状態になかった、のいずれかで段階は `overhead.failed.json` を書いて失敗する。省略と再実行の規則は `resume` と同じである。

計測値はマシン次第である。論文用の設定はノート PC ではなくクラスタのノードで実行し、`environment`（CPU、GPU、
ロードアベレージ）と `storage` を添えて引用する。

### work_dir の選び方

`overhead.json` は `out_dir` に、段階が時間を測るチェックポイントは `work_dir` に書き、`storage` は後者を記述する。
`work_dir` の中の `$NAME` と `${NAME}` は環境変数で置き換え、未設定または空の変数は拒否する。論文用の設定は `work_dir` を
`${JABARA_LOCAL_SCRATCH}/jabara/overhead/<設定名>` とするので、`JABARA_LOCAL_SCRATCH` を設定するまで実行できない。
既定値はない。クラスタでは、計算ノード自身のディスク上のディレクトリを選ぶ。ジョブのローカルスクラッチ（Slurm のジョブ内では
`$TMPDIR` や `/local` であることが多い。名前はサイトの文書にある）がそれにあたる。ホームやプロジェクトのディレクトリは
たいてい NFS か Lustre である。計算ノード上で `df -T <dir>`（または `findmnt -T <dir>`）を実行して確かめる。種類が
ローカルデバイス上の `ext4` や `xfs` などであればよく、`nfs`、`lustre`、`tmpfs`、`fuse.*` は使わない。`tmpfs` のページは
捨てられないので、残存率の検査で拒否される。スモーク用の設定は `data/outputs/` の下に書き、`warm` だけを測る。
