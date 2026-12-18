# LLM 実験

[English](README.md) / 日本語

目的に応じて次の節から読む。

- 動作確認は[CPU スモーク実行](#実行の流れ)。
- 論文の再現は[論文の実行](#論文の実行)。
- 測定値の解釈は[compare.json の読み方](#comparejson-の読み方)。
- 論文とサイトへの反映は[出力のコピー](#出力のコピー)。

## 実行の流れ

五つの段階からなり、すべてリポジトリのルートで実行する。`train/run_train.py` は因果言語モデルをファインチューニングしてチェックポイントを保存する。続く三つの段階はその `train.json` を読み込む。

- `compare/run_compare.py`: チェックポイントに全コーデックを適用して比較する。
- `resume/run_resume.py`: Jabara アーカイブと元のチェックポイントのそれぞれから学習を再開する。
- `overhead/run_overhead.py`: `Trainer` のチェックポイント保存・読み込み時間を Jabara の有無で測る。

`report/run_report.py` はこれらの実行結果と、設定に含まれていれば [`vision/`](../vision/README_JA.md) の画像分類の結果を読み込み、論文に載せる全数値を書き出す。設定、上書き、結果ファイル、`run_key` の仕組みは [scripts の README](../README_JA.md) を参照する。

設定ファイルは `config/llm/<stage>/<script>/` の下に置く。

| バリアント | デバイス | 内容 |
|---|---|---|
| `smoke_cpu`、`smoke_cpu_muon` | CPU | SmolLM2 のトークナイザと乱数初期化した 2 層モデル、AdamW または Muon、6 ステップ、チェックポイント 3 個。四つの段階でオプティマイザごとに約 1 分。 |
| `smollm2_135m_adamw`、`smollm2_135m_muon` | CUDA | 論文用の SmolLM2-135M 実行。四つの段階すべてを研究室クラスタの GPU 1 枚（RTX 3090）で行う。 |
| `smollm2_360m_adamw`、`qwen2_5_0_5b_adamw` | CUDA | 論文用の大規模モデル二つ。`train` と `compare` のみを同じ GPU で行う（`resume` と `overhead` の設定はない）。 |

レポートの設定は、集計する実行の組に応じて選ぶ。

- `smoke_cpu`: スモーク用 2 実行と画像分類スモーク実行。
- `smollm2_135m`: SmolLM2-135M の 2 実行。画像分類を含まないため `vision-*` キーは出ない。
- `paper`: 論文用 4 実行と画像分類実行 `resnet18_cifar10_sgd`。

```bash
for v in smoke_cpu smoke_cpu_muon; do
  uv run python scripts/llm/train/run_train.py config/llm/train/run_train/$v.json
  uv run python scripts/llm/compare/run_compare.py config/llm/compare/run_compare/$v.json
  uv run python scripts/llm/resume/run_resume.py config/llm/resume/run_resume/$v.json
  uv run python scripts/llm/overhead/run_overhead.py config/llm/overhead/run_overhead/$v.json
done
uv run python scripts/vision/train/run_vision_train.py config/vision/train/run_vision_train/smoke_cpu.json
uv run python scripts/llm/compare/run_compare.py config/vision/compare/run_compare/smoke_cpu.json
uv run python scripts/llm/report/run_report.py config/llm/report/run_report/smoke_cpu.json
```

git のコミットは `run_key` に含まれない。結果ファイルがすでにある段階は新しいコミットでも再実行されず、古いコミットの記録が残る。レポートは異なるコミットの結果を拒否するため、論文用の一連の実行は同一のコミットかつ未コミット変更のない作業ツリーで、空の出力ディレクトリに対して実行する。別のコミットでやり直す場合は、出力ディレクトリを削除するか新しいディレクトリを指定する。

## 論文の実行

| モデル | パラメータ数 | Hub のリビジョン | ライセンス | オプティマイザ | 段階 |
|---|---|---|---|---|---|
| `HuggingFaceTB/SmolLM2-135M` | 134.5 M | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | Apache-2.0 | AdamW、Muon | train、compare、resume、overhead |
| `HuggingFaceTB/SmolLM2-360M` | 361.8 M | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | Apache-2.0 | AdamW | train、compare |
| `Qwen/Qwen2.5-0.5B` | 494.0 M | `060db6499f32faf8b98477b0a26969ef7d8b9987` | Apache-2.0 | AdamW | train、compare |
| torchvision の `resnet18`（画像分類の実行 `resnet18_cifar10_sgd`、[`scripts/vision/`](../vision/README_JA.md)） | 11.2 M（11,181,642） | なし（乱数で初期化して学習し、重みはダウンロードしない） | なし | モーメンタム付き SGD | train、compare |

135M のパラメータ数は試行で得た `train.json` の `parameters`、ほかの二つは同じ試行の `model.safetensors` のバイト数 / 4 である
（レポートは正確な `parameters` を出力する）。ライセンスはモデルカードによる。三つの設定は同じ条件
（150 ステップ、等間隔に 3 回保存、系列長 256、バッチサイズ 8、学習率 1e-4、重み減衰 0.01、勾配ノルムのクリップ 1.0、
シード 0、FP32、CUDA）で学習し、違いは `model`、`revision`、`out_dir`（Muon では `optimizer` も）だけである。

先に `JABARA_LOCAL_SCRATCH` を設定し（[work_dir の選び方](#work_dir-の選び方)を参照）、次の順に実行する。

```bash
for v in smollm2_135m_adamw smollm2_135m_muon smollm2_360m_adamw qwen2_5_0_5b_adamw; do
  uv run python scripts/llm/train/run_train.py config/llm/train/run_train/$v.json
  uv run python scripts/llm/compare/run_compare.py config/llm/compare/run_compare/$v.json
done
for v in smollm2_135m_adamw smollm2_135m_muon; do
  uv run python scripts/llm/resume/run_resume.py config/llm/resume/run_resume/$v.json
  uv run python scripts/llm/overhead/run_overhead.py config/llm/overhead/run_overhead/$v.json
done
uv run python scripts/vision/train/run_vision_train.py config/vision/train/run_vision_train/resnet18_cifar10_sgd.json
uv run python scripts/llm/compare/run_compare.py config/vision/compare/run_compare/resnet18_cifar10_sgd.json
uv run python scripts/llm/report/run_report.py config/llm/report/run_report/paper.json
```

画像分類の実行は言語モデルの実行と同じコミットで行い、その `compare` は同じ `threads` と `repeats`、同じマシンで行う。
論文用の実行ではコマンドラインの上書きを使わない。設定がコミット済みの設定ファイルと一致しない結果は、レポートが受け付けないからである。

論文用の実行には、次の条件を満たすマシンが要る。

- 一つのコミットにある git のチェックアウトで、`src`、`scripts`、`config`、`pyproject.toml`、`uv.lock` に未コミットの変更がない。
  各段階は開始時に、リポジトリの最上位（`git rev-parse --show-toplevel`）に `src/jabara_experiments` と `src/jabara` があり、
  両方が記録するコミットで追跡されていなければ止まる。そのため、ファイルのコピー（`git archive` や tar）や別の git リポジトリの
  中に置いたコピーでは動かない。git worktree は使える。リポジトリに接続できないマシンには、そのコミットのブランチから bundle を
  作って転送し、マシン上で clone してそのコミットをチェックアウトする。

  ```bash
  git branch paper-runs <commit> && git bundle create jabara.bundle paper-runs   # リポジトリのある側
  git clone jabara.bundle jabara && cd jabara && git checkout -B main <commit>   # マシン上
  ```

  clone 時に「warning: remote HEAD refers to nonexistent ref, unable to checkout」という警告が出るが、その後の
  `git checkout -B` は成功する。

- `JABARA_LOCAL_SCRATCH` が計算ノード自身のディスクを指す。[work_dir の選び方](#work_dir-の選び方)を参照。
- 設定どおりのバッチサイズと系列長での GPU メモリ。24 GiB の GPU での試行では、SmolLM2-135M で 6.1 GiB、SmolLM2-360M で
  11.1 GiB、Qwen2.5-0.5B で 14.9 GiB だった。
- ディスク。FP32 のチェックポイント 1 個は、SmolLM2-135M の AdamW で約 1.6 GB（Muon では 1.2 GB）、SmolLM2-360M で 4.3 GB、
  Qwen2.5-0.5B で 5.9 GB なので、`train` の出力（保存 3 回）は 1 回の実行で約 4.8 GB、3.6 GB、13 GB、18 GB になる。
  `compare` と `overhead` はこれに加えて書き込む。
- `compare` には、ほかの処理がなく、どの実行でも物理コアの数が同じマシン。公開している 0.3.1 のレポートは、この条件では
  測っていない。`compare` の各ジョブは、CPU パッケージが二つあるマシンの一つのパッケージで専用の 8 コアを使い、多くの場合は
  もう一方のパッケージで私たちの別の `compare` のジョブが、ときにはほかの利用者の 2 CPU のジョブが同時に動いていた。これは
  各レポートが記録する負荷平均（32 論理 CPU に対して 1.6 から 8.5。結果ビューアがレポートごとに表示する）に表れている。
  `compare` のジョブがマシンを単独で使った以前の測定と比べると、レポートの可逆コーデックの表（`raw/1` を含まず、
  差分コーデックは直前のチェックポイントをベースとする）のスループットは最大で 7.2%（`xor-delta/1` の復号）変わった。
  公開しているレポートのほかの行（`raw/1` など）は、これより大きく変わった。設定の `threads` は 8 で、レポートは `threads` の
  異なる実行を受け付けない。試行では `repeats=1`、8 コアで、SmolLM2-135M の AdamW のチェックポイント 1 個あたり約 7 分かかった。
  論文の設定は `repeats=3` で、時間はチェックポイントの大きさに応じて増える（360M と 0.5B のチェックポイントは、135M の AdamW の
  ものの 2.7 倍と 3.7 倍である）。

## train/run_train.py

```bash
uv run python scripts/llm/train/run_train.py config/llm/train/run_train/smollm2_135m_adamw.json
uv run python scripts/llm/train/run_train.py config/llm/train/run_train/smollm2_135m_muon.json
```

この段階はモデルを FP32 のまま `steps` ステップ、一定の学習率で、ウォームアップなしでファインチューニングする。`random_init` を指定すると、
モデルの設定のうち列挙したフィールドを置き換え、`seed` から生成した乱数の重みから始める。

- `adamw`: すべてのパラメータに `torch.optim.AdamW` を使う。
- `muon`: 隠れ層の 2 次元行列に `torch.optim.Muon`（torch の既定値、`adjust_lr_fn="match_rms_adamw"`）を使い、
  入力埋め込み、出力ヘッド、1 次元のパラメータには AdamW を使う。

学習テキストは Tiny Shakespeare で、初回に `dataset_path` へダウンロードし、実行のたびに `dataset_sha256` で検査する。
各ステップでは `(seed, step)` をシードにした乱数生成器で、`seq_len` トークンの窓を `batch_size` 個選ぶ。
`saves` 個の等間隔なステップで `<out_dir>/step-NNNNNN/model.safetensors` と `<out_dir>/step-NNNNNN/optimizer.pt` を、
最後に `<out_dir>/train.json` を書く。

再現性はデバイスによって変わり、どれに当たるかを `train.json` の `expected_bit_reproducible` に記録する。

- CPU: 同じ設定の二回の実行は同一の損失と同一のチェックポイントファイルを書く。
- CUDA: 実行の最初に、PyTorch の再現性の説明が挙げるスイッチ（`torch.use_deterministic_algorithms`、
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`、`cudnn.benchmark = False`、`cudnn.deterministic = True`、FP32 行列積の精度 `highest`）を
  設定し、それぞれを `environment` に記録する。`expected_bit_reproducible` はすべてが有効だったときだけ真になり、そのときは
  同じ GPU の型番、ドライバ、ライブラリのバージョンなら同一のファイルになるはずである。研究室クラスタの GPU では、SmolLM2-135M の
  30 ステップの実行を AdamW と Muon で 2 回ずつ行い、損失もすべての保存時点のチェックポイントの SHA-256 も一致した。
- MPS（`--device=mps`）: 二回の実行は数ステップで食い違い、そこから求めるすべての数値も食い違う。試しに動かすときだけ使う。

### 学習結果

`train.json` の中身は次のとおり。

- `config`、`expected_bit_reproducible`、`environment`、`run_key`。`environment` は [scripts の README](../README_JA.md) が
  挙げるものに加えて、CUDA ライブラリ `nvidia-*` のバージョン、GPU 名とドライバ、torch のスレッド数、決定性のスイッチを記録する。
  `code_sha256` は `src/` 以下の Python ソースとパッケージのバージョンから求める。`run_key` は、設定、開始時刻・ロードアベレージ・
  git のコミット・未コミットの変更の有無を除く `environment`、モデルのファイル（Hub の `revision`、またはローカルのモデル
  ディレクトリの全ファイルの SHA-256）から求める。
- `loss`: ステップごとに一つ。そのステップの更新前に計算した、バッチ内の予測トークンに対する交差エントロピーの平均（単位は nat）。
- `dataset`: テキストの URL、SHA-256、バイト数、トークン数。
- `parameters`: 重複を除いたパラメータの要素数（共有された埋め込みは一度だけ数える）。`unsaved_names`: `model.safetensors` に
  入らなかった `state_dict` の名前（safetensors は記憶領域を共有するテンソルの名前を一つだけ残す）。`optimizer_parameters`:
  オプティマイザごとのパラメータテンソルの数。
- `checkpoints`: 保存したステップごとの、各ファイルのバイト数と SHA-256。

`train.json` が同じ `run_key` を記録し、そこに並ぶチェックポイントファイルがすべて記録どおりの SHA-256 のままなら、実行を省く。

## compare/run_compare.py

```bash
uv run python scripts/llm/compare/run_compare.py config/llm/compare/run_compare/smollm2_135m_adamw.json
uv run python scripts/llm/compare/run_compare.py config/llm/compare/run_compare/smollm2_135m_muon.json
```

この段階は `train_result` が指す `train.json` を読み、`<out_dir>/compare.json` を書く。`zstd` コマンドが `PATH` 上にある（または設定の
`zstd` で指定されている）必要がある。システムに zstd がなければ
`nix shell nixpkgs#zstd --command uv run python scripts/llm/compare/run_compare.py ...` で実行する。

各チェックポイントについて次のセクションを `jabara.bench.compare` で測り、それぞれを一つの `BenchReport` として持つ。

| セクション | テンソル | 候補 |
|---|---|---|
| `lossless` | 両ファイルの全テンソル | ベースを必要としない登録済みの可逆なコーデックすべて |
| `quant8` | 両ファイルの全テンソル | `quant8-linear/1`、`quant8-log/1` |
| `delta_prev` | 両ファイルの全テンソル | 直前のチェックポイントに対する `xor-delta/1`、`sub-delta/1` |
| `delta_first` | 両ファイルの全テンソル | 最初のチェックポイントに対する `xor-delta/1`、`sub-delta/1` |

最初のチェックポイントには差分のセクションがなく、二つ目は `delta_prev` だけを持つ。

### 一つのプロセスに一つの候補

一つの `compare` の呼び出しに入った候補どうしは、メモリアロケータを通じて互いの時間を変え、プロセスはアロケータを元に戻せない
（[自分のチェックポイントでコーデックを比較する](https://jabara.iamtatsuki05.com/docs/ja/how-to/compare-codecs.html)を参照）。
測定は次の手順で行う。

1. チェックポイントのテンソルを `out_dir` の下の一時ディレクトリに書く。差分のセクションではベースのテンソルも書く。
2. `python -m jabara_experiments.llm.isolation` のプロセスを `repeats` ラウンド実行する。各プロセスには候補を一つだけ渡し、`repeats=1` とする。

一つのラウンドでは各候補を一回ずつ、偶数番目のラウンドではセクションの順に、奇数番目では逆順に実行する。プロセスの
レポートはセクションの `BenchReport` にまとめ、サイズ、`bit_exact`、`max_abs_err`、`decode_error`、`fallback_tensors` が
一致しないプロセスを拒否する。これらはすべての候補を一回の呼び出しで測ったときと同じ値になる。

計測する回ごとに、プロセスの起動、テンソルの読み込み、計測しない符号化一回、計測しない
ラウンド一回の時間がかかる。

プロセスは入力を自分のメモリに読み込み、メモリマップは使わない。そのため計測する回は入力のページフォールトを含まない。

ユーザの保存と読み込みと同じく、アロケータは既定の設定のままにする。プロセスが段階の環境から受け取る変数は、`PATH`、`TMPDIR`、
`PYTHONPATH`、`LD_LIBRARY_PATH`、スレッドの設定 `OMP_*`、`KMP_*`、`MKL_*`、`OPENBLAS_*`、`VECLIB_MAXIMUM_THREADS`、
`NUMEXPR_*`、それに `PYTHONUTF8=1` だけである。トークンも、アロケータの変数（`MALLOC_*`、`GLIBC_TUNABLES`、macOS の
`Malloc*`）も、プリロードの変数（`LD_PRELOAD`、`DYLD_INSERT_LIBRARIES`）も渡らない。`/etc/ld.so.preload` にライブラリが
書かれていると、段階は実行を拒否する。結果にはどの変数の値も記録しない。`compare.json` はこの分離を `isolation` に記録する。
`candidates_per_process`（1）、各プロセスが報告した `allocator`（Linux では `glibc` と `platform.libc_ver()` の返すバージョン、
macOS ではシステムのアロケータを指す `macOS` と macOS のバージョン、ほかのシステムでは `unknown`）、段階を実行した環境で
設定されていたアロケータとプリロードの変数 `removed_variables` である。

600 秒に、読み込むテンソル 1 MB あたり 2 秒を足した時間を超えて動いたプロセスは強制終了し、段階は候補、ラウンド、制限時間を
示すエラーで止まる。`SIGINT` または `SIGTERM` を受けると、段階は実行中のプロセスを終了させ、一時ディレクトリを消す。

### チェックポイントのほかのフィールド

- `archive_checks`: 可逆な各候補で、また直前のチェックポイントに対する差分の各候補で、チェックポイントを `write_archive` で書き、
  全テンソルを `Archive.read` で読み込んだ結果。`tensors` と `identical` はテンソルの数で、`errors` は読み込んだ内容が違った
  テンソルや読み出しで例外が出たテンソルを一つずつ挙げる。
- `bf16_cast`: 重みを bfloat16 にキャストしてから、可逆な各コーデックで符号化した結果。キャストは非可逆なので、各要素は
  `lossless: false` を持ち、FP32 の重みに対するキャストの `max_abs_err` と、そのことを示す `label` を持つ。`raw_bytes` は
  `quant8` の行と同じく FP32 の重みのバイト数である。どのセクションにも、セクションの合計にも入らない。
- `tar_zstd`: ベースライン。保存されたままの二つのファイルを `model.safetensors`、`optimizer.pt` の順に tar へまとめ、
  更新時刻・所有者・グループを 0 にしたものを、`zstd` コマンドが `-T<threads>` を付けてレベル 3 とレベル 19 で圧縮する。
- `dtypes`: ファイルに保存されたとおりの、役割ごとのテンソルの dtype。

### 省略と失敗

`compare.json` が同じ `run_key` を記録し、`train.json` と全チェックポイントファイルが記録どおりの SHA-256 のままなら、実行を省く。
`run_key` は、設定と、学習段階と同じ扱いの環境（`device` は `cpu`）に加えて、`train.json` の SHA-256、`zstd --version` の出力、zstd の実行ファイルの
SHA-256 から求める。そうでなければ、先に `compare.json` と `compare.failed.json` を消す。チェックポイントファイルは計測の前後に
`train.json` の SHA-256 で検査する。可逆な行がビット単位で同一でない、復号が失敗する、差分コーデックのテンソルが差分でない
コーデックにフォールバックした、bfloat16 へのキャスト後の符号化でキャストしたバイト列が変わった、`tar | zstd` の往復でバイト列が
変わった、アーカイブから読み込んだテンソルが一致しない、のいずれかが起きると、`compare.json` の代わりに `compare.failed.json` を
書いてエラーで終了する。`read_result` は、対象のファイルが変わった `compare.json` を受け付けない。

## compare.json の読み方

各セクションの `report.rows` は候補と役割の組ごとに一行を持つ。役割は、`weight`（`model.safetensors` のテンソル）、
`adam_m` と `adam_v`（AdamW の `exp_avg` と `exp_avg_sq`。Muon の実行では埋め込みと 1 次元のパラメータの分だけ）、
`muon_momentum`（Muon の `momentum_buffer`）、`step`（AdamW のステップカウンタ。パラメータごとに 4 バイトのテンソルが一つ）である。
行のフィールドは[自分のチェックポイントでコーデックを比較する](https://jabara.iamtatsuki05.com/docs/ja/how-to/compare-codecs.html)が
説明している。この段階での意味は次のとおり。

- `raw_bytes`、`stored_bytes`: 単位はバイト。stored/raw は `stored_bytes / raw_bytes` で、元のサイズに対して残る割合を表す。
  `step` のテンソルは 4 バイトしかなくコーデックのフレームより小さいので、`step` の役割の比は `raw/1` 以外のどのコーデックでも
  1 を超える。
- `encode_seconds_all`、`decode_seconds_all`: 単位は秒。計測した回ごとに一つ、実行順に並ぶ。`encode_seconds` と
  `decode_seconds` はその最小値である。それぞれ `threads` スレッドのスレッドプール上で、役割の全テンソルの全チャンクをコーデックが
  処理した経過時間で、計測はそれらのスレッドが `environment.spin_seconds` だけビジーループを回した直後に始まる。チャンクは 16 MiB なので、
  それより小さいテンソルは一つのスレッドで処理される。
- `max_abs_err`: 非可逆な行の最大絶対誤差で、単位はテンソル自身の値と同じ（復号が失敗した行では `null`）。
- `fallback_tensors`: 差分の候補がベースなしで符号化したテンソルの数。書き出された `compare.json` では常に 0 である。

一つのプロセスが測るのは、一つのチェックポイントの一つのセクションにおける一つの候補で、役割ごとに計測する符号化と復号が
一回ずつである。その前にプロセスは、スレッドプールの起動時にプールの全スレッドでビジーループを回し、ウォームアップ（候補の各コーデックで
64 KiB の一部分を処理する）を行い、その役割について計測しない符号化を一回と、計測しない符号化と復号のラウンドを一回行う。
したがって秒数が示すのは、同じ処理を計測せずに一回行った直後のプロセスでのコーデックであり、新しいプロセスの最初の保存ではない。
セクションの `report.environment` はプロセスのものである。`repeats` は候補一つあたりのプロセスの数で、行の `repeats` 個の秒数は
別々のプロセスで測ったものであり、一つのプロセスでの後の回ではない。`load_average_1m` は最初のプロセスのもの、
`optional_packages` はいずれかのプロセスで読み込まれたパッケージすべてである。スループットを示すときは、`environment.repeats` と、
実行したコード（`environment.git_commit`、`git_dirty`、`code_sha256`）を添える。

`totals` は候補ごとに一つで、セクション内の全役割をまとめる。

- `raw_bytes`、`stored_bytes`: 各行の合計。
- `encode_seconds`、`decode_seconds`: 各行の `repeats` 回のうち最小の秒数の合計。復号が失敗した行があれば `decode_seconds` は
  `null` になる。
- `encode_mb_per_s`、`decode_mb_per_s`: `raw_bytes / seconds / 1e6`（MB は 10^6 バイト）。複数のチェックポイントにわたるときは、
  MB/s を平均せず、`raw_bytes` の合計を秒数の合計で割る。
- `lossless`、`bit_exact`: すべての行がそうであれば真。`max_abs_err`: 各行の最大値。

`tar_zstd` は圧縮レベルごとに一つ持つ。

- `files_bytes` はディスク上の二つのファイル、`tar_bytes` は tar ストリーム、`stored_bytes` は zstd の出力のバイト数である。
  stored/raw は `stored_bytes / tar_bytes` なので、コーデックの行が含まない safetensors のヘッダと pickle のフレームも数える。
- `encode_process_seconds_all`、`decode_process_seconds_all`: 単位は秒。`tar | zstd` と同じ形で動かした zstd プロセスの、
  起動から終了までの経過時間で、読み書きする一時ファイルはページキャッシュにある。コーデックの秒数と違い、プロセスの起動と
  ファイルの読み書きを含む。`threads` は圧縮時の `-T` で、展開は 1 スレッドで行う。レベル 3 は `repeats` 回、レベル 19 は
  一回だけ実行する（1.6 GB のチェックポイントでは一回に数分かかる）。
- `bit_exact`: 展開すると元の tar ストリームに戻るか。

マシンは共有されていることがある。実行開始時の負荷は `environment.load_average_1m` と各レポートの `load_average_1m` に記録される。

## フレームワーク内での学習

`resume` と `overhead` は `train.json` の実行を Hugging Face の `Trainer` の中で、`resume` はさらに PyTorch Lightning の中でも
学習する（`src/jabara_experiments/llm/frameworks.py`）。モデル、初期重み、勾配クリッピング、オプティマイザ、各ステップのバッチは
学習段階と同じにする。Muon の二つのオプティマイザは一つの `torch.optim.Optimizer` で進めるので、`optimizer.pt` は学習段階と同じ
`{name: state_dict}` の形になる。`Trainer` は `sequential` サンプラでバッチをステップ順に読み、再開時は学習済みのステップの分を
読み飛ばす。Lightning のモジュールはステップ `global_step + 1` のバッチを自分で選ぶ。各実行は各ステップの `input_ids` の SHA-256 を
記録し、同じステップの学習段階のバッチと一致しなければ段階は失敗する。CPU では記録した損失が `train.json` の損失とビット単位で
一致し、その差を `resume.json` に記録する。

## resume/run_resume.py

```bash
uv run python scripts/llm/resume/run_resume.py config/llm/resume/run_resume/smollm2_135m_adamw.json
uv run python scripts/llm/resume/run_resume.py config/llm/resume/run_resume/smollm2_135m_muon.json
```

各フレームワークは `from_step` まで学習し、そのメモリ上の状態を条件（アーム）ごとに 1 回ずつ保存する。

| フレームワーク | アーム | 保存のしかた |
|---|---|---|
| `Trainer` | `original` | `Trainer` 自身の保存（`attach` が包むメソッド `Trainer._save_checkpoint`） |
| `Trainer` | `jabara` | 同じ保存を `jabara.hf.attach(trainer, threads=...)` 付きで行う。可逆 |
| `Trainer` | `lossy_codecs` の各コーデック | `attach(..., allow_lossy=True, assign=...)`。`lossy_roles` の役割にそのコーデックを使い、重みを含む他のテンソルは既定の可逆なコーデックのまま |
| Lightning | `original` | 既定のチェックポイント IO での `Trainer.save_checkpoint` |
| Lightning | `jabara` | 同じ呼び出しを `JabaraCheckpointIO(threads=...)` で行う。非可逆なコーデックは受け付けない |

`lossy_roles` の役割名は `jabara.files` が `optimizer.pt` のテンソルに付ける名前に従う。`adam_m`、`adam_v`、
そして Muon の `momentum_buffer` は `momentum` になる（比較段階では `muon_momentum`）。論文用の設定はオプティマイザのモーメントを
すべて指定する（`adam_m` と `adam_v`、Muon ではさらに `momentum`）ので、どのモーメントにも同じコーデックを使う。重みと
`step` は可逆のままである。

続いて、実行ごとに新しいトレーナが `from_step + resume_steps` まで学習を再開する。`original_a` と `original_b` は
`original` から Jabara なしで、他のアームはそれぞれ自分のチェックポイントから Jabara 付きで再開する。`original_a` と
`original_b` は同じファイルを読むので、両者の差は、実行ごとにデバイスで生じるばらつきの下限になる。`resume.json` は
フレームワーク（`hf`、`lightning`）ごとに次を持つ。

- `loss_before`、`batch_sha256_before`: チェックポイントを保存した実行のステップ 1 から `from_step` まで。
  `saved_state_sha256`: 保存したモデルとオプティマイザの状態の全テンソルにわたる SHA-256。
- `checkpoints`: アームごとのパス、全ファイルのサイズと SHA-256、アーカイブなら役割ごとのコーデック、サイズ、
  アーカイブが記録した最大誤差。
- `runs`: 再開した実行ごとの `loss`（ステップ `from_step + 1` 以降に記録した損失。定義は `train.json` と同じ。NaN や
  無限大の損失は JSON の定数 `NaN`、`Infinity`、`-Infinity` として書き、Python の `json` はこれを読み込める）、`batch_sha256`、
  `read_archives`（再開中に Jabara の読み込み処理が読んだすべてのアーカイブ。元のファイルからの再開では空）、
  `loaded_state_sha256`（読み込み後、学習開始時の状態）、`restored_state`（その状態を、`original_a` が読み込む保存時の状態と
  テンソルごとに比べた結果。比べた数 `tensors`、異なるテンソルの名前 `differing`、すべて一致したかを示す `identical`）、
  `optimizer_max_abs_err`（読み込んだオプティマイザ状態の、`original_a` のものとの役割ごとの最大絶対差）。
- `diffs`: 各実行と `original_a` の比較（`max_abs` は再開後の各ステップで損失の差の絶対値を取った最大値、`final_abs` は最後の
  ステップでの差、`identical_steps` は損失が一致したステップ数）。最後に、`loss_before` と `original_a` の損失をつないだものと
  `train.json` の損失の比較（`against: train_stage`）。どちらかの損失があるステップで NaN か無限大なら、その実行は発散した
  とみなす。このとき `diverged_at_step` はそのような最初のステップ、`max_abs` と `final_abs` は `null`、
  `max_abs_before_divergence` はそれより前のステップでの差の最大になる（最初のステップで発散した場合は `null`）。
  発散していなければ `diverged_at_step` と `max_abs_before_divergence` は `null`。損失が一度有限でなくなると、`Trainer` は
  それ以降のステップをすべて NaN と記録する。

`expected_bit_reproducible` は、この実行が数値をビット単位で再現すると見込めるかを、再開段階自身のデバイスと決定性の
設定から示す（`train.expected_bit_reproducible` は学習の実行についての値）。

論文の `resume-*` と `quant-resume-*` のキーは[キーとセル](#キーとセル)で定義している。`resume-maxdiff-hf` と
`resume-maxdiff-lightning` は、その実行の `restored_state.identical` と合わせて引用する。小さなモデルでは、テンソルが
変わってもすべての損失が一致することがある。

次の場合、段階は `resume.json` の代わりに `resume.failed.json` を書いて失敗する。

- `train.json`、チェックポイントより前、または `original_a`、`original_b`、`jabara` で損失が NaN か無限大になった
  （非可逆の実行は発散してよく、どこで発散したかを `diffs` が記録する）。
- あるステップが別のバッチで学習した。または実行のステップ数が違う。
- 可逆の実行が保存した状態と異なる状態を読み込んだ。または非可逆の実行が保存した状態をそのまま読み込んだ。
- Jabara のチェックポイントに元の `model.safetensors` や `optimizer.pt` が残っているか、アームと異なるコーデックが入っている。
- `lossy_roles` の役割にテンソルがない。または非可逆の実行の `optimizer_max_abs_err` が、`lossy_roles` の役割について
  アーカイブの記録した誤差と異なる。
- 保存後にチェックポイントのファイルが変わった。
- 実行の名前が読んだものと合わない。`original_a` と `original_b` はアーカイブを読まず、他の実行は自分の名前のチェックポイントの
  アーカイブだけを読む。

チェックポイントは `<out_dir>/hf/checkpoints` と `<out_dir>/lightning/checkpoints` に残る。`resume.json` が同じ `run_key`
（設定、環境、`train.json` の SHA-256）を記録していれば実行を省き、そうでなければ先に `resume.json`、`resume.failed.json`、
両ディレクトリを消す。CPU では可逆の差はすべて 0.0 になる。

## overhead/run_overhead.py

```bash
export JABARA_LOCAL_SCRATCH=/path/to/node-local/dir  # 下の「work_dir の選び方」を参照
uv run python scripts/llm/overhead/run_overhead.py config/llm/overhead/run_overhead/smollm2_135m_adamw.json
uv run python scripts/llm/overhead/run_overhead.py config/llm/overhead/run_overhead/smollm2_135m_muon.json
```

`Trainer` が `train_steps` ステップ学習し、同じメモリ上の状態をアームごとに `saves` 回、`<work_dir>/hf` に保存する。
順序は plain、jabara、jabara、plain と交互にする。`plain` は `Trainer` 自身の保存、`jabara` は同じ保存に
`attach(trainer, threads=threads)` を付けたものである。

- 保存: `blocking_seconds` は `Trainer._save_checkpoint` 1 回の実時間で、学習が保存を待つ時間にあたる。`Trainer` の保存全体を含み、
  `jabara` ではさらに `model.safetensors` と `optimizer.pt` の圧縮、各アーカイブの fsync と検証、元ファイルの削除を含む。
  `durable_seconds` は、同じ開始時点から、チェックポイントの全ファイルとそのディレクトリの fsync が終わるまでの時間である。
  plain の `Trainer` はファイルをページキャッシュに残したまま戻るが、`attach` はアーカイブを fsync 済みなので、ストレージに
  書き終えた保存どうしを比べるのは `durable_seconds` である。各保存は `os.sync()` の後に新しいチェックポイントのディレクトリに
  書くので、別の保存の書き戻しを負担する標本はない。CUDA では計測する各呼び出しの最後に `torch.cuda.synchronize()` を行う。
- 読み込み: 新しい `Trainer` がそのアームの最後のチェックポイントから再開し（`jabara` は `attach` 付き）、段階は `attach` が包む
  二つの読み込み処理、`_load_from_checkpoint`（`model_seconds`）と `_load_optimizer_and_scheduler`（`optimizer_seconds`）の
  時間を測る。Jabara の場合はアーカイブからの元ファイルの復元（アーカイブの隣に書いて fsync する）と、読み込み後の削除を含む。
  アームと `page_cache` の状態ごとに `loads` 回、順序を交互にして測る。
- 標本の前に、アームごとに計測しない保存と読み込みを 1 回ずつ行い、プロセス内の最初の呼び出しにかかる時間をどちらのアームの最初の
  標本も負担しないようにする。
- ページキャッシュ: `warm` は読み込みの前にチェックポイントの全ファイルを 1 回読む。`cold` は `os.sync()` の後、
  `posix_fadvise(POSIX_FADV_DONTNEED)` でファイルのページを捨てる（Linux のみ）。`resident_fraction` は読み込みの直前に
  `mincore(2)` がキャッシュ済みと報告したページの割合で、`warm` で 1.0 未満、`cold` で 0.0 を超える標本があれば段階は失敗する。
  `mincore` が見るのはこのノードのページキャッシュだけで、ネットワークファイルシステム（NFS、Lustre、GPFS、BeeGFS、CIFS、
  Ceph、FUSE など）ではサーバがまだページを返しうるので、そこでは段階は実行前に `cold` を拒否する。

### 計測結果

`overhead.json` は全標本（`saves`、`loads`。それぞれ `order` と `arm` を持つ）、要約（`save_blocking_seconds[arm]`、
`save_durable_seconds[arm]`、`load_seconds[page_cache][arm]`。`samples`、`mean`、標本標準偏差 `stdev`、`min`、`max`）、
保存した各チェックポイントの圧縮前と圧縮後のファイルサイズ（`saves[i].files`）、`raw_tensor_bytes`（`model.safetensors` と
`optimizer.pt` のテンソルの大きさ）、`storage`（解決済みの `work_dir` と、そのマウントポイント、ファイルシステムの種類、
デバイス）、`config.threads` を持つ。[キーとセル](#キーとセル)の `save-*` と `load-*` のキーは、これらの要約から求める。`Trainer` が学習を止める時間である
`save-seconds-plain` と `save-seconds-jabara` は、`save_durable_seconds[arm].mean` を添えて引用する。

plain の保存がアーカイブを書いたか元ファイルを欠く、jabara の保存が元ファイルを残したかアーカイブを欠く、読み込みが保存したもの
と異なる状態を復元した、読み込み時のページキャッシュが標本の示す状態になかった、のいずれかで段階は `overhead.failed.json` を書いて
失敗する。省略と再実行の規則は `resume` と同じである。

論文用の設定はノート PC で動かさず、クラスタのノードで実行し、計測値には `environment`（CPU、GPU、ロードアベレージ）と `storage` を
添えて引用する。

### work_dir の選び方

`overhead.json` は `out_dir` に出力し、計測対象のチェックポイントは `work_dir` に書き出す（`storage` は後者を記録する）。

`work_dir` 内の `$NAME` と `${NAME}` は環境変数で展開し、未設定または空の変数は拒否する。論文用の設定では `work_dir` が `${JABARA_LOCAL_SCRATCH}/jabara/overhead/<config>` で既定値がないため、`JABARA_LOCAL_SCRATCH` を設定するまで実行できない。

クラスタでは、計算ノード自身のディスク上にあるジョブ用ローカルスクラッチを使う（場所はクラスタの文書で確認する）。ホームやプロジェクトのディレクトリはたいてい NFS か Lustre であり、`$TMPDIR` もネットワークファイルシステムの場合がある。計算ノード上で `df -T <dir>` または `findmnt -T <dir>` を実行し、`ext4` や `xfs` などのローカルファイルシステムであることを確かめる。`nfs`、`lustre`、`tmpfs`（`/dev/shm` など）、`fuse.*` は使わない。

この段階はネットワークファイルシステムで `cold` を拒否し、`tmpfs` はページを破棄できないため残存率検査で拒否する。

スモーク用の設定は `data/outputs/` の下に書き出し、`warm` だけを計測する。

## report/run_report.py

```bash
uv run python scripts/llm/report/run_report.py config/llm/report/run_report/paper.json
```

設定に記載した全実行の全段階を終えてから実行する。結果ファイルを検証し、論文に載せる数値を書き出す。各数値には、元となる結果フィールドも記録する。

### レポートの設定

設定には次の項目がある。

- `runs`: 学習の実行ごとに、`train.json` と `compare.json` のあるディレクトリと、その段階を持つ実行では `resume.json` と
  `overhead.json` のあるディレクトリ。並べた段階には結果が必要である。

  最初の実行のモデルを主モデルとし、主モデルには AdamW の
  実行と Muon の実行が一つずつ要り、どちらも四つの段階をすべて持つ。ほかのモデルはオプティマイザごとに実行が高々一つで、
  `train` と `compare` だけを並べてよい。

  `resume` と `overhead` に由来するキー（`resume-*`、`quant-resume-*`、`save-*`、
  `load-*`、`overhead-*`）は、その段階を持つ実行から計算する。表と `pooled` のキー（`setup-*`、`ratio-*` など）は、並べた
  すべての実行を対象にする。
- `vision`: 省略できる。画像分類の実行の `train.json` と `compare.json` のあるディレクトリ。ほかの実行と同じように検査するが、
  四つの `vision-*` のキーにだけ使い、表と `pooled` のキーには入れない。
- `quant_resume_codec`: `quant-resume-codec` と `quant-resume-loss-diff` の量子化器。この二つは論文がもう引用しない追加のキーである。
- `page_cache`: どの `overhead.json` も読み込みの標本を過不足なく持つべきページキャッシュの状態。`warm` を必ず含める。
  論文用は `["warm", "cold"]`、スモーク用は `["warm"]` である。Linux 以外ではページを捨てられないからである。
- `out_dir`: 書き出し先。

`out_dir` の下に次のファイルを書く。

| ファイル | 中身 |
|---|---|
| `generated/numbers.tex` | 論文が引用するキー（`in_paper`）ごとの `\jbrset{<key>}{<value>}`。論文の `NUMBERS-NEEDED.md` にある 35 個のキーである |
| `generated/numbers-ja.tex` | 値が英語の句である論文のキー（`setup-models`、`setup-optimizers`、`setup-dtypes`、`setup-cpu`）と、`numbers-extra.tex` が英語で書く `setup-allocator`、`train-cpu`、`overhead-cpu` を、同じキー名のまま、同じデータから作った日本語の値で書く。モデル、オプティマイザ、dtype、CPU、C ライブラリ、変数の名前はそのまま残す |
| `generated/numbers-extra.tex` | それ以外のキーについて `numbers.tex` と同じもの |
| `generated/table-lossless.tex`、`generated/table-lossy.tex` | 表 2 と表 3 の本体の行。罫線はなく、表の 1 行をテキストの 1 行に書き、各行は `\\` で終わる |
| `numbers.json` | すべてのキーと表のすべてのセルについて、印字する値、丸める前の `number`、単位、書式、定義、`formula`、`fields`（読んだ結果ファイルとフィールド）。設定（実行のディレクトリは出力ディレクトリからの相対パス）。読んだすべての結果ファイルと、その SHA-256、コミット、デバイス、開始時刻、その設定と一致したコミット済みの設定ファイル（`config_file`） |
| `summary.md` | 実行、画像分類の実行、キー、表、出典を Markdown の表にしたもの。キーの値が発散の印のときは、先頭に `Warnings` の節を置く |
| `site/data/` | 言語モデルのすべての `compare.json` のすべての `BenchReport` を手を加えずに、実行、チェックポイント、セクションごとに 1 ファイル。それぞれを `synthetic: false` と計測の注記付きで並べた `manifest.json`。パスは書かない（下を参照） |

値はすべて、結果ファイルの整数と浮動小数点数の正確な分数から厳密に計算し、`format_value` で一度だけ丸める。

- 百分率、GB、秒: 小数第 1 位に四捨五入する。
- MB/s: 整数に四捨五入し、3 桁ごとに区切る。
- 誤差と損失の差（`sci2` と `loss` 書式）: 10 進の値を四捨五入して有効数字 2 桁にする。1 未満は `$3.1{\times}10^{-4}$` の形、
  ちょうど 0 は `0`、1 以上は位取り記法で書く（59.0388 は `59`、2.236 は `2.2`、12345.6 は `12,000`、9.95 は `10`、0.999 は `1.0`）。
- 個数: 丸めずに 3 桁ごとに区切る。論文のチェッカはこの区切りを受け付ける。

0 でない値を 0 と書くことはない。小数第 1 位や整数に丸めると `0.0` や `0` になる値は、有効数字 2 桁に四捨五入して書き
（0.0432 秒は `0.043`、0.4 MB/s は `0.40`）、`numbers.json` のその項目は `two_significant_digits: true` になる。
表のセルにも同じ規則を使い、表 2 と表 3 の列はすべて右寄せの `r` 列なので、`0.043` のようなセルもそのまま組める。

NaN や無限大があればレポートは止まる。発散した非可逆な再開は数値だけを書かず、`diverged at step N, after differing by at most X`
と書き、`numbers.json` ではその `number` が `null`、`diverged` が `true` になる。この印が入ると、`quant-resume-maxdiff-log` や
`quant-resume-maxdiff-linear` を使う論文の文は「差は最大 diverged at step 3 であった」となるので、その文は自分で書き直す。
それでもレポートは終了ステータス 0 で終わる。レポートは、`summary.md` の先頭の `Warnings` の節と `WARNING` のログ行で、該当するキーと、
論文がそれを引用しているかを挙げ、論文が引用する印は `numbers.tex` で `\textcolor{red}{\textbf{...}}` に包み、欠けたキーと
同じく PDF で赤く表示させる。`numbers.json` は装飾のない文字列のままである。

`out_dir` はレポートのものとして扱う。レポートはすべてのファイルを `out_dir` の隣の新しいディレクトリに書き、書き終えたら
そのディレクトリを `out_dir` と入れ替える。そのため `out_dir` には今回のレポートのファイルだけが残る。`out_dir` がシンボリック
リンクのとき、または空でもレポートの出力でもないとき、レポートはそれに手を付けずに止まる。レポートの出力とは、レポートの `numbers.json`
があり、`numbers.json`、`summary.md`、`generated/`、`site/` のほかに何もないディレクトリである。

次のいずれかにあたると、レポートは結果ファイルを残して `out_dir` を消し、該当するファイルと理由をすべて挙げたエラーで終わる。
`out_dir` を消すので、「出力のコピー」の手順で以前のレポートの数値をコピーしてしまうことはない。

- 結果ファイルがないか検証を通らない。段階が `<stage>.failed.json` を残した。または、結果ファイルが対象とするファイル
  （`train.json` やチェックポイントのファイル）が書いた後に変わった。
- その段階自身の `failures()` が何かを見つける。可逆な再開の損失が NaN である場合などである。
- 作業ツリーに未コミットの変更がある状態で計測した（`environment.git_dirty`）。
- 結果が一つのコミットにそろっていない（すべての実行のすべての段階の `environment.git_commit`。画像分類の実行のものも含む）。
  またはリポジトリにそのコミットがない。`setup-commit` はそのコミットであり、`loc-*` のキーはそのコミットにある
  `examples/extend/README.md`（`git show <commit>:<path>`）から読む。作業ツリーのファイルは使わない。
- 結果ファイルが記録する設定が、そのコミットの `config/llm/<stage>/run_<stage>/`（画像分類の実行では
  `config/vision/train/run_vision_train/` と `config/vision/compare/run_compare/`）にあるどの設定ファイルとも一致しない。比べるのは
  検証した後の設定で、ファイルのバイト列は比べない。メッセージは実行、最も近いコミット済みのファイル、異なるフィールドをすべて
  挙げる。レポートはコミット済みの設定を各段階と同じように検証するので、論文用の overhead の設定には、overhead の段階のときと
  同じ `JABARA_LOCAL_SCRATCH` が要る。
- 段階がその実行のものとは別の `train.json` を読んだ。または再開の段階が、`quant8-linear/1` と `quant8-log/1` 以外のコーデックを、
  `adam_m` と `adam_v`（Muon では `momentum` も）以外の役割にかけた。
- 主モデルに AdamW か Muon の実行がない、または主モデルの実行に `resume` か `overhead` がない。あるモデルに同じオプティマイザの実行が
  二つある。二つの実行のディレクトリ名が同じである。二つのモデルの名前が同じである。
- `overhead.json` が `page_cache` と異なるページキャッシュの状態の読み込みの標本を持つ。
- 画像分類の実行を含む比較の段階どうしで、スレッド数（overhead の段階の `attach` のものを含む）、反復回数、ビジーループの時間、CPU のモデルや数、
  アロケータ、プロセスあたりの候補数が異なる。
- overhead の結果どうしで、CPU のモデルや数、デバイス、ファイルシステムが異なる。比較の段階と一致している必要はない。
  overhead の段階は学習デバイスのマシンで実行し、論文では GPU ノードになるからである。
- 差分の間隔が一致しない。あるセクションの候補どうしで役割の元のバイト数が一致しない。セルに必要な行がない。差分の行が
  ベースなしでテンソルを符号化した。復号が失敗した。可逆な再開が発散した。`ratio-whole-best-codec` で二つのコーデックが並んだ。

検査を省くオプションはない。

### キーとセル

仕様は `src/jabara_experiments/llm/report_spec.json` にある。このリポジトリの外にある論文の `NUMBERS-NEEDED.md` をデータにした
ものである。各キーは範囲、単位、書式、定義を持ち、`NUMBERS-NEEDED.md` と意味が変わったキーは定義の中で "Amended:" と書く。
仕様のキーに `report_keys.py` の関数がないとき、または関数に対応するキーがないとき、レポートは始まらない。レポートはキーの写しも書く。

- 範囲が `run` のキーは主モデルの AdamW の実行から取る。`<key>-muon` は同じ値を Muon の実行から取ったものである。
- 各 `vision-*` のキーは、接頭辞を除いた同じ名前の `pooled` のキーを、同じ関数で画像分類の実行だけについて計算したものである。
  `numbers.json` の出典は画像分類の `compare.json` を挙げ、ほかのキーと表はそれを読まない。
- 実行が複数のモデルにまたがるときは、範囲が `pooled` と `run` のキーに、モデルごとの `<key>-<model>`
  （と `<key>-muon-<model>`）を加える。そのモデルの実行だけから計算し、モデル名はモデルの ID の最後の部分を小文字に
  したものである。表はすべての実行のすべてのチェックポイントをまとめて数える。
- `load-seconds-*-cold` は `page_cache` が `cold` を含むときに書く。

数値を測るマシンは二つある。比較を実行したマシン（`setup-cpu` が表す）と、overhead の段階を実行したマシン
（`overhead-cpu`、`overhead-device`、`overhead-filesystem` が表す）である。`numbers.json` の `machine` はそのキーを
どちらのマシンで測ったか（`comparison` か `overhead`）を示し、どのマシンの速さにも左右されないキーでは `null` になる。
スループットのセルはすべて `comparison` である。

次の表は仕様から生成したもので、仕様と食い違うとテストが失敗する。

<details>
<summary>生成済みのキーとセルの全定義を表示</summary>

<!-- report-keys -->
| key | file | scope | unit | format | definition |
|---|---|---|---|---|---|
| `setup-models` | `numbers.tex` | pooled | text | `text` | The models of the runs, in the order the report config lists them: the last path component of TrainConfig.model and TrainResult.parameters in millions, with 'random init' for a run that started from random weights (TrainConfig.random_init set). |
| `setup-optimizers` | `numbers.tex` | pooled | text | `text` | The optimizers of the runs (TrainConfig.optimizer: AdamW, Muon), in the order the report config lists them. |
| `setup-num-runs` | `numbers.tex` | pooled | count | `count` | Language-model training runs the report config lists under runs; the vision run is not counted. |
| `setup-num-checkpoints` | `numbers.tex` | pooled | count | `count` | Checkpoints measured: the entries of CompareResult.checkpoints, summed over the runs. |
| `setup-dtypes` | `numbers.tex` | pooled | text | `text` | Dtypes of the tensors as stored in the checkpoint files, per role, from CheckpointComparison.dtypes of every checkpoint, e.g. 'FP32 weights, FP32 Adam moments and FP32 step counters'. |
| `setup-raw-gb` | `numbers.tex` | pooled | GB | `decimal1` | Raw size of every tensor of every checkpoint: the sum of raw_bytes of the zstd/1 rows of the lossless sections, / 1e9. The report refuses when the candidates of a section disagree on a role's raw_bytes. |
| `setup-train-steps` | `numbers-extra.tex` | pooled | steps | `count` | Added: optimizer steps of every language-model training run (TrainConfig.steps of every train.json). The report refuses when the runs differ. |
| `setup-dataset` | `numbers-extra.tex` | pooled | text | `text` | Added: the training text of every language-model run, named by the directory that holds TrainConfig.dataset_path (data/raw/<name>/...), the name as the config records it; the result files record no other name. The report refuses when the runs differ in that name, dataset_url or dataset_sha256. |
| `setup-threads` | `numbers.tex` | global | threads | `count` | Thread count of every jabara bench comparison (BenchReport.environment.threads of every section of every compare.json) and of attach in the save and load measurement (OverheadConfig.threads). The report refuses when they differ. The vision run's comparison is included when the report config names one. |
| `setup-repeats` | `numbers.tex` | global | count | `count` | Timed passes per row of every jabara bench comparison (BenchReport.environment.repeats of every section), each from a process of its own (see setup-candidates-per-process). The report refuses when they differ. The vision run's comparison is included when the report config names one. |
| `setup-cpu` | `numbers.tex` | global, comparison machine | text | `text` | CPU model and logical CPU count of the machine that ran the comparisons (RunEnvironment.cpu_model and cpu_count of every compare.json, and BenchEnvironment.cpu_model and cpu_count of every section). The report refuses when they differ or the model is unknown. Amended: os.cpu_count() counts logical CPUs, so the value says logical CPUs, not cores. The vision run's comparison is included when the report config names one. |
| `setup-spin-ms` | `numbers-extra.tex` | global | ms | `integer` | Added: how long the threads that code each timed pass of every jabara bench comparison were kept busy, untimed, right before it (BenchReport.environment.spin_seconds of every section, * 1000). The report refuses when they differ. The vision run's comparison is included when the report config names one. |
| `setup-candidates-per-process` | `numbers-extra.tex` | global | candidates | `count` | Added: candidates per process of every jabara bench comparison (CompareResult.isolation.candidates_per_process): each timed pass of a section ran in a fresh process of its own with one candidate, in rounds that reverse the candidate order every other round. A process runs one candidate on one checkpoint in one section, with one timed encode and one timed decode per role; before them it spins its pool threads as the pool starts, runs the warm-up on a 64 KiB slice, and runs one untimed encode and one untimed encode and decode round of the role, and each timed pass starts right after its threads spun. The seconds therefore describe a codec in a process that has just done one untimed pass of the same work, not the first save of a fresh process. The report refuses when they differ. The vision run's comparison is included when the report config names one. |
| `setup-allocator` | `numbers-extra.tex` | global | text | `text` | Added: the memory allocator of the comparison processes, as every process reported it (CompareResult.isolation.allocator): glibc malloc with the glibc version on Linux, the macOS system allocator with the macOS version, said to run with its default settings because the processes get no MALLOC_*, GLIBC_TUNABLES or Malloc* variable and no LD_PRELOAD or DYLD_INSERT_LIBRARIES; any of these that was set where the stage ran is named as removed (isolation.removed_variables). On another system it names no allocator and claims no setting. The compare stage refuses to run when ld.so.preload, the loader's system-wide preload list lists a library. numbers-ja.tex holds the same in Japanese. The report refuses when they differ. The vision run's comparison is included when the report config names one. |
| `setup-commit` | `numbers-extra.tex` | global | text | `text` | Git commit of the code that produced every result the report reads (RunEnvironment.git_commit of every stage that every run lists, each from a clean tree: train.json, compare.json, resume.json and overhead.json, and a run that lists train and compare only contributes those two; the vision run, when the config names one, contributes its train.json and compare.json). The report refuses when they disagree or the repository lacks the commit. |
| `setup-os` | `numbers-extra.tex` | global | text | `text` | Added: the operating system of every machine that produced a result (RunEnvironment.platform and machine of every result file the report reads, and BenchEnvironment.platform and machine of every section), as 'Linux 6.8.0 (x86_64, glibc 2.39)': the system, its release up to the first '-', the machine, and the C library when the platform names one. The release stops at the first '-' because a Linux distribution's kernel build number after it differs between machines of one cluster. The report refuses when they differ. |
| `setup-python` | `numbers-extra.tex` | global | text | `text` | Added: the Python version of every result file the report reads (RunEnvironment.python) and of every section (BenchEnvironment.python). The report refuses when they differ. |
| `setup-torch` | `numbers-extra.tex` | global | text | `text` | Added: the PyTorch release of every result file the report reads (RunEnvironment.packages.torch) and of every section that records one (BenchEnvironment.optional_packages.torch), without the local label after '+', which names the build (+cu132, +cpu) and differs between the GPU and CPU machines. The report refuses when the releases differ. |
| `train-cpu` | `numbers-extra.tex` | global, training machine | text | `text` | Added: CPU model and logical CPU count of the machine that ran the train and resume stages (RunEnvironment.cpu_model and cpu_count of every train.json and resume.json, the vision run's train.json included). numbers-ja.tex holds the same in Japanese. The report refuses when they differ or the model is unknown. It need not equal setup-cpu or overhead-cpu. |
| `train-gpu` | `numbers-extra.tex` | global, training machine | text | `text` | Added: the GPU model the train and resume stages ran on (RunEnvironment.device_name of every train.json and resume.json, the vision run's train.json included), or 'none' for the cpu and mps devices (mps is the GPU of the CPU train-cpu names). The report refuses when the devices or GPU names differ. |
| `overhead-cpu` | `numbers-extra.tex` | global, overhead machine | text | `text` | CPU model and logical CPU count of the machine that ran the save and load measurement (RunEnvironment.cpu_model and cpu_count of every overhead.json). numbers-ja.tex holds the same in Japanese. The report refuses when the overhead results differ or the model is unknown. It need not equal setup-cpu: the overhead stage runs on a machine with the training device, which need not be the machine of train-cpu. |
| `overhead-gpu` | `numbers-extra.tex` | global, overhead machine | text | `text` | Added: the GPU model alone of overhead-device (RunEnvironment.device_name of every overhead.json), or 'none' for the cpu and mps devices, to be cited in a sentence. The report refuses when the overhead results differ. |
| `overhead-device` | `numbers-extra.tex` | global, overhead machine | text | `text` | Device the overhead stage trained and restored on, with the GPU name for cuda (RunEnvironment.device and device_name of every overhead.json). The report refuses when the overhead results differ. |
| `overhead-filesystem` | `numbers-extra.tex` | global, overhead machine | text | `text` | File system type of the storage the overhead stage saved to and loaded from (Storage.filesystem of every overhead.json). The report refuses when the overhead results differ. |
| `ratio-whole-best-codec` | `numbers.tex` | pooled | text | `text` | Codec id, among the lossless candidates without a base, with the lowest sum(stored_bytes) / sum(raw_bytes) over every role of every lossless section. The report refuses a tie. |
| `ratio-whole-best` | `numbers.tex` | pooled | % of raw | `decimal1` | Size of ratio-whole-best-codec over every role of every lossless section. |
| `ratio-whole-zstd` | `numbers.tex` | pooled | % of raw | `decimal1` | Size of zstd/1 (level 3) over every role of every lossless section. |
| `ratio-whole-tarzstd` | `numbers-extra.tex` | pooled | % of files | `decimal1` | Added: size of the tar | zstd baseline at level 3, the level of zstd/1 and the level the compare stage times: 100 * sum(stored_bytes) / sum(files_bytes) of the level-3 entry of CheckpointComparison.tar_zstd of every checkpoint. Its denominator is the bytes of the two checkpoint files as saved (model.safetensors and optimizer.pt, headers and pickling included), not the raw tensor bytes of ratio-whole-zstd. The report refuses when a checkpoint has no level-3 entry. |
| `delta-interval` | `numbers.tex` | pooled | steps | `count` | Training steps between a checkpoint and its base: step - base_step of every delta_prev section. The report refuses when they differ. |
| `ratio-weight-delta` | `numbers.tex` | pooled | % of raw | `decimal1` | Size of xor-delta/1 over the weight rows of every delta_prev section (base: the previous checkpoint of the same run, delta-interval steps earlier). |
| `vision-num-checkpoints` | `numbers.tex` | vision | count | `count` | As setup-num-checkpoints for the vision run alone (ResNet-18, SGD with momentum, CIFAR-10): the entries of CompareResult.checkpoints of the report config's vision run. Emitted when the config names a vision run. |
| `vision-ratio-whole-best-codec` | `numbers.tex` | vision | text | `text` | As ratio-whole-best-codec over the vision run's lossless sections alone: the codec id, among the lossless candidates without a base, with the lowest sum(stored_bytes) / sum(raw_bytes) over every role of every lossless section of its compare.json. The report refuses a tie. It may differ from ratio-whole-best-codec. Emitted when the config names a vision run. |
| `vision-ratio-whole-best` | `numbers.tex` | vision | % of raw | `decimal1` | Size of vision-ratio-whole-best-codec over every role of every lossless section of the vision run's compare.json. Emitted when the config names a vision run. |
| `vision-ratio-whole-zstd` | `numbers.tex` | vision | % of raw | `decimal1` | Size of zstd/1 (level 3) over every role of every lossless section of the vision run's compare.json. Emitted when the config names a vision run. |
| `exact-tensors` | `numbers.tex` | pooled | count | `count` | (tensor, lossless codec) pairs whose bytes read back with Archive.read equal the original: the sum of ArchiveCheck.identical over every archive check (each lossless candidate without a base, and each delta candidate against the previous checkpoint) of every checkpoint. |
| `total-tensors` | `numbers.tex` | pooled | count | `count` | (tensor, lossless codec) pairs checked for exact-tensors: the sum of ArchiveCheck.tensors. |
| `resume-steps` | `numbers.tex` | run | steps | `count` | Training steps compared after each resume: ResumeConfig.resume_steps. |
| `resume-maxdiff-hf` | `numbers.tex` | run | loss units | `sci2` | Largest absolute difference of the per-step training loss over the resumed steps between the Hugging Face Trainer run resumed from lossless Jabara archives (attach, default assigner) and the run resumed from the original checkpoint: max_abs of run jabara in hf.diffs. The report refuses a run that diverged. |
| `resume-maxdiff-lightning` | `numbers.tex` | run | loss units | `sci2` | As resume-maxdiff-hf, with JabaraCheckpointIO and PyTorch Lightning: max_abs of run jabara in lightning.diffs. |
| `resume-maxdiff-baseline` | `numbers.tex` | run | loss units | `sci2` | Run-to-run floor: the larger of resume-maxdiff-baseline-hf and resume-maxdiff-baseline-lightning. Amended: the floor is measured per framework and this key is the larger of the two. |
| `resume-maxdiff-baseline-hf` | `numbers-extra.tex` | run | loss units | `sci2` | Largest absolute per-step loss difference over the resumed steps between two Trainer runs resumed from the same original checkpoint: max_abs of run original_b in hf.diffs. |
| `resume-maxdiff-baseline-lightning` | `numbers-extra.tex` | run | loss units | `sci2` | As resume-maxdiff-baseline-hf for Lightning: max_abs of run original_b in lightning.diffs. |
| `resume-finaldiff-hf` | `numbers-extra.tex` | run | loss units | `sci2` | Absolute loss difference at the last resumed step for the run of resume-maxdiff-hf: final_abs of run jabara in hf.diffs. |
| `resume-finaldiff-lightning` | `numbers-extra.tex` | run | loss units | `sci2` | final_abs of run jabara in lightning.diffs. |
| `resume-finaldiff-baseline` | `numbers-extra.tex` | run | loss units | `sci2` | The larger of final_abs of run original_b in hf.diffs and in lightning.diffs. |
| `resume-restored-identical-hf` | `numbers-extra.tex` | run | yes/no | `yesno` | Whether every model and optimizer tensor the Trainer run jabara restored from the lossless archives equals the saved one in dtype, shape and bytes: restored_state.identical of run jabara in hf.runs. |
| `resume-restored-identical-lightning` | `numbers-extra.tex` | run | yes/no | `yesno` | restored_state.identical of run jabara in lightning.runs. |
| `resume-restored-tensors-hf` | `numbers.tex` | run | count | `count` | Model and optimizer tensors compared for resume-restored-identical-hf: restored_state.tensors of run jabara in hf.runs. The report refuses a resume.json whose lossless run jabara restored a tensor that differs from the saved one (restored_state.identical false is a failure of the resume stage's checks), so when this key is emitted all of its tensors are identical to the saved ones and the paper's phrase 'all N restored tensors ... were identical' holds. The tensors are those of the AdamW run of the primary model; the Muon run's count is resume-restored-tensors-hf-muon. |
| `resume-restored-tensors-lightning` | `numbers-extra.tex` | run | count | `count` | restored_state.tensors of run jabara in lightning.runs. |
| `quant-resume-codec` | `numbers-extra.tex` | global | text | `text` | The lossy codec that quant-resume-loss-diff and quant-resume-loss-finaldiff report (an extra key: the paper cites both quantizers, not one): quant_resume_codec of the report config, one of the resume stage's lossy_codecs, coding every role of lossy_roles (adam_m and adam_v; for Muon also momentum). Both quantizers are reported under quant-resume-maxdiff-linear and quant-resume-maxdiff-log. |
| `quant-resume-loss-diff` | `numbers-extra.tex` | run | loss units | `loss` | For the Trainer run resumed from the archive of quant-resume-codec: max_abs of that run in hf.diffs, the largest absolute loss difference over the resumed steps against the run resumed from the original checkpoint; for a run that diverged, 'diverged at step N' with the largest difference before it. Amended: the largest difference over the resumed steps, not the difference at the last step (that is quant-resume-loss-finaldiff). |
| `quant-resume-loss-finaldiff` | `numbers-extra.tex` | run | loss units | `loss` | final_abs of the run of quant-resume-codec in hf.diffs, or the divergence as for quant-resume-loss-diff. |
| `quant-resume-maxdiff-linear` | `numbers.tex` | run | loss units | `loss` | max_abs of run quant8-linear/1 in hf.diffs, or 'diverged at step N' with the largest difference before it. The weights are coded losslessly: the resume stage's lossy arm applies the codec to lossy_roles only. When the value is a divergence marker the paper's sentence, which expects a number, must be reworded: the report keeps the marker (it never prints a number that hides a divergence) and says so in summary.md and in its log. |
| `quant-resume-maxdiff-log` | `numbers.tex` | run | loss units | `loss` | max_abs of run quant8-log/1 in hf.diffs, or 'diverged at step N' with the largest difference before it. The weights are coded losslessly: the resume stage's lossy arm applies the codec to lossy_roles only. When the value is a divergence marker the paper's sentence, which expects a number, must be reworded: the report keeps the marker (it never prints a number that hides a divergence) and says so in summary.md and in its log. |
| `quant-resume-finaldiff-linear` | `numbers-extra.tex` | run | loss units | `loss` | final_abs of run quant8-linear/1 in hf.diffs, or the divergence. |
| `quant-resume-finaldiff-log` | `numbers-extra.tex` | run | loss units | `loss` | final_abs of run quant8-log/1 in hf.diffs, or the divergence. |
| `quant-resume-err-adam-m-linear` | `numbers-extra.tex` | run | tensor units | `sci2` | Largest absolute error the quant8-linear/1 Trainer checkpoint's archives recorded for role adam_m: max_abs_err of role adam_m in the archives of hf.checkpoints arm quant8-linear/1. |
| `quant-resume-err-adam-v-linear` | `numbers-extra.tex` | run | tensor units | `sci2` | As quant-resume-err-adam-m-linear for role adam_v. |
| `quant-resume-err-momentum-linear` | `numbers-extra.tex` | run (muon only) | tensor units | `sci2` | As quant-resume-err-adam-m-linear for role momentum (Muon's momentum_buffer). |
| `quant-resume-err-adam-m-log` | `numbers-extra.tex` | run | tensor units | `sci2` | As quant-resume-err-adam-m-linear for the quant8-log/1 checkpoint. |
| `quant-resume-err-adam-v-log` | `numbers-extra.tex` | run | tensor units | `sci2` | As quant-resume-err-adam-v-linear for the quant8-log/1 checkpoint. |
| `quant-resume-err-momentum-log` | `numbers-extra.tex` | run (muon only) | tensor units | `sci2` | As quant-resume-err-momentum-linear for the quant8-log/1 checkpoint. |
| `save-checkpoint-gb` | `numbers.tex` | run | GB | `decimal1` | Raw size of the tensors of one checkpoint in the save and load measurement: OverheadResult.raw_tensor_bytes / 1e9. |
| `save-stored-percent` | `numbers-extra.tex` | run | % of original | `decimal1` | Added: bytes of the archives a save with attach wrote over the bytes of the files they replace: 100 * (model.safetensors.jbr + optimizer.pt.jbr of a jabara save) / (model.safetensors + optimizer.pt of a plain save), from SaveSample.files of overhead.json. Whole files, archive index included; the other files of the checkpoint are left out because both arms write them alike. The report refuses when the saves of one arm differ in these sizes. |
| `save-seconds-plain` | `numbers.tex` | run, overhead machine | s | `decimal1` | Mean time a Trainer checkpoint save without attach blocks training: save_blocking_seconds.plain.mean. Amended: the time Trainer._save_checkpoint blocks, with the files possibly still in the page cache; save-seconds-plain-durable includes the fsync. |
| `save-seconds-jabara` | `numbers.tex` | run, overhead machine | s | `decimal1` | Mean time the same save with attach blocks training, compression, fsync and verification of the archives included: save_blocking_seconds.jabara.mean. Amended: blocking time, as for save-seconds-plain. |
| `save-seconds-plain-durable` | `numbers-extra.tex` | run, overhead machine | s | `decimal1` | Mean time from the start of a save without attach to the end of an fsync of every file of the checkpoint and of its directory: save_durable_seconds.plain.mean. |
| `save-seconds-jabara-durable` | `numbers-extra.tex` | run, overhead machine | s | `decimal1` | As save-seconds-plain-durable with attach: save_durable_seconds.jabara.mean. |
| `load-seconds-plain` | `numbers.tex` | run, overhead machine | s | `decimal1` | Mean time a resumed Trainer without Jabara spends in its two checkpoint loaders with the checkpoint's files in the page cache: load_seconds.warm.plain.mean. Amended: the warm page cache; load-seconds-plain-cold is the cold one. |
| `load-seconds-jabara` | `numbers.tex` | run, overhead machine | s | `decimal1` | As load-seconds-plain with attach, the restore from the archives included: load_seconds.warm.jabara.mean. Amended: the warm page cache, as for load-seconds-plain. |
| `load-seconds-plain-cold` | `numbers-extra.tex` | run, cold page cache, overhead machine | s | `decimal1` | As load-seconds-plain with the checkpoint's pages dropped from the page cache before each load: load_seconds.cold.plain.mean. Emitted when the report config's page_cache lists cold. |
| `load-seconds-jabara-cold` | `numbers-extra.tex` | run, cold page cache, overhead machine | s | `decimal1` | As load-seconds-jabara with a cold page cache: load_seconds.cold.jabara.mean. Emitted when the report config's page_cache lists cold. |
| `loc-codec` | `numbers.tex` | global | lines | `count` | Non-blank lines of ZlibCodec: the codec_with_params.py row of the checked table in examples/extend/README.md at setup-commit. |
| `loc-schema` | `numbers.tex` | global | lines | `count` | Non-blank lines of ROLES and AdafactorSchema: the custom_schema.py row of the checked table in examples/extend/README.md at setup-commit. |
| `loc-assigner` | `numbers.tex` | global | lines | `count` | Non-blank lines of MomentsLossy: the custom_assigner.py row of the checked table in examples/extend/README.md at setup-commit. |

`table-lossless.tex`: Table 2: lossless codecs over every checkpoint of every run. Rows without a base come from the lossless sections; the delta rows from the delta_prev sections (base: the previous checkpoint of the same run; the first checkpoint of a run has none). The report refuses a delta row with a fallback tensor.

| column | rows | measure | role | unit | format |
|---|---|---|---|---|---|
| weight % | `zstd/1` (lossless), `bytegroup-zstd/1` (lossless), `zipnn/1` (lossless), `xor-delta/1` (delta_prev), `sub-delta/1` (delta_prev) | `size` | weight | % of raw | `decimal1` |
| adam_m % | `zstd/1` (lossless), `bytegroup-zstd/1` (lossless), `zipnn/1` (lossless), `xor-delta/1` (delta_prev), `sub-delta/1` (delta_prev) | `size` | adam_m | % of raw | `decimal1` |
| adam_v % | `zstd/1` (lossless), `bytegroup-zstd/1` (lossless), `zipnn/1` (lossless), `xor-delta/1` (delta_prev), `sub-delta/1` (delta_prev) | `size` | adam_v | % of raw | `decimal1` |
| all % | `zstd/1` (lossless), `bytegroup-zstd/1` (lossless), `zipnn/1` (lossless), `xor-delta/1` (delta_prev), `sub-delta/1` (delta_prev) | `size` | every role | % of raw | `decimal1` |
| encode MB/s | `zstd/1` (lossless), `bytegroup-zstd/1` (lossless), `zipnn/1` (lossless), `xor-delta/1` (delta_prev), `sub-delta/1` (delta_prev) | `encode_mb_per_s` | every role | MB/s | `integer` |
| decode MB/s | `zstd/1` (lossless), `bytegroup-zstd/1` (lossless), `zipnn/1` (lossless), `xor-delta/1` (delta_prev), `sub-delta/1` (delta_prev) | `decode_mb_per_s` | every role | MB/s | `integer` |

`table-lossy.tex`: Table 3: the 8-bit quantizers over every checkpoint of every run (quant8 sections). max err is the largest max_abs_err of the role's rows, in the tensors' own units.

| column | rows | measure | role | unit | format |
|---|---|---|---|---|---|
| weight % | `quant8-linear/1` (quant8), `quant8-log/1` (quant8) | `size` | weight | % of raw | `decimal1` |
| weight max err | `quant8-linear/1` (quant8), `quant8-log/1` (quant8) | `max_abs_err` | weight | tensor units | `sci2` |
| adam_m % | `quant8-linear/1` (quant8), `quant8-log/1` (quant8) | `size` | adam_m | % of raw | `decimal1` |
| adam_m max err | `quant8-linear/1` (quant8), `quant8-log/1` (quant8) | `max_abs_err` | adam_m | tensor units | `sci2` |
| adam_v % | `quant8-linear/1` (quant8), `quant8-log/1` (quant8) | `size` | adam_v | % of raw | `decimal1` |
| adam_v max err | `quant8-linear/1` (quant8), `quant8-log/1` (quant8) | `max_abs_err` | adam_v | tensor units | `sci2` |
<!-- /report-keys -->

</details>

### 出力のコピー

#### 論文

論文へ反映するには、`.tex` ファイルを論文の `generated/` ディレクトリにコピーし、チェッカを実行する。

```bash
cp data/outputs/llm/report/paper/generated/*.tex <paper>/generated/
python3 <paper>/scripts/check_numbers.py
```

チェッカは `numbers.tex` だけを読み、`main.tex` が引用するキーが過不足なく定義されていることを検査する。別のキーを引用したい場合は、仕様の `in_paper` を有効にし、論文側の `NUMBERS-NEEDED.md` と `main.tex` に同時に追加する。論文は `numbers-extra.tex` を読まない。

日本語版の論文 `main_ja.tex` は、`numbers.tex` を読む行の直後に `\InputIfFileExists{generated/numbers-ja.tex}{}{}` を置いて `numbers-ja.tex` を読み込む。これにより `\jbrset` が論文の四つの英語句キーを日本語の値で上書きする。`numbers-extra.tex` も読む論文ではその後に `numbers-ja.tex` を読み込むため、`train-cpu` と `overhead-cpu` も日本語になる。発散の印や、`ratio-whole-best-codec`・`vision-ratio-whole-best-codec` のコーデック ID を含め、その他のキーは英語版論文と同じままである。

#### サイト

サイトへ反映するには `web/scripts/publish_report.py` を使う。このスクリプトは `site/data/` のレポートファイルを無変更で `web/public/data/` へコピーし、前回公開した計測ファイルを削除する。`web/public/data/manifest.json` には計測エントリを先に並べ（各エントリに `numbers.json` から取得した `compare.json` のコミットを付与する）、合成レポートを最後に置く。続けて、公開ファイルに下記以外のフィールド、絶対パス、ホスト名、ジョブ ID、メールアドレスが含まれていれば失敗する。CI では `tests/web/test_site_data.py` が同じ検査を実行する。

```bash
uv run python web/scripts/publish_report.py data/outputs/llm/report/paper
uv run pytest tests/web
```

サイトのデータとして公開されるのは次の項目だけである。

- 無変更の各 `BenchReport` ファイル: `environment` の全フィールド（jabara、Python、NumPy、zstandard のバージョンと `optional_packages`、OS とカーネル文字列 `platform`、CPU アーキテクチャ `machine`、`cpu_model`、論理 CPU 数 `cpu_count`、`load_average_1m`、`threads`、`repeats`、`warmup_passes`、`chunk_size`）および全行（候補、役割、コーデック ID とパラメータ、バイト数、秒数、誤差、フラグ）。結果ページはこれらすべてを検証して表示するため、項目を省くには `web/` の修正が必要になる。
- `manifest.json`: ファイルごとの名前、題名（モデル名、オプティマイザ、ステップ、セクション）、注記（実行ディレクトリ名、モデルの Hub ID またはローカルディレクトリ名のみ、乱数初期化、オプティマイザ、ステップ数、シード、学習デバイス、CPU モデル、スレッド数、反復回数、コミット、その実行の `compare.json` の SHA-256）、および同じコミットを独立フィールドとして持つ `commit`。

サイトのファイルにパス、ユーザ名、ホスト名は入らない。論文リポジトリに入れる `numbers.json` と `summary.md` では、すべてのパスを出力ディレクトリからの相対パスで記録する。出力ディレクトリからの相対パスにユーザ名やホームディレクトリ名が含まれる結果ディレクトリ（たとえば出力がリポジトリ内にあり、結果が `/scratch/<user>/` にある場合）はレポートが拒否するため、結果と出力は `data/outputs/` のような一つのディレクトリ配下にまとめる。
