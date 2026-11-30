# LLM 実験

[English](README.md) / 日本語

五つの段階がある。`train/run_train.py` は因果言語モデルをファインチューニングしてチェックポイントを保存する。
三つの段階がその `train.json` を読む。`compare/run_compare.py` はそのチェックポイントに登録済みの全コーデックをかけ、
`resume/run_resume.py` は Jabara のアーカイブと元のチェックポイントのそれぞれから学習を再開し、
`overhead/run_overhead.py` は `Trainer` のチェックポイント保存と読み込みの時間を Jabara の有無で測る。
この四つのスクリプトは JSON の設定を一つ読み、JSON の結果ファイルを一つ書く。結果ファイルが同じ `run_key` をすでに記録していれば、
何もせずに終わる。`report/run_report.py` は複数の実行の結果ファイルと、設定が名前を挙げていれば
[`vision/`](../vision/README_JA.md) の画像分類の実行の結果ファイルを読み、論文に載るすべての数値を書く。
リポジトリのルートで実行する。

設定は `config/llm/<stage>/<script>/` の下にある。

| バリアント | デバイス | 内容 |
|---|---|---|
| `smoke_cpu`、`smoke_cpu_muon` | CPU | SmolLM2 のトークナイザと乱数で初期化した 2 層のモデル、AdamW または Muon、6 ステップ、チェックポイント 3 個。四つの段階で最適化手法ごとに約 1 分 |
| `smollm2_135m_adamw`、`smollm2_135m_muon` | CUDA | 論文の SmolLM2-135M の実行。四つの段階をすべて行う。研究室クラスタの GPU 1 枚（RTX 3090）で行う |
| `smollm2_360m_adamw`、`qwen2_5_0_5b_adamw` | CUDA | 論文で使う大きい方の二つのモデルの実行。`train` と `compare` だけを行う（`resume` と `overhead` の設定はない）。同じ GPU で行う |

レポートの設定は実行の組ごとに一つある。`smoke_cpu`（スモーク用の二つの実行と、画像分類のスモーク用の実行）、
`smollm2_135m`（SmolLM2-135M の二つの実行。画像分類の実行は挙げないので `vision-*` のキーは出ない）、
`paper`（論文用の四つの実行すべてと、画像分類の実行 `resnet18_cifar10_sgd`）である。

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

論文に載せる数値を出す一連の実行は、一つのコミットで、未コミットの変更のない作業ツリーから、空の出力ディレクトリに対して行う。
レポートは異なるコミットの結果を受け付けない。一方、コミットは各段階の `run_key` に含まれない。結果ファイルがすでにある段階は
新しいコミットでも実行し直さないので、その結果は古いコミットのままになる。別のコミットで論文用の実行をやり直すときは、
先に出力ディレクトリを消す（または新しいディレクトリを選ぶ）。

### 論文の実行

| モデル | パラメータ数 | Hub のリビジョン | ライセンス | 最適化手法 | 段階 |
|---|---|---|---|---|---|
| `HuggingFaceTB/SmolLM2-135M` | 134.5 M | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | Apache-2.0 | AdamW、Muon | train、compare、resume、overhead |
| `HuggingFaceTB/SmolLM2-360M` | 361.8 M | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | Apache-2.0 | AdamW | train、compare |
| `Qwen/Qwen2.5-0.5B` | 494.0 M | `060db6499f32faf8b98477b0a26969ef7d8b9987` | Apache-2.0 | AdamW | train、compare |
| torchvision の `resnet18`（画像分類の実行 `resnet18_cifar10_sgd`、[`scripts/vision/`](../vision/README_JA.md)） | 11.2 M（11,181,642） | なし（乱数で初期化して学習し、重みはダウンロードしない） | なし | モーメンタム付き SGD | train、compare |

135M のパラメータ数は試行で得た `train.json` の `parameters` で、ほかの二つは同じ試行の `model.safetensors` のバイト数 / 4 である
（レポートは各 `train.json` の `parameters` の正確な値を出力する）。ライセンスはモデルカードに書かれたものである。
三つの設定は同じ条件で学習する。150 ステップ、等間隔に 3 回保存、系列長 256、バッチサイズ 8、学習率 1e-4、
重み減衰 0.01、勾配ノルムのクリップ 1.0、シード 0、FP32、CUDA である。三つが `model`、`revision`、`out_dir`（Muon では
`optimizer` も）以外で異ならないことは、テストで固定している。大きい二つのモデルは GPU 時間とディスクを抑えるため、
`train` と `compare` だけを行う。

実行する順にコマンドを並べる。リポジトリのルートで実行し、先に `JABARA_LOCAL_SCRATCH` を設定する
（[work_dir の選び方](#work_dir-の選び方)を参照）。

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

画像分類の実行（CIFAR-10、300 ステップ、保存 3 回）は、言語モデルの実行と同じコミットで、その `compare` は同じ `threads` と
`repeats`、同じマシンで行う（[report/run_report.py](#reportrun_reportpy)を参照）。レポートはこの実行を四つの `vision-*` のキーのためにだけ読む。

論文用の実行ではコマンドラインの上書きを使わない。設定がコミット済みの設定ファイルと一致しない結果は、レポートが受け付けないからである。
上書き（`--field=value`。段階の設定のどの項目でもよい）は、試行やスモーク用の実行に使う。

マシンが満たすべき条件は次のとおり。

- 作業ツリーは、一つのコミットにある git のチェックアウトで、`src`、`scripts`、`config`、`pyproject.toml`、`uv.lock` に未コミットの変更がない。
  各段階は `git rev-parse HEAD` の結果と作業ツリーの変更の有無を記録し、レポートは変更のある作業ツリーと
  異なるコミットの結果を受け付けない。ファイルのコピー（`git archive` や tar）にはコミットがない。別の git リポジトリの中に置いたコピーはそのリポジトリのコミットを
  記録してしまうので、各段階は開始時に、リポジトリの最上位（`git rev-parse --show-toplevel`）が `src/jabara_experiments` と
  `src/jabara` を含むルートであり、両方が記録するコミットで追跡されていなければエラーで止まる。git worktree は使える。
  リポジトリに接続できないマシンへコミットを持ち込むには、そのコミットのブランチから bundle を作って転送し、
  マシン上で clone してそのコミットをチェックアウトする。

  ```bash
  git branch paper-runs <commit> && git bundle create jabara.bundle paper-runs   # リポジトリのある側
  git clone jabara.bundle jabara && cd jabara && git checkout -B main <commit>   # マシン上
  ```

  clone 時に「remote HEAD refers to nonexistent ref」という警告が出るが、その後の `git checkout -B` が成功すれば問題ない。

- `JABARA_LOCAL_SCRATCH` は計算ノード自身のディスク（`df -T` が `ext4` や `xfs` を示す）にあるディレクトリを指す。
  ネットワークファイルシステムやメモリ上のファイルシステム（`tmpfs`、`/dev/shm`）は使えない。overhead の段階は、
  ネットワークファイルシステムでは cold のページキャッシュを拒否し、`tmpfs` も拒否する。
  [work_dir の選び方](#work_dir-の選び方)を参照。`$TMPDIR` がそのようなディレクトリだとは決めつけない。
  クラスタでは `$TMPDIR` がネットワークファイルシステムのことがあるので、`df -T` で確かめる。
- 設定どおりのバッチサイズと系列長での GPU メモリは、24 GiB の GPU での試行で次のとおりだった。
  SmolLM2-135M は 6.1 GiB、SmolLM2-360M は 11.1 GiB、Qwen2.5-0.5B は 14.9 GiB である。
- `train` の出力のディスク容量は、1 回の実行で 3 回保存する場合、FP32 のチェックポイント 1 個は、SmolLM2-135M の AdamW で約 1.6 GB
  （Muon では 1.2 GB）、SmolLM2-360M で 4.3 GB、Qwen2.5-0.5B で 5.9 GB である。1 回の実行では約 4.8 GB、3.6 GB、13 GB、18 GB になる。
  `compare` と `overhead` はこれに加えて書き込む。
- `compare` はコーデックの時間を測るので、ほかの処理がない状態のマシンで、どの実行も同じ数の物理コアで行う
  （設定の `threads` は 8 で、レポートは `threads` の異なる実行を受け付けない）。試行では、`repeats=1`、8 コアで、
  SmolLM2-135M の AdamW のチェックポイント 1 個あたり約 7 分かかった。論文の設定は `repeats=3` で、時間はチェックポイントの大きさに応じて
  増える（360M と 0.5B のチェックポイントは、135M の AdamW のものの 2.7 倍と 3.7 倍である）。
- CUDA での学習は、研究室クラスタの GPU でビット単位に再現できる。試行では SmolLM2-135M を 30 ステップ、AdamW と Muon で 2 回ずつ行い、
  損失もすべての保存時点のチェックポイントの SHA-256 も一致した。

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
  研究室クラスタの GPU での SmolLM2-135M の 30 ステップの実行（AdamW と Muon）では、これを確認した。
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

チェックポイントごとに次のセクションを実行する。各セクションは、候補を `jabara.bench.compare` で測る。
新しいプロセス一つにつき候補を一つ、計測するパスを一回とし、各プロセスのレポートを一つの `BenchReport` にまとめて埋め込む。

| セクション | テンソル | 候補 |
|---|---|---|
| `lossless` | 両ファイルの全テンソル | ベースを必要としない登録済みの可逆コーデックすべて |
| `quant8` | 両ファイルの全テンソル | `quant8-linear/1`、`quant8-log/1` |
| `delta_prev` | 両ファイルの全テンソル | 直前のチェックポイントに対する `xor-delta/1`、`sub-delta/1` |
| `delta_first` | 両ファイルの全テンソル | 最初のチェックポイントに対する `xor-delta/1`、`sub-delta/1` |

最初のチェックポイントには差分のセクションがない。二つ目は直前のチェックポイントが最初のものと同じなので、`delta_prev` だけを持つ。

候補ごとにプロセスを分ける理由: 一つの `compare` の呼び出しに入った候補どうしは、メモリアロケータを通じて互いの時間を変える。
プロセスは自分のアロケータを元に戻せない（`DESIGN.md` の "Comparison"）。
このステージは、チェックポイントのテンソルを（差分のセクションではベースのチェックポイントのテンソルも）`out_dir` の下の一時ディレクトリのファイルに書き、
`python -m jabara_experiments.llm.isolation` のプロセスを `repeats` ラウンド実行する。
一つのラウンドでは各候補を一回ずつ、偶数番目のラウンドではセクションの順に、奇数番目のラウンドでは逆順に実行する。
`compare` 自身のラウンドと同じ順序なので、マシンの速度の変化は候補に分散する。
各プロセスはテンソルを自分のメモリに読み込み、候補を一つ、`repeats=1` として `compare` を実行する。
ユーザーの保存と読み込みは既定の設定で動くので、プロセスのアロケータは既定の設定のままにする。
プロセスには、glibc のアロケータが読む変数（`MALLOC_*`、`GLIBC_TUNABLES`）も macOS のアロケータが読む変数（`Malloc*`）も渡さない。
アロケータを置き換えうるライブラリを指すプリロードの変数（`LD_PRELOAD`、`DYLD_INSERT_LIBRARIES`）も渡さない。
`/etc/ld.so.preload` にライブラリが書かれていれば、ローダがすべてのプロセスに読み込むので、このステージは実行を拒否する。
`compare.json` は、これを `isolation` に記録する。`candidates_per_process`（1）、各プロセスが報告した `allocator`
（Linux では `glibc` と `platform.libc_ver()` の返すバージョン、macOS ではシステムのアロケータを指す `macOS` と macOS のバージョン、ほかのシステムでは `unknown`）、
ステージを実行した環境で設定されていたアロケータとプリロードの変数 `removed_variables` である。
サイズ、`bit_exact`、`max_abs_err`、`decode_error`、`fallback_tensors` は、すべての候補を一回の呼び出しで測ったときと同じである。
まとめる処理は、これらが一致しないプロセスを拒否する。
計測するパス一回ごとに、プロセスの起動、テンソルの読み込み、計測しない符号化一回、計測しないラウンド一回の時間がかかる。
プロセスはチェックポイント（差分のセクションではベースも）をメモリマップではなく通常の読み込みで自分のメモリに読む。
そのため計測するパスはメモリ上の入力を読み、入力のページフォールトを含まない。
プロセスの実行中、ステージ自身はテンソルを持たない。ファイルを書いたらチェックポイントを解放し、
アーカイブの確認、bfloat16 へのキャスト、パラメータの誤差のためにファイルを読み戻す。

プロセスには、ステージの環境のうち次の変数だけを渡す。`PATH`（macOS では `jabara.bench` が CPU の名前を得るために `sysctl` を実行する）、
`TMPDIR`、`PYTHONPATH` と `LD_LIBRARY_PATH`（同じコードと共有ライブラリを読み込むため）、スレッドの設定
`OMP_*`、`KMP_*`、`MKL_*`、`OPENBLAS_*`、`VECLIB_MAXIMUM_THREADS`、`NUMEXPR_*` と、`PYTHONUTF8=1` である。
トークン、アロケータやプリロードの変数など、ほかの変数は渡さず、結果にはどの変数の値も記録しない。
600 秒に、読み込むテンソル 1 MB あたり 2 秒を足した時間を超えて動いたプロセスは強制終了し、ステージは候補、ラウンド、制限時間を示すエラーで止まる。
`SIGINT` または `SIGTERM` を受けると、ステージは実行中のプロセスを終了させ、記録ファイルを置いた一時ディレクトリを消してから終わる。

セクションとは別に、各チェックポイントは次のものも持つ。

- `archive_checks`: 可逆な各候補で、また直前のチェックポイントに対する差分の各候補で、チェックポイントを `write_archive` で書き、
  全テンソルを `Archive.read` で読み戻した結果。`tensors` と `identical` はテンソルの数で、
  `errors` は読み戻した内容が違ったテンソルや読み出しで例外が出たテンソルを一つずつ挙げる。
- `bf16_cast`: 重みを bfloat16 にキャストしてから、可逆な各コーデックで符号化した結果。これは非可逆な変換で、学習が書いたファイルではない。
  各要素は `lossless: false` を持ち、FP32 の重みに対するキャストの `max_abs_err` と、何であるかを示す `label` を持つ。
  `raw_bytes` は `quant8` の行と同じく FP32 の重みのバイト数である。セクションにもセクションの合計にも含めない。
- `tar_zstd`: ベースライン。保存されたままの二つのファイルを `model.safetensors`、`optimizer.pt` の順に tar へまとめ、更新時刻・所有者・グループを 0 に正規化する。そのため tar のバイト列はファイルの名前と内容だけで決まる。これを `zstd` コマンドがレベル 3 とレベル 19 で、`-T<threads>` を付けて圧縮する。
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
- `encode_seconds_all`、`decode_seconds_all`: 単位は秒。計測したパス（`repeats` 回、それぞれ別のプロセス、実行順）ごとに一つで、
  それぞれ `threads` スレッドのプール上で、ロールの全テンソルの全チャンクをコーデックが処理した経過時間である。
  計測は、それらのスレッドが `environment.spin_seconds` だけ空回りした直後に始まる。
  チャンクは 16 MiB なので、それより小さいテンソルは一つのスレッドで処理される。
  `encode_seconds` と `decode_seconds` はその最小値。この秒数に含まれないものは `DESIGN.md` の "Comparison" にある。
- `bit_exact`: デコード結果が入力とバイト単位で一致したか。`max_abs_err`: 非可逆な行の最大絶対誤差で、単位はテンソル自身の値と同じ（デコードが失敗した行では `null`）。
- `fallback_tensors`: 差分の候補がベースなしで符号化したテンソルの数。書き出された `compare.json` では常に 0 である。

一つのプロセスが測るのは、一つのチェックポイントの一つのセクションにおける一つの候補で、ロールごとに計測する符号化とデコードが一回ずつである。
その前にプロセスは、スレッドプールの起動時にプールの全スレッドを空回りさせ、ウォームアップ（候補の各コーデックで 64 KiB の切れ端を一回処理する）を行い、
そのロールについて計測しない符号化を一回と、計測しない符号化とデコードのラウンドを一回行う。
計測する符号化とデコードは、それぞれのスレッドが `environment.spin_seconds` のあいだ空回りした直後に始まる。
したがって表が示すのは、同じ処理を計測せずに一回行った直後のプロセスでのコーデックであり、新しいプロセスの最初の保存ではない。
セクションの `report.environment` はプロセスのものである。`repeats` は候補一つあたりのプロセスの数で、
行の `repeats` 個の秒数は、この一つの状態をプロセスごとに一回ずつ測った標本であり、一つのプロセスでの後の回ではない。
`load_average_1m` は最初のプロセスのもの、`optional_packages` はいずれかのプロセスで読み込まれたパッケージすべてである。
スループットを示すときは、実行の `repeats`（各レポートの `environment.repeats`）と、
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
- `quant-resume-maxdiff-log` と `quant-resume-maxdiff-linear`: `lossy_codecs` の両方を実行し、論文はそれぞれについて
  データが示すことを述べる。引用する損失の差は `hf.diffs` の非可逆の実行の `max_abs`（再開後のステップでの最大。重みは
  可逆のままで、コーデックは `lossy_roles` にだけかける）で、`final_abs` も併せて記録する。`diverged_at_step` が設定された
  実行には引用できる差がないので、キーは発散の印を持ち、論文の文は書き直す必要がある。
- `resume-restored-tensors-hf` は `hf.runs` の `jabara` の `restored_state.tensors` である。この段階の検査は、その実行の
  `restored_state.identical` が偽の `resume.json` を受け付けないので、キーが出力されたときは論文の「復元した N 個の
  テンソルはすべて保存したものと一致した」が成り立つ。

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
既定値はない。クラスタでは、計算ノード自身のディスク上のディレクトリを選ぶ。ジョブのローカルスクラッチ（場所はサイトの文書にある）がそれにあたる。
`$TMPDIR` がそのディレクトリとは限らない。クラスタではネットワークファイルシステムのことがあるので、`df -T` がローカルの種類を示すときだけ使う。ホームやプロジェクトのディレクトリは
たいてい NFS か Lustre である。計算ノード上で `df -T <dir>`（または `findmnt -T <dir>`）を実行して確かめる。種類が
ローカルデバイス上の `ext4` や `xfs` などであればよく、`nfs`、`lustre`、`tmpfs`、`fuse.*` は使わない。`tmpfs` のページは
捨てられないので、残存率の検査で拒否される。スモーク用の設定は `data/outputs/` の下に書き、`warm` だけを測る。

## report/run_report.py

```bash
uv run python scripts/llm/report/run_report.py config/llm/report/run_report/paper.json
```

設定に並べたすべての実行について、並べた段階をすべて終えてから実行する。このスクリプトは何も計測しない。結果ファイルを検証し、
論文に載るすべての数値をそこから計算し、各数値がどの結果フィールドに由来するかと合わせて書き出す。設定の項目は次のとおり。

- `runs`: 学習の実行ごとに、`train.json` と `compare.json` のあるディレクトリと、その段階を持つ実行では `resume.json` と
  `overhead.json` のあるディレクトリ（ディレクトリを省いた実行は、その段階を持たないと宣言したことになる。
  並べた段階には結果が必要である）。最初の実行のモデルを主モデルとする。主モデルには AdamW の実行と Muon の実行が
  一つずつ必要で、どちらも四つの段階をすべて持つ。ほかのモデルは最適化手法ごとに実行が高々一つで、その実行は
  `train` と `compare` だけを並べてよい。`resume` と `overhead` に由来するキー（`resume-*`、`quant-resume-*`、`save-*`、
  `load-*`、`overhead-*`）は、その段階を持つ実行から計算する。表と `pooled` のキー（`setup-*`、`ratio-*` など）は、
  並べたすべての実行を対象にする。
- `vision`: 省略できる。画像分類の実行の `train.json` と `compare.json` のあるディレクトリ（画像分類のパイプラインが持つ
  二つの段階）。その結果はほかの実行と同じように読んで検査するが、表にも `pooled` のキーにも入らず、四つの `vision-*` の
  キーだけが読む。論文はその四つを引用するので、`paper` の設定はこの実行を挙げる。`vision` を省いた設定は `vision-*` の
  キーを出さない。
- `quant_resume_codec`: `quant-resume-codec` と `quant-resume-loss-diff` の量子化器。この二つは論文がもう引用しない
  追加のキーである。量子化器は二つとも、論文が引用する `quant-resume-maxdiff-log` と `quant-resume-maxdiff-linear` で報告する。
- `page_cache`: どの `overhead.json` も読み込みの標本を持つべきページキャッシュの状態。多くても少なくてもいけない。
  `warm` を必ず含める。論文用は `["warm", "cold"]`、スモーク用は `["warm"]` である。Linux 以外ではページを捨てられないからである。
- `out_dir`: 書き出し先。

`out_dir` の下に次のファイルを書く。

| ファイル | 中身 |
|---|---|
| `generated/numbers.tex` | 論文が引用するキー（`in_paper`）ごとの `\jbrset{<key>}{<value>}`。論文の `NUMBERS-NEEDED.md` にある 35 個のキーである |
| `generated/numbers-ja.tex` | 値が英語の句である論文のキー（`setup-models`、`setup-optimizers`、`setup-dtypes`、`setup-cpu`）と、`numbers-extra.tex` が英語で書く `setup-allocator`、`train-cpu`、`overhead-cpu` を、同じキー名のまま、同じデータから作った日本語の値で書く。句は日本語にし、モデル、最適化手法、dtype、CPU、C ライブラリ、変数の名前はそのまま残す |
| `generated/numbers-extra.tex` | それ以外のキーについて `numbers.tex` と同じもの |
| `generated/table-lossless.tex`、`generated/table-lossy.tex` | 表 2 と表 3 の本体の行。罫線はなく、1 行に 1 行ずつ書き、各行は `\\` で終わる |
| `numbers.json` | すべてのキーと表のすべてのセルについて、印字する値、丸める前の `number`、単位、書式、定義、`formula`、`fields`（読んだ結果ファイルとフィールド）。設定（実行のディレクトリは出力ディレクトリからの相対パス）。読んだすべての結果ファイルと、その SHA-256、コミット、デバイス、開始時刻、その設定と一致したコミット済みの設定ファイル（`config_file`） |
| `summary.md` | 実行、画像分類の実行、キー、表、出典を、人が読むための Markdown の表にしたもの。キーの値が発散の印のときは、先頭に `Warnings` の節を置く |
| `site/data/` | 言語モデルのすべての `compare.json` のすべての `BenchReport` を手を加えずに、実行、チェックポイント、セクションごとに 1 ファイル。それぞれを `synthetic: false` で並べ、計測したものであること、CPU、スレッド数と反復回数、実行とコミットを注記に書いた `manifest.json`。パスは書かない（下を参照） |

値はすべて、結果ファイルの整数と浮動小数点数の正確な分数から厳密に計算し、`format_value` で一度だけ丸める。
百分率、GB、秒は小数第 1 位に四捨五入する。MB/s は整数に四捨五入し、3 桁ごとに区切る。誤差と損失の差（`sci2` と `loss` 書式）は、
10 進の値を四捨五入して有効数字 2 桁にする。1 未満は `$3.1{\times}10^{-4}$` の形、ちょうど 0 は `0`、1 以上は位取り記法で書く
（59.0388 は `59`、2.236 は `2.2`、12345.6 は `12,000`、9.95 は `10`、0.999 は `1.0`）。個数は丸めずに 3 桁ごとに区切る。論文のチェッカーは
キー名、`&`、`\\` しか読まないので、区切りの `,` を受け付ける。発散した非可逆な再開は数値だけを書かず、
`diverged at step N, after differing by at most X` と書く。`numbers.json` でのその `number` は `null`、`diverged` は `true` である。
NaN や無限大があればレポートは止まる。

量子化器の実行が発散すると、`quant-resume-maxdiff-log` や `quant-resume-maxdiff-linear` を使う論文の文は文法が合わなくなる
（「差は最大 diverged at step 3 であった」）。レポートは印をそのまま書いたうえで、そのことを知らせる。`summary.md` の
先頭の `Warnings` の節と、`WARNING` のログ行が、該当するキーを一つずつ挙げ、論文がそのキーを引用しているかも書く。
文を書き直すのはそのためである。論文が引用する印は `numbers.tex` で `\textcolor{red}{\textbf{...}}` に包み、欠けたキーと同じく PDF で赤く表示する。`numbers.json` は素の文字列のままで、終了コードは 0 のままである。レポートはどちらの場合の文も作らない。

0 でない値を 0 と書くことはない。小数第 1 位や整数に丸めると `0.0` や `0` になる値は、代わりに有効数字 2 桁に四捨五入して
書く。0.0432 秒は `0.043`、0.4 MB/s は `0.40` となる。このとき `numbers.json` のその項目は `two_significant_digits: true`
になる。ちょうど 0 の値は従来どおり `0.0` や `0` と書く。表のセルにも同じ規則を使う。表 2 と表 3 の列はすべて右寄せの
`r` 列なので、`0.043` のようなセルもそのまま組める。損失と誤差（`sci2`、`loss`）は 0 でない値を 0 に丸めないので、この規則は要らない。

`out_dir` はレポートのものとして扱う。レポートはすべてのファイルを `out_dir` の隣の新しいディレクトリに書き、書き終えたら
そのディレクトリを `out_dir` と入れ替える。そのため `out_dir` には今回のレポートのファイルだけが残る。レポートが受け付けを
拒むときは `out_dir` を消す（結果ファイルは残す）。これで、下のコピー手順が以前のレポートの数値を拾うことはない。
`out_dir` がシンボリックリンクのとき、または空でもなくレポートの出力でもないとき、レポートはそれに手を付けずに止まる。
レポートの出力とは、レポートの `numbers.json` があり、`numbers.json`、`summary.md`、`generated/`、`site/` のほかに何もない
ディレクトリである。

次のいずれかにあたると、レポートは何も書かずに `out_dir` を消し、該当するファイルと理由をすべて挙げたエラーで終わる。

- 結果ファイルがない。または段階が `<stage>.failed.json` を残した。
- 結果ファイルが検証を通らない。または、それが対象とするファイル（`train.json` やチェックポイントのファイル）が書いた後に変わった。
- その段階自身の `failures()` が何かを見つける。可逆な再開の損失が NaN である場合などである。
- 作業ツリーに未コミットの変更がある状態で計測した（`environment.git_dirty`）。
- 結果が一つのコミットにそろっていない（すべての実行のすべての段階の `environment.git_commit`。画像分類の実行の
  `train.json` と `compare.json` も含む）。またはリポジトリにそのコミットがない。メッセージはコミットごとにそのファイルを挙げ、どうすればよいか（すべての実行のすべての段階を一つのコミットで、空の
  出力ディレクトリに対して実行し直す）を示す。`setup-commit` はそのコミットであり、`loc-*` のキーは作業ツリーではなく、
  そのコミットにある `examples/extend/README.md`（`git show <commit>:<path>`）から読む。
- 結果ファイルが記録する設定が、そのコミットの `config/llm/<stage>/run_<stage>/`（画像分類の実行では
  `config/vision/train/run_vision_train/` と `config/vision/compare/run_compare/`）にあるどの設定ファイルとも一致しない。
  比べるのはファイルのバイト列ではなく、検証した後の設定である。コマンドラインで上書きした実行や、コミットしていない設定
  ファイルでの実行がこれにあたる。メッセージは実行、最も近いコミット済みのファイル、異なるフィールドをすべて挙げる。
  レポートはコミット済みの設定を各段階と同じように検証するので、論文用の overhead の設定には、overhead の段階のときと同じ
  `JABARA_LOCAL_SCRATCH` が要る。
- 段階がその実行のものとは別の `train.json` を読んだ（画像分類の実行の `compare` も含む）。または再開の段階が、`quant8-linear/1` と `quant8-log/1` 以外の
  コーデックを、`adam_m` と `adam_v`（Muon では `momentum` も）以外のロールにかけた。
- 主モデルに AdamW か Muon の実行がない、または主モデルの実行に `resume` か `overhead` がない。あるモデルに同じ最適化手法の実行が二つある。
  二つの実行のディレクトリ名が同じである。二つのモデルの名前が同じである。
- `overhead.json` が `page_cache` と異なるページキャッシュの状態の読み込みの標本を持つ。
- 比較の段階どうしで、スレッド数（overhead の段階の `attach` のものを含む）、反復回数、スピン、CPU のモデルや数、
  アロケータ、プロセスあたりの候補数が異なる。この場合、秒数を一つの表に合算できない。画像分類の実行の比較もこの比較の
  一つである。論文は一組の計測条件（`setup-threads`、`setup-repeats`、`setup-cpu`）だけを述べるので、別のスレッド数や
  反復回数、別のマシンで測った画像分類の `compare.json` は、論文が述べない条件のまま並べて報告するのではなく、受け付けない。
- overhead の結果どうしで、CPU のモデルや数、デバイス、ファイルシステムが異なる。比較の段階と一致している必要はない。
  overhead の段階は学習デバイスのマシンで実行し、論文では GPU ノードになるからである。
- 差分の間隔が一致しない。あるセクションの候補どうしでロールの元のバイト数が一致しない。セルに必要な行がない。差分の行が
  基準なしでテンソルを符号化した。復号が失敗した。可逆な再開が発散した。`ratio-whole-best-codec` で二つのコーデックが並んだ。

検査を省く選択肢はない。スモーク用の設定 `config/llm/report/run_report/smoke_cpu.json` は両方の最適化手法の
スモーク用の実行を並べている。テストは四つのスモーク段階の出力に対してこれを実行するが、その段階は Hub のモデルと
ダウンロードするテキストの代わりにローカルのものを使う。そのためテストでは実行に使った設定もコミット済みとみなし、
スクリプト自体がそれらの実行を受け付けないことは別のテストで確かめる。

### キーとセル

仕様は `src/jabara_experiments/llm/report_spec.json` にある。このリポジトリの外にある論文の `NUMBERS-NEEDED.md` を、
リードの修正を加えたうえでデータにしたものである。各キーは範囲、単位、書式、定義を持つ。`NUMBERS-NEEDED.md` と意味が
変わったキーは、定義の中で "Amended:" と書いてそのことを示す。仕様のキーに `report_keys.py` の関数がないとき、または関数に
対応するキーがないとき、レポートは始まらない。キーの写しも書く。

- 範囲が `run` のキーは主モデルの AdamW の実行から取る。`<key>-muon` は同じ値を Muon の実行から取ったものである。
- 四つの `vision-*` のキー（`vision-num-checkpoints`、`vision-ratio-whole-best-codec`、`vision-ratio-whole-best`、
  `vision-ratio-whole-zstd`）は、`pooled` のキー `setup-num-checkpoints`、`ratio-whole-best-codec`、`ratio-whole-best`、
  `ratio-whole-zstd` を、同じ関数で画像分類の実行だけについて計算したものである。`numbers.json` の出典は画像分類の
  `compare.json` を挙げる。`pooled` のキーと表がそれを読むことはない。
- 実行が複数のモデルにまたがるときは、範囲が `pooled` と `run` のキーに、モデルごとの `<key>-<model>`
  （と `<key>-muon-<model>`）を加える。そのモデルの実行だけから計算し、`<model>` はモデルの id の最後の部分を小文字に
  したものである。表はすべての実行のすべてのチェックポイントをまとめて数える。
- `load-seconds-*-cold` は `page_cache` が `cold` を含むときに書く。

数値を測るマシンは二つある。比較を実行したマシン（`setup-cpu` が表す）と、overhead の段階を実行したマシン
（`overhead-cpu`、`overhead-device`、`overhead-filesystem` が表す）である。`numbers.json` の `machine` は、そのキーを
どちらのマシンで測ったか（`comparison` か `overhead`）を示し、どのマシンの速さにも左右されないキーでは `null` になる。
スループットのセルはすべて `comparison` である。

次の表は仕様から生成したものである。仕様と食い違うとテストが失敗する。定義は仕様と `numbers.json` に書く英語のままにしている。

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

### 出力のコピー

論文へ: `.tex` ファイルを論文の `generated/` ディレクトリにコピーし、そこで論文のチェッカーを実行する。

```bash
cp data/outputs/llm/report/paper/generated/*.tex <paper>/generated/
python3 <paper>/scripts/check_numbers.py
```

チェッカーは、`numbers.tex` が `main.tex` の引用するキーをちょうど過不足なく定義していることを求める。別のキーを
引用するときは、仕様の `in_paper` を立て、論文の `NUMBERS-NEEDED.md` と `main.tex` にそのキーを同時に加える。
`numbers-extra.tex` は論文からは読まない。

日本語版の論文 `main_ja.tex` は、`numbers.tex` を読む行の直後に `\InputIfFileExists{generated/numbers-ja.tex}{}{}` を置いて
`numbers-ja.tex` を読む。これでその `\jbrset` が論文の四つのキーの英語の値を置き換える（論文は `setup-allocator` を引用しない。`numbers-extra.tex` も読む論文は、その後に `numbers-ja.tex` を読めば `train-cpu` と `overhead-cpu` も日本語になる）。ほかのキーは両方の論文で同じである。非可逆な再開が発散したときに `quant-resume-maxdiff-log` と `quant-resume-maxdiff-linear` が書く英語の
`diverged at step N, ...` と、`ratio-whole-best-codec` と `vision-ratio-whole-best-codec` のコーデック id もそのまま残る。
チェッカーは `numbers.tex` しか読まない。

サイトへ: `web/scripts/publish_report.py` が `site/data/` のレポートのファイルを手を加えずに `web/public/data/` へコピーし、
前回公開した計測のファイルを消す。`web/public/data/manifest.json` には計測のエントリを先に、それぞれ `numbers.json` に
ある実行の `compare.json` のコミットを付けて並べ、合成のレポートを最後に置く。結果のページは各レポートが計測か合成かを
表示する。スクリプトは続けて、公開するすべてのファイルに下に挙げた以外のフィールド、絶対パス、ホスト名、ジョブ id、
メールアドレスがないかを検査し、あれば失敗する。CI では `tests/web/test_site_data.py` が同じ検査をする。

```bash
uv run python web/scripts/publish_report.py data/outputs/llm/report/paper
uv run pytest tests/web
```

サイトのデータで公開されるのは次のものだけである。

- 各 `BenchReport` のファイルを手を加えずに。`environment` のすべてのフィールド（jabara、Python、NumPy、zstandard の
  バージョンと `optional_packages`、OS とカーネルの文字列 `platform`、CPU アーキテクチャ `machine`、`cpu_model`、論理 CPU 数
  `cpu_count`、`load_average_1m`、`threads`、`repeats`、`warmup_passes`、`chunk_size`）と、すべての行（候補、ロール、
  コーデックの id とパラメータ、バイト数、秒数、誤差、フラグ）。結果のページはこれらのフィールドをすべて検証して表示するので、
  `web/` を変えずにどれかを省くことはできない。
- `manifest.json`。ファイルごとに、その名前、題名（モデル名、最適化手法、ステップ、セクション）、注記。注記には実行の
  ディレクトリ名、モデルの Hub の id（ローカルのディレクトリなら名前だけ）、乱数での初期化、最適化手法、ステップ数、
  シード、学習デバイス、CPU のモデル、スレッド数、反復回数、コミット、その実行の `compare.json` の SHA-256 を書く。
  それに加えて、同じコミットを独立したフィールド `commit` に書く。

サイトのファイルには、パスもユーザー名もホスト名も入らない。論文のリポジトリに入る `numbers.json` と `summary.md` は、
すべてのパスを出力ディレクトリからの相対パスで書く。出力ディレクトリからの相対パスにユーザー名やホームディレクトリの
名前が入る結果ディレクトリ（たとえば出力がリポジトリにあり、結果が `/scratch/<user>/` にある場合）は、レポートが受け付けない。
結果と出力は `data/outputs/` のような一つのディレクトリの下に置く。レポートが書くすべてのファイルに、現在のユーザー名、
ホームディレクトリ、ホスト名が含まれないことをテストで確かめる。
