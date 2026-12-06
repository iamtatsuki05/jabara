# 画像実験

[English](README.md) / 日本語

論文では、小規模な画像ネットワークに対する Jabara の評価結果も示す。`train/run_vision_train.py` は torchvision の `resnet18` をモーメンタム付き SGD で学習し、LLM パイプラインと同じ構成でチェックポイントを保存する。比較段階には LLM パイプラインの [`llm/compare/run_compare.py`](../llm/README_JA.md) をそのまま使い、画像用の設定を渡す。言語モデルの実行との違いは次の三点である。どちらの形式の `train.json` も読み込めること、bfloat16 キャストが float32 の重みだけを対象にすること、画像の実行ではチェックポイントごとに `weight_parameters` を記録することである。画像の数値は言語モデルと同じコードで計測する。両段階ともリポジトリのルートで実行する。

| バリアント | デバイス | 内容 |
|---|---|---|
| `smoke_cpu` | CPU | 乱数の 32×32 画像 16 枚、バッチサイズ 4 で 3 ステップ、チェックポイント 3 個。両段階合わせて約 2 分。 |
| `resnet18_cifar10_sgd` | CUDA | 論文の実行。CIFAR-10、300 ステップ、チェックポイント 3 個。研究室クラスタの GPU 1 枚（RTX 3090）で実行する。 |

```bash
uv run python scripts/vision/train/run_vision_train.py config/vision/train/run_vision_train/smoke_cpu.json
uv run python scripts/llm/compare/run_compare.py config/vision/compare/run_compare/smoke_cpu.json
```

論文用の一連の実行は次のとおりである。最初のコマンドが CIFAR-10（163 MB）をダウンロードして検査する。

```bash
uv run python scripts/vision/train/run_vision_train.py config/vision/train/run_vision_train/resnet18_cifar10_sgd.json
uv run python scripts/llm/compare/run_compare.py config/vision/compare/run_compare/resnet18_cifar10_sgd.json
```

比較段階には、LLM の README と同じく `zstd` コマンドラインツールが `PATH` 上に必要である。

言語モデルの各段階を終えた後、論文のレポートはこの画像実行を読み込み、四つの `vision-*` キー（`vision-num-checkpoints`、`vision-ratio-whole-best-codec`、`vision-ratio-whole-best`、`vision-ratio-whole-zstd`）の算出だけに使う。画像分類の実行は、どの表にも `pooled` キーにも含めない。画像の `compare` は言語モデルの `compare` と同じ `threads`・`repeats` で、同じマシンかつ同じコミットから実行する必要がある。レポート段階は最後に実行する（[`llm/README_JA.md`](../llm/README_JA.md#reportrun_reportpy)を参照）。

```bash
uv run python scripts/llm/report/run_report.py config/llm/report/run_report/paper.json
```

## train/run_vision_train.py

`torchvision.models.resnet18(weights=None, num_classes=10)` を FP32 で学習する。オプティマイザには `torch.optim.SGD`（モーメンタム `momentum`、全パラメータに L2 の `weight_decay`）を用い、学習率は一定の `lr` とする。学習率スケジュールを入れないことで、一定の学習率を使う言語モデル実行と同じく、チェックポイント間の全差分を同一条件で測定できる。論文用の設定は `lr` 0.01、モーメンタム 0.9、バッチサイズ 128 である。0.01 は三つの候補を短い確認で比べて選んだ値であり、精度向上のために調整したものではない。論文用の設定を用いて CPU 上で 300 ステップ（シード 0、`--device=cpu`）確認したところ、ステップ 91〜100、191〜200、281〜300 の平均損失は次の結果となった（初期化時の損失は 2.30、すなわち ln 10）。

| `lr` | ステップ 91-100 | ステップ 191-200 | ステップ 281-300 | 最大の損失 |
|---|---|---|---|---|
| 0.01 | 1.60 | 1.34 | 1.24 | 2.53 |
| 0.05 | 1.76 | 1.51 | 1.52 | 3.06 |
| 0.1 | 2.18 | 1.83 | 1.65 | 10.97 |

この確認は 1 シード・0.77 エポックのみの結果であり、0.01 が設定ステップ数の範囲で安定して学習できること（損失が急騰せず低下する一方、0.1 では損失が 11 に達した。原因は未調査）を示すにとどまる。0.01 が最良であることは示さない。`train.json` は全ステップの学習率を `learning_rate` に記録する。損失関数は交差エントロピーで、データ拡張・検証・勾配クリッピングは行わない。

モデルには一か所だけ変更を加え、`AdaptiveAvgPool2d((1, 1))` を `AvgPool2d(1)` に置き換えている。32×32 の入力では layer 4 の出力が 1×1 となるため、どちらも恒等写像になり、`state_dict` も出力も一致する（テストが出力をビット単位で比較する）。PyTorch は決定的アルゴリズムを有効にすると CUDA 上の `AdaptiveAvgPool2d` の逆伝播を拒否するため、この置き換えが必要になる。

`saves` 個の等間隔なステップで、LLM 段階と同じ保存コードにより `<out_dir>/step-NNNNNN/model.safetensors` と `<out_dir>/step-NNNNNN/optimizer.pt` を書き出し、最後に `<out_dir>/train.json` を書く。`jabara compress <out_dir>/step-NNNNNN` と `jabara bench` は、これらを他のチェックポイントと同様に読み込める。

### 役割

`jabara ls` の一覧は、公式 ImageNet サンプル（[`integrations/pytorch_imagenet`](../integrations/pytorch_imagenet/README_JA.md)）から `best_acc1` を除いた構成と一致する。`resnet18` のチェックポイントに含まれる各テンソルの役割は次のとおりである。

| テンソル | ファイル | 個数 | dtype | 役割 |
|---|---|---|---|---|
| 畳み込みと全結合の重み、BatchNorm の `weight` と `bias` | `model.safetensors` | 62 | float32 | `weight` |
| BatchNorm の `running_mean` と `running_var` | `model.safetensors` | 40 | float32 | `weight` |
| BatchNorm の `num_batches_tracked` | `model.safetensors` | 20 | int64 | `weight` |
| 各パラメータの `momentum_buffer` | `optimizer.pt` | 62 | float32 | `momentum` |
| それ以外（`other`） | | 0 | | |

ResNet チェックポイントの役割 `weight` には三種類のテンソルが入る。学習される 62 個のパラメータ（11,181,642 要素、44,726,568 バイト）、BatchNorm の移動統計 40 テンソル（38,400 バイト）、ステップカウンタ 20 テンソル（160 バイト）で、合計 44,765,128 バイトである。非可逆セクション（`quant8` と `bf16_cast`）の `weight` 行はこれら全体の最大誤差を報告するため、画像実行の `weight` 最大誤差には移動統計が含まれる。移動統計は勾配で更新されず、多くのパラメータより値が大きい。`smoke_cpu` のステップ 3 では、`quant8-linear/1` の行が 0.0616（パラメータだけでは 0.0078）、`bf16_cast` が 0.1168（パラメータだけでは 0.0068）となる。学習パラメータだけの誤差を確認するには、比較段階の節で説明する `compare.json` 内の `weight_parameters` を読む。

`model.safetensors` の内容はすべてモデルの `state_dict` であり、読み込み時に元のモデルを再現するために必要となるため、Jabara は safetensors ファイル内の全テンソルに `weight` を割り当てる。移動統計は勾配で学習されないが、読み込み処理がビット単位で同一に復元すべき浮動小数点テンソルである。`num_batches_tracked` はステップ数を記録するカウンタ（テストで確認）で、44.8 MB のモデルファイルのうち 160 バイトを占める。浮動小数点ではないため、比較段階の全候補が `zstd/1` で符号化し（8 バイトが 17 バイトになる）、全候補の `weight` 行に 180 バイトが加算される。比較段階の bfloat16 キャストは float32 の重みだけを対象とし、`compare.json` の `dtypes` は `weight` に `float32` と `int64` を記録する。モーメンタムバッファの役割 `momentum` は `OptimizerSchema` が付与する。SGD にはステップカウンタがないため、役割 `step` は存在しない。これらの役割は `test_checkpoint_tensors_have_the_documented_roles` で検証している。

### データ

データセットには CIFAR-10（訓練画像 50,000 枚、32×32、10 クラス。Krizhevsky, "Learning Multiple Layers of Features from Tiny Images", 2009）の Python 版アーカイブを使う。URL は `https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz`、SHA-256 は `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce` である。データセットのページにライセンスの明記はなく、技術報告の引用を求めている。データファイルはリポジトリにコミットしない。アーカイブが未取得の場合、`run_vision_train.py` は `data/raw/cifar10/` にダウンロードし、torchvision の MD5 検査に先立って設定の `data.sha256` で SHA-256 を検査したうえで、`torchvision.datasets.CIFAR10` に展開と読み込みを任せる。検査に通らないファイルは削除する。`train.json` にはアーカイブの SHA-256 と、学習に使った画像・ラベルのバイト列の SHA-256 を記録する。`smoke_cpu` の設定ではシードから合成画像を生成する（`data.kind` は `synthetic`）。

各ステップは `(seed, step)` をシードにした乱数生成器から `batch_size` 枚を重複なく抽出するため、あるステップのバッチは先行ステップに依存しない。画像は [0, 1] にスケーリングし、コード中の定数で定義した一般的な CIFAR-10 のチャネル平均と標準偏差で正規化する。データローダのワーカは使わず、データ拡張も行わない。

### 再現性

- CPU: 同じ設定で 2 回実行すると、損失もチェックポイントファイルも完全に一致する。`test_training_on_cpu_is_reproducible` がこれを検証する。
- CUDA: LLM 段階と同じスイッチ（`torch.use_deterministic_algorithms`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`cudnn.benchmark = False`、`cudnn.deterministic = True`、FP32 行列積精度 `highest`）に加え、`torch.backends.cudnn.conv.fp32_precision = "ieee"` を設定する。RTX 3090 では cuDNN の FP32 畳み込みが既定で TF32 になり、`highest` ではこの既定が変わらないため、そのままでは FP32 での実行にならない。`train.json` は `cudnn_conv_fp32_precision` と `expected_bit_reproducible` を記録する。同一の GPU モデル、ドライバ、ライブラリバージョンであればファイルが一致すると見込んでいるが、GPU 実機での検証はまだ行っていない。論文用の設定は CUDA で起動しておらず、執筆時に GPU を利用できなかった。論文の数値を確定する前に、決定性とエラーなく進むことの両方をクラスタ上で確認すること。GPU ノード（たとえば `srun --gres=gpu:1` の環境）で次のコマンドを実行すると、論文用の設定を新しい出力ディレクトリに 10 ステップずつ 2 回実行し、損失とチェックポイントの SHA-256 が一致すれば `identical` を表示する（決定的アルゴリズムのもとで PyTorch が演算を拒否した場合など、最初のエラーで停止する）。

```bash
for r in a b; do uv run python scripts/vision/train/run_vision_train.py config/vision/train/run_vision_train/resnet18_cifar10_sgd.json --steps=10 --saves=1 --out_dir=data/outputs/vision/cuda_check/$r || exit 1; done && uv run python -c "import json; r = [json.load(open(f'data/outputs/vision/cuda_check/{x}/train.json')) for x in 'ab']; f = lambda d: (d['loss'], [c['files'] for c in d['checkpoints']]); print('identical' if f(r[0]) == f(r[1]) else 'DIFFERENT', r[0]['loss'][:3])"
```

実行の省略と再実行前の `train.json` 削除は [`scripts/README_JA.md`](../README_JA.md) の規則に従う。`run_key` には torchvision のバージョンも含まれる。

`train.json` は `config`、`expected_bit_reproducible`、`environment`、`run_key`、`torchvision_version`、`cudnn_conv_fp32_precision`、`data`、`parameters`（11,181,642 要素）、`loss` と `learning_rate`（ステップごとに 1 件。損失はそのステップの更新前の値）、`checkpoints`（各ファイルのサイズと SHA-256）を記録する。

## 比較段階

画像専用の比較スクリプトは置かず、[LLM の比較段階](../llm/README_JA.md)を共用する。このスクリプトはどちらの形式の `train.json` も読み込み、`config/vision/compare/run_compare/` の設定は LLM 用とパスだけが異なる。各セクション、`archive_checks`、`bf16_cast`、`tar_zstd`、`dtypes` の意味は LLM の README と同じで、役割は `weight` と `momentum` になる。画像実行では各チェックポイントに `weight_parameters` を追加する。これは `quant8-linear/1`・`quant8-log/1`（`quant8`）の `weight` 行と bfloat16 キャスト（`bf16_cast`）の `max_abs_err` を、学習される 62 個のパラメータだけについて計算した値である（`tensors` と `elements` も記録する）。算出には量子化器を指定した `jabara.bench.compare` と `bf16_cast` の同じコードを使う。言語モデルの `compare.json` にこのフィールドはない。共有コード側の変更として、bfloat16 キャストの対象を全 `weight` テンソルから float32 の重みだけに絞った。

`tar | zstd` のベースラインは、`model.safetensors` と `optimizer.pt` の更新時刻・所有者・グループを 0 に揃えて tar にまとめ、`zstd` コマンドでレベル 3 と 19、`-T<threads>` を指定して圧縮したものである。チェックポイントのバイト列が同じであれば、圧縮後のサイズも常に一致する。
