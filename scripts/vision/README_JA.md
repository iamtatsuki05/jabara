# 画像実験

[English](README.md) / 日本語

論文では、Jabara を小さな画像ネットワークにも使って見せる。`train/run_vision_train.py` は torchvision の `resnet18` を SGD とモーメンタムで学習し、LLM パイプラインと同じ配置でチェックポイントを保存する。比較段階は LLM パイプラインのもの（[`llm/compare/run_compare.py`](../llm/README_JA.md)）に画像用の設定を渡して実行する。言語モデルの実行との違いは三つで、どちらの `train.json` も読むこと、bfloat16 キャストが float32 の重みだけを対象にすること、画像の実行ではチェックポイントごとに `weight_parameters` を持つことである。画像の数値は言語モデルの数値と同じコードで測る。どちらもリポジトリのルートで実行する。

| バリアント | デバイス | 内容 |
|---|---|---|
| `smoke_cpu` | CPU | 乱数の 32×32 画像 16 枚、バッチ 4 で 3 ステップ、チェックポイント 3 個。二つの段階で約 2 分 |
| `resnet18_cifar10_sgd` | CUDA | 論文の実行。CIFAR-10、300 ステップ、チェックポイント 3 個。研究室クラスタの GPU 1 枚（RTX 3090）で行う |

```bash
uv run python scripts/vision/train/run_vision_train.py config/vision/train/run_vision_train/smoke_cpu.json
uv run python scripts/llm/compare/run_compare.py config/vision/compare/run_compare/smoke_cpu.json
```

論文の実行（最初のコマンドが CIFAR-10（163 MB）をダウンロードして検査する）:

```bash
uv run python scripts/vision/train/run_vision_train.py config/vision/train/run_vision_train/resnet18_cifar10_sgd.json
uv run python scripts/llm/compare/run_compare.py config/vision/compare/run_compare/resnet18_cifar10_sgd.json
```

比較段階には、LLM の README にあるとおり `zstd` コマンドラインツールが `PATH` に必要である。

論文のレポートは、言語モデルの実行の各段階を終えた後でこの実行を読み、四つの `vision-*` のキー（`vision-num-checkpoints`、
`vision-ratio-whole-best-codec`、`vision-ratio-whole-best`、`vision-ratio-whole-zstd`）にだけ使う。画像分類の実行は、どの表にも
`pooled` のキーにも入らない。その `compare` は、言語モデルの `compare` と同じ `threads` と `repeats` で、同じマシンで、
同じコミットから実行する必要がある。レポートの段階は最後に実行する
（[`llm/README_JA.md`](../llm/README_JA.md#reportrun_reportpy)を参照）。

```bash
uv run python scripts/llm/report/run_report.py config/llm/report/run_report/paper.json
```

## train/run_vision_train.py

`torchvision.models.resnet18(weights=None, num_classes=10)` を FP32 で学習する。オプティマイザは `torch.optim.SGD`（モーメンタムは `momentum`、全パラメータに L2 の `weight_decay`）、学習率は一定の `lr` である。スケジュールはないので、チェックポイント間のすべての差分を同じ条件で測れる。言語モデルの実行も一定の学習率を使う。論文用の設定は `lr` 0.01、モーメンタム 0.9、バッチサイズ 128 である。0.01 は 3 つの学習率を短い確認で比べて選んだもので、精度のために調整した値ではない。論文用の設定で CPU 上の確認（300 ステップ、seed 0、`--device=cpu`）を 3 つの学習率で行い、ステップ 91〜100、191〜200、281〜300 の平均損失は次のとおりだった（初期化時の損失は 2.30、すなわち ln 10）。

| `lr` | ステップ 91-100 | ステップ 191-200 | ステップ 281-300 | 最大の損失 |
|---|---|---|---|---|
| 0.01 | 1.60 | 1.34 | 1.24 | 2.53 |
| 0.05 | 1.76 | 1.51 | 1.52 | 3.06 |
| 0.1 | 2.18 | 1.83 | 1.65 | 10.97 |

この確認は 1 つの seed、0.77 エポックなので、示すのは 0.01 が設定したステップ数の間安定して学習できること（損失はスパイクなく下がる。0.1 は損失が 11 に達する。原因は調べていない）だけである。0.01 が最良だとは示さない。`train.json` は全ステップの学習率を `learning_rate` に記録する。損失はクロスエントロピーである。データ拡張、検証、勾配クリッピングはない。モデルへの変更は一つだけで、`AdaptiveAvgPool2d((1, 1))` を `AvgPool2d(1)` にしている。32×32 の入力では layer 4 の出力が 1×1 になるので、どちらも恒等写像であり、`state_dict` も出力も変わらない（テストが出力をビット単位で比べる）。PyTorch は決定的アルゴリズムを有効にすると、CUDA 上の `AdaptiveAvgPool2d` の逆伝播を拒否する。

`saves` 個の等間隔のステップで `<out_dir>/step-NNNNNN/model.safetensors` と `<out_dir>/step-NNNNNN/optimizer.pt` を LLM 段階と同じコードで書き、最後に `<out_dir>/train.json` を書く。`jabara compress <out_dir>/step-NNNNNN` や `jabara bench` は、これを他のチェックポイントと同じように読む。

### ロール

公式 ImageNet 例（[`integrations/pytorch_imagenet`](../integrations/pytorch_imagenet/README_JA.md)）の `jabara ls` と同じ一覧から、`best_acc1` を除いたものになる。`resnet18` のチェックポイントのテンソルの種類ごとのロールは次のとおり。

| テンソル | ファイル | 個数 | dtype | ロール |
|---|---|---|---|---|
| 畳み込みと全結合の重み、BatchNorm の `weight` と `bias` | `model.safetensors` | 62 | float32 | `weight` |
| BatchNorm の `running_mean` と `running_var` | `model.safetensors` | 40 | float32 | `weight` |
| BatchNorm の `num_batches_tracked` | `model.safetensors` | 20 | int64 | `weight` |
| 各パラメータの `momentum_buffer` | `optimizer.pt` | 62 | float32 | `momentum` |
| それ以外（`other`） | | 0 | | |

そのため ResNet のチェックポイントの `weight` ロールは三種類のテンソルを含む。学習される 62 個のパラメータ（11,181,642 要素、44,726,568 バイト）、BatchNorm の running statistics（40 テンソル、38,400 バイト）、ステップカウンタ（20 テンソル、160 バイト）で、合計 44,765,128 バイトである。非可逆のセクション（`quant8` と `bf16_cast`）の `weight` 行の誤差はこれらすべてについての値なので、視覚モデルの実行では `weight` の最大誤差に running statistics が含まれる。running statistics は勾配では学習されず、多くのパラメータより値が大きい（`smoke_cpu` のステップ 3 で、`quant8-linear/1` の行は 0.0616、パラメータだけでは 0.0078 であり、`bf16_cast` は 0.1168 に対して 0.0068 である）。学習されるパラメータだけの誤差は、`compare.json` の各チェックポイントの `weight_parameters` を読む（比較段階の節で説明する）。

理由: `model.safetensors` の中身はすべてモデルの `state_dict` で、読み込んで同じモデルに戻すのに必要であり、Jabara は safetensors ファイルのテンソルをすべて `weight` と呼ぶ。移動統計は勾配で学習されないが、パラメータと同様にビット単位で復元すべき float テンソルである。`num_batches_tracked` はカウンタで（ステップ数と一致し、テストが確かめる）、モデルファイル 44.8 MB のうち 160 バイトである。float ではないので、比較段階の全候補が `zstd/1` で符号化する（8 バイトが 17 バイトになる）。そのため全候補の `weight` の行に 180 バイトが加わる。比較段階の bfloat16 キャストは float32 の重みだけが対象で、`compare.json` の `dtypes` は `weight` を `float32` と `int64` と記録する。モーメンタムバッファのロール `momentum` は `OptimizerSchema` が付ける。SGD はステップ数を持たないので `step` ロールはない。ロールはテスト `test_checkpoint_tensors_have_the_documented_roles` が確かめる。

### データ

CIFAR-10（訓練画像 50000 枚、32×32、10 クラス。Krizhevsky, "Learning Multiple Layers of Features from Tiny Images", 2009）の python 版: `https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz`、SHA-256 は `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`。データセットのページにライセンスの記載はなく、技術報告の引用を求めている。リポジトリにデータはコミットしない。`run_vision_train.py` は、アーカイブが無ければ `data/raw/cifar10/` にダウンロードし、設定の `data.sha256` と SHA-256 を照合してから（torchvision の MD5 検査の代わりではなく、その前に）`torchvision.datasets.CIFAR10` に展開と読み込みをさせる。検査に通らないダウンロードは削除する。`train.json` はアーカイブの SHA-256 と、実行が学習に使った画像とラベルのバイト列の SHA-256 を記録する。`smoke_cpu` の設定は画像をシードから生成する（`data.kind` が `synthetic`）。

各ステップは、`(seed, step)` をシードとする乱数生成器から `batch_size` 枚を重複なく取り出すので、あるステップのバッチはそれ以前のステップに依存しない。画像は [0, 1] に直し、CIFAR-10 で一般的なチャネルごとの平均と標準偏差（コード中の定数）で正規化する。データローダのワーカーは使わず、データ拡張もしない。

### 再現性

- CPU: 同じ設定の 2 回の実行は、同一の損失と同一のチェックポイントファイルを書く。テストが確かめる（`test_training_on_cpu_is_reproducible`）。
- CUDA: LLM 段階と同じスイッチ（`torch.use_deterministic_algorithms`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`cudnn.benchmark = False`、`cudnn.deterministic = True`、FP32 の行列積精度 `highest`）に加えて、`torch.backends.cudnn.conv.fp32_precision = "ieee"` を設定する。RTX 3090 では cuDNN の FP32 畳み込みの既定が TF32 で、`highest` はこれに効かない。そのままでは FP32 の実行にならない。`train.json` は `cudnn_conv_fp32_precision` と `expected_bit_reproducible` を記録する。同じ GPU モデル、ドライバ、ライブラリのバージョンなら、同一のファイルになると期待する。この期待も、これらのスイッチのもとで最初のステップを通ることも、GPU ではまだ確かめていない。論文の設定を CUDA で起動しておらず、執筆時に GPU は使えなかった。論文の数値がこれらに依存する前に、クラスタで確かめること。GPU ノード（たとえば `srun --gres=gpu:1` の中）で次の 1 コマンドを実行すると、論文用の設定を新しい出力先で 10 ステップずつ 2 回起動し、2 回の損失とチェックポイントの SHA-256 が同じなら `identical` を表示する（最初のエラーで止まる。たとえば決定的アルゴリズムのもとで PyTorch が演算を拒否した場合である）。

```bash
for r in a b; do uv run python scripts/vision/train/run_vision_train.py config/vision/train/run_vision_train/resnet18_cifar10_sgd.json --steps=10 --saves=1 --out_dir=data/outputs/vision/cuda_check/$r || exit 1; done && uv run python -c "import json; r = [json.load(open(f'data/outputs/vision/cuda_check/{x}/train.json')) for x in 'ab']; f = lambda d: (d['loss'], [c['files'] for c in d['checkpoints']]); print('identical' if f(r[0]) == f(r[1]) else 'DIFFERENT', r[0]['loss'][:3])"
```

実行のスキップと、再実行前の `train.json` の削除は [`scripts/README_JA.md`](../README_JA.md) の規則に従う。run key には torchvision のバージョンも含まれる。

`train.json` の中身は、`config`、`expected_bit_reproducible`、`environment`、`run_key`、`torchvision_version`、`cudnn_conv_fp32_precision`、`data`、`parameters`（11,181,642 要素）、`loss` と `learning_rate`（ステップごとに 1 件。損失はそのステップの更新前）、`checkpoints`（各ファイルのサイズと SHA-256）である。

## 比較段階

画像用の比較スクリプトはない。[LLM の比較段階](../llm/README_JA.md)そのものを使う。どちらの `train.json` も読み、`config/vision/compare/run_compare/` の設定は LLM のものとパスだけが違う。セクション、`archive_checks`、`bf16_cast`、`tar_zstd`、`dtypes` の意味は LLM の README のとおりで、ロールは `weight` と `momentum` である。視覚モデルの実行では、各チェックポイントにフィールドを一つ加える。`weight_parameters` は、`quant8-linear/1` と `quant8-log/1`（`quant8`）の `weight` 行と bfloat16 キャスト（`bf16_cast`）の `max_abs_err` を、学習される 62 個のパラメータだけについて求めた値である（`tensors`、`elements` も持つ）。同じコード（量子化器を指定した `jabara.bench.compare` と `bf16_cast`）を、それらのテンソルだけに適用している。言語モデルの `compare.json` にこのフィールドはない。共有コードへのもう一つの変更として、bfloat16 キャストの対象を、`weight` のテンソルすべてから float32 の重みに改めた。

`tar | zstd` のベースラインは、`model.safetensors` と `optimizer.pt` を更新時刻・所有者・グループを 0 に正規化して tar にまとめ、`zstd` コマンドでレベル 3 と 19、`-T<threads>` を付けて圧縮したものである。チェックポイントのバイト列が同じなら、何度実行しても同じサイズになる。
