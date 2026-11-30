# 素の PyTorch による ImageNet 学習

[English](README.md) / 日本語

[`main.py`](main.py) は、PyTorch 公式の ImageNet 学習サンプル（ResNet などの `torchvision` モデル、モーメンタム付き SGD、`StepLR`）に、Jabara の行を[囲みのブロック](../README_JA.md)として加えたものである。`--jabara` を付けると、エポックごとに保存するチェックポイントが Jabara アーカイブになり、`--resume` もアーカイブを読み出す。学習ループを包むフレームワークがないので、素の PyTorch の学習ループに必要なものがブロックからわかる。

## 複製元

- リポジトリ: [pytorch/examples](https://github.com/pytorch/examples)
- パス: `imagenet/main.py`
- コミット: [`42068585f7da9a2f8656f793d21c30ee6806c6b9`](https://github.com/pytorch/examples/blob/42068585f7da9a2f8656f793d21c30ee6806c6b9/imagenet/main.py)（2025-07-07）。2026-11-28 の時点で、このファイルを変更した最新のコミットである。リポジトリにリリースタグはないため、`upstream.json` にはコミットだけを記録した。
- 複製元ファイルの SHA-256: `f67ca2cd730bf91afe0504694abf07b88cbd03ac8c8a0426023620d29175c158`
- ライセンス: BSD 3-Clause、著作権表示は 2017 Pytorch contributors。[`LICENSE`](LICENSE) は、そのコミットのリポジトリ直下の `LICENSE` である。複製元ファイルにはライセンスヘッダがないため、`main.py` の最初のブロックに著作権表示を置いた。[`../THIRD_PARTY.md`](../THIRD_PARTY.md) も参照。

## Jabara ブロック

1. 1 行目: 著作権表示と、この複製が改変されていることの注記。
2. 27 行目: `import jabara.torch` と `CheckpointSchema`。`CheckpointSchema` は `OptimizerSchema` の 4 行のサブクラスで、`state_dict` 配下のテンソルに、`other` ではなく役割 `weight` を与える。
3. 95 行目: `--jabara` オプションとモジュール変数 `use_jabara`。複製元は `save_checkpoint` に `args` を渡さないので、`save_checkpoint` はこの変数を読む。
4. 126 行目: `--jabara` のとき、`parser.error` で分散学習を学習の前に拒否する（「拒否するもの」を参照）。このブロックは `use_jabara` も設定する。
5. 238 行目: `--jabara` のとき、`--resume` のアーカイブを `jabara.torch.load_state` で読み出す。複製元の行 `if args.gpu is None:` を `if args.jabara: ... elif args.gpu is None:` に置き換える。
6. 461 行目: `--jabara` のとき、`save_checkpoint` は `torch.save` の代わりに `jabara.torch.save_state` で `<filename>.jbr` を書き、ベストモデルとしてそれを `model_best.pth.tar.jbr` に複製して、関数を抜ける。

## 実行

リポジトリのルートで、`uv sync --group integrations` のあとに実行する。`DIR` は ImageNet 形式のフォルダ（`DIR/train/<class>/*.JPEG` と `DIR/val/<class>/*.JPEG`）である。スクリプトはチェックポイントをカレントディレクトリに書くので、実行ごとにディレクトリを分ける。`--no-accel` で CPU に固定し、`-b 8 -j 0` で小さく動かす。

Jabara なし:

```bash
ROOT=$(pwd)
mkdir -p data/outputs/integrations/pytorch_imagenet/plain
cd data/outputs/integrations/pytorch_imagenet/plain
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_imagenet/main.py" DIR \
	-a resnet18 --epochs 2 -b 8 -j 0 --no-accel --seed 0
```

Jabara あり: `--jabara` を足す。

```bash
ROOT=$(pwd)
mkdir -p data/outputs/integrations/pytorch_imagenet/jabara
cd data/outputs/integrations/pytorch_imagenet/jabara
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_imagenet/main.py" DIR \
	-a resnet18 --epochs 2 -b 8 -j 0 --no-accel --seed 0 --jabara
```

再開するには、エポック 2 のアーカイブがある Jabara の実行のディレクトリで次を実行する。`--epochs` は合計なので、`--epochs 3` ならもう 1 エポック学習する。

```bash
cd "$ROOT/data/outputs/integrations/pytorch_imagenet/jabara"
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_imagenet/main.py" DIR \
	-a resnet18 --epochs 3 -b 8 -j 0 --no-accel --seed 0 --jabara --resume checkpoint.pth.tar.jbr
```

ログには `=> loaded checkpoint 'checkpoint.pth.tar.jbr' (epoch 2)` に続いて `Epoch: [2]` が出る。`--epochs 2` のままなら、チェックポイントを読み込むだけで何も学習しない。

アーカイブから再開するときは、必ず `--jabara` を付ける。付けないと、`torch.load` がファイルを受け付けない。

`uv run jabara ls checkpoint.pth.tar.jbr` は、チェックポイントのテンソルを役割、コーデック、サイズつきで一覧する。

## 出力

| `--jabara` なし | `--jabara` あり |
| --- | --- |
| `checkpoint.pth.tar` | `checkpoint.pth.tar.jbr` |
| `model_best.pth.tar` | `model_best.pth.tar.jbr` |

Jabara の実行では `.tar` のファイルは残らない。どちらのファイルにも同じ辞書（`epoch`、`arch`、`state_dict`、`best_acc1`、`optimizer`、`scheduler`）が入る。

`save_state` はこの辞書を pickle なしで保存し、どの値も等しい値、同じ型で戻る。`best_acc1` も dtype とビットを保つ。モデルの `OrderedDict` は、`mnasnet*` のモデルが必須とする `_metadata` 属性も保つので、復元したチェックポイントは `torch.load` が返すものと等しい。テストは `resnet18` と `mnasnet0_5` を再開する。

`resnet18` では、`jabara ls` が示す役割は次のとおりである。`state_dict` 配下の 122 個のテンソル（重み、`BatchNorm` のバッファ、`num_batches_tracked`）は `weight`、`optimizer/state/<n>/momentum_buffer` の 62 個のモーメンタムバッファは `momentum`、`best_acc1` は `other` になる。

`--gpu` を指定して再開すると、`load_state` はすべてのテンソルを `<device type>:<gpu>` に載せる。これは複製元が `torch.load` に渡す `loc` と同じである。`--gpu` がないとき、複製元の `torch.load` は各テンソルを保存時のデバイスに戻す。アーカイブはデバイスを記録しないので、`load_state` は学習に使うデバイスに載せる。

## 拒否するもの

`--jabara` を、1 を超える `--world-size` または `--multiprocessing-distributed` と一緒に使うと、学習の前に止まる。

```text
main.py: error: --jabara does not support distributed training (--world-size above 1 or --multiprocessing-distributed); run a single process, or run without --jabara
```

分散学習では、複製元は複数のプロセスに同じ `checkpoint.pth.tar` を書かせ、ラップしたモデルの `state_dict` のキーは `module.` で始まる。この経路を試すテストがないので、この複製は Jabara つきでは拒否する。1 プロセスで複数の GPU を使う場合（`DataParallel`）は拒否しない。`tests/integrations/test_pytorch_imagenet.py` が、CPU 上の `DataParallel` モデルで `module.` つきのキーが `save_state` と `load_state` を往復できることを確かめている。スクリプト自体を複数の GPU で実行してはいない。

## 決定性

`--seed` を付けると、同じマシンでの 2 回の実行は、Jabara なしでも Jabara ありでも同じチェックポイントで終わり、テストがそれを確かめる。複製元は乱数の状態をチェックポイントに入れないので、再開した実行はもう一度シードを設定し、エポック 1 のシャッフル、ランダムクロップ、反転を繰り返す。そのため、Jabara の有無にかかわらず、止まらずに続けた実行とは一致しない。テストは Jabara のチェックポイントからの再開が、同じエポックの通常のチェックポイントからの再開と同じ結果になることを確かめる。

## テスト

`tests/integrations/test_pytorch_imagenet.py` は、複製元の `--dummy` オプションで `resnet18` を CPU 上で実行する。`--dummy` は `FakeData(1281167, (3, 224, 224), 1000)` で学習し、短くできない。そのためテストは `tests/integrations/run_imagenet_small.py` 経由でスクリプトを起動する。このランナは `torchvision.datasets.FakeData` を、学習画像 16 枚、検証画像 8 枚、64×64 ピクセルの同じクラスに差し替えてから、`main.py` を `__main__` として無変更で実行する。
