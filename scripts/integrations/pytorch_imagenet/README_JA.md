# 素の PyTorch による ImageNet 学習

[English](README.md) / 日本語

[`main.py`](main.py) は、PyTorch 公式の ImageNet 学習サンプル（ResNet などの `torchvision` モデル、モーメンタム付き SGD、`StepLR`）に、Jabara の行を囲みのブロックとして加えたものである。`--jabara` を付けると、エポックごとに保存するチェックポイントが Jabara アーカイブになり、`--resume` もアーカイブを読む。`--jabara` を付けなければ、スクリプトは複製元と同じように動く。このサンプルには学習ループを包むフレームワークがないため、ブロックを読めば、素の PyTorch の学習ループに必要な Jabara の行がわかる。

## 複製元

- リポジトリ: [pytorch/examples](https://github.com/pytorch/examples)
- パス: `imagenet/main.py`
- コミット: [`42068585f7da9a2f8656f793d21c30ee6806c6b9`](https://github.com/pytorch/examples/blob/42068585f7da9a2f8656f793d21c30ee6806c6b9/imagenet/main.py)。2025-07-07 のコミットで、このファイルを変更した最新のコミットである（2026-11-28 に確認）。リポジトリにリリースタグはないため、`upstream.json` にはコミットだけを記録した。
- 複製元ファイルの SHA-256: `f67ca2cd730bf91afe0504694abf07b88cbd03ac8c8a0426023620d29175c158`
- ライセンス: BSD 3-Clause、著作権表示は 2017 Pytorch contributors。全文は [`LICENSE`](LICENSE) にあり、そのコミットのリポジトリ直下の `LICENSE` を複製した。複製元ファイルにはライセンスヘッダがないため、`main.py` の最初のブロックに著作権表示を置いた。[`../THIRD_PARTY.md`](../THIRD_PARTY.md) も参照。

## Jabara ブロック

1. 1 行目: 著作権表示と、この複製が改変されていることの注記。
2. 27 行目: `import jabara.torch` と `CheckpointSchema`。`CheckpointSchema` は `OptimizerSchema` の 4 行のサブクラスで、`state_dict` 配下のテンソルにロール `weight` を与える。`OptimizerSchema` だけでは、これらは `other` になる。
3. 95 行目: `--jabara` オプションと、`save_checkpoint` が読むモジュール変数 `use_jabara`。複製元の `save_checkpoint` は `args` を受け取らない。
4. 126 行目: `--jabara` のとき、`parser.error` で分散学習を学習の前に拒否する（下の「拒否するもの」を参照）。このブロックは `use_jabara` も設定する。
5. 238 行目: `--jabara` のとき、`--resume` のファイルを `jabara.torch.load_state` で読む。複製元の行 `if args.gpu is None:` を `if args.jabara: ... elif args.gpu is None:` に置き換え、元の行は `# upstream: ` コメントとして残してある。
6. 461 行目: `--jabara` のとき、`save_checkpoint` は `torch.save` の代わりに `jabara.torch.save_state` で `<filename>.jbr` を書き、ベストモデルとしてそのアーカイブを `model_best.pth.tar.jbr` に複製して、関数を抜ける。関数のそれ以外の行は複製元のままである。

`uv run python scripts/integrations/check_upstream.py` は、同じ一覧をファイルから表示する。

## 実行

リポジトリのルートで、`uv sync --group integrations` のあとに実行する。`DIR` は ImageNet 形式のフォルダ（`DIR/train/<クラス>/*.JPEG` と `DIR/val/<クラス>/*.JPEG`）である。スクリプトは複製元と同じくチェックポイントをカレントディレクトリに書くので、実行ごとにディレクトリを分ける。`--no-accel` で CPU に固定し、`-b 8 -j 0` で小さく動かす。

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

再開するには、上の Jabara の実行のディレクトリ（エポック 2 のアーカイブがある）で次を実行する。`--epochs` は合計なので、`--epochs 3` ならもう 1 エポック学習する。

```bash
cd "$ROOT/data/outputs/integrations/pytorch_imagenet/jabara"
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_imagenet/main.py" DIR \
	-a resnet18 --epochs 3 -b 8 -j 0 --no-accel --seed 0 --jabara --resume checkpoint.pth.tar.jbr
```

ログには `=> loaded checkpoint 'checkpoint.pth.tar.jbr' (epoch 2)` に続いて `Epoch: [2]` が出る。`--epochs 2` のままだと、チェックポイントを読んだだけで何も学習しない。

アーカイブから再開するときは、必ず `--jabara` を付ける。付けないと、`torch.load` がファイルを受け付けない。

チェックポイントのテンソルをロール、コーデック、サイズつきで一覧するには、`uv run jabara ls checkpoint.pth.tar.jbr` を実行する。

## 出力

| `--jabara` なし | `--jabara` あり |
| --- | --- |
| `checkpoint.pth.tar` | `checkpoint.pth.tar.jbr` |
| `model_best.pth.tar` | `model_best.pth.tar.jbr` |

Jabara の実行では、`.tar` のファイルは残らない。どちらのファイルにも、同じ辞書（`epoch`、`arch`、`state_dict`、`best_acc1`、`optimizer`、`scheduler`）が入る。

`save_state` は、この辞書の値をすべて pickle なしで保存する。`int`、`str`、`float` の値、オプティマイザとスケジューラの状態に含まれる入れ子の `dict` と `list`、モデルの `OrderedDict` は、等しい値、同じ型で戻る。`best_acc1` は 0 次元のテンソルで、dtype もビットも保って戻る。モデルの `OrderedDict` は `_metadata` 属性も保つので、復元したチェックポイントは `torch.load` が返すものと等しく、`_metadata` を必須とする `mnasnet*` でも `load_state_dict` が通る。テストは `resnet18` と `mnasnet0_5` を再開する。

`resnet18` の場合、`jabara ls` が示すロールは次のとおりである。`state_dict` 配下の 122 個のテンソル（重み、`BatchNorm` のバッファ、`num_batches_tracked`）は `weight`、`optimizer/state/<n>/momentum_buffer` の 62 個のモーメンタムバッファは `momentum`、`best_acc1` は `other` になる。

再開時、`--jabara` のテンソルの配置先は複製元と同じである。`--gpu` を指定したときは、複製元が `torch.load` に渡す `loc`、つまり `<デバイスの種類>:<gpu>` に載せる。`--gpu` がないとき、`torch.load` は各テンソルを保存時のデバイスに戻すが、アーカイブはデバイスを記録しないため、`load_state` は学習に使うデバイスに載せる。

## 拒否するもの

`--jabara` を `--world-size` が 1 を超える指定、または `--multiprocessing-distributed` と一緒に使うと、学習の前に止まる。

```text
main.py: error: --jabara does not support distributed training (--world-size above 1 or --multiprocessing-distributed); run a single process, or run without --jabara
```

複製元では、複数ノードの実行なら全プロセスが、そうでなければ各ノードの先頭のプロセスが、同じ `checkpoint.pth.tar` を書く。さらに、ラップしたモデルの `state_dict` のキーは `module.` で始まる。この経路を Jabara つきで提供しないのは、ここにそれを試すテストがないからである。1 プロセスで複数の GPU を使う場合（`DataParallel`）は拒否しない。`module.` つきのキーは `save_state` と `load_state` を往復でき、`tests/integrations/test_pytorch_imagenet.py` が CPU 上の `DataParallel` モデルで確かめている。スクリプト自体を複数の GPU で実行してはいない。

## 決定性

`--seed` を付けると、同じマシンでの 2 回の実行は、素でも Jabara でも同じチェックポイントで終わり、テストがそれを確かめる。チェックポイントから再開した実行は、Jabara の有無にかかわらず、止まらずに続けた実行とは一致しない。複製元は乱数の状態をチェックポイントに入れないので、再開した実行はもう一度シードを設定し、最初のエポックでエポック 1 と同じシャッフルとランダムクロップ、反転を引く。テストは、Jabara のチェックポイントから再開した実行が、同じエポックの素のチェックポイントから再開した実行と一致することを確かめる。

## テスト

`tests/integrations/test_pytorch_imagenet.py` は、複製元の `--dummy` オプションで `resnet18` を CPU 上で実行する。複製元の `--dummy` は `FakeData(1281167, (3, 224, 224), 1000)` で学習し、これを短くするオプションはない。そのためテストは `tests/integrations/run_imagenet_small.py` 経由でスクリプトを起動する。ランナーは `torchvision.datasets.FakeData` を、学習画像 16 枚、検証画像 8 枚、64×64 ピクセルの同じクラスに差し替えてから、`main.py` を `__main__` として無変更で実行する。複製元の行も Jabara のブロックも、そのままである。
