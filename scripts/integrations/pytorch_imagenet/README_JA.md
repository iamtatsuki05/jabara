# 素の PyTorch による ImageNet 学習

[English](README.md) / 日本語

[`main.py`](main.py) は、PyTorch 公式の ImageNet 学習サンプル（ResNet などの `torchvision` モデル、モーメンタム付き SGD、`StepLR`）に、Jabara の行を[囲みブロック](../README_JA.md)として加えたスクリプトである。`--jabara` を付けると、エポックごとに Jabara アーカイブを保存し、`--resume` もアーカイブを読み出す。学習ループを包むフレームワークがないため、素の PyTorch の学習ループに必要な変更箇所をブロックだけで確認できる。

## 複製元

- リポジトリ: [pytorch/examples](https://github.com/pytorch/examples)
- パス: `imagenet/main.py`
- コミット: [`42068585f7da9a2f8656f793d21c30ee6806c6b9`](https://github.com/pytorch/examples/blob/42068585f7da9a2f8656f793d21c30ee6806c6b9/imagenet/main.py)（2025-07-07）。2026-11-28 時点で、このファイルを変更した最新のコミットである。リポジトリにリリースタグがないため、`upstream.json` にはコミットだけを記録している。
- 複製元ファイルの SHA-256: `f67ca2cd730bf91afe0504694abf07b88cbd03ac8c8a0426023620d29175c158`
- ライセンス: BSD 3-Clause、著作権表示は 2017 Pytorch contributors。[`LICENSE`](LICENSE) はそのコミットのリポジトリ直下の `LICENSE` である。複製元ファイルにライセンスヘッダがないため、`main.py` の最初のブロックに著作権表示を置いた。[`../THIRD_PARTY.md`](../THIRD_PARTY.md) も参照する。

## Jabara ブロック

1. 1 行目: 著作権表示と、この複製が改変版である旨の注記。
2. 27 行目: `import jabara.torch` と `CheckpointSchema`。`CheckpointSchema` は `OptimizerSchema` の 4 行のサブクラスで、`state_dict` 配下のテンソルに役割 `weight`（既定の `other` の代わり）を割り当てる。
3. 95 行目: `--jabara` オプションとモジュール変数 `use_jabara`。複製元は `save_checkpoint` に `args` を渡さないため、`save_checkpoint` はこの変数を参照する。
4. 126 行目: `--jabara` 指定時に `parser.error` で分散学習を学習開始前に拒否し（「拒否するもの」を参照）、`use_jabara` を設定する。
5. 238 行目: `--jabara` 指定時に `--resume` のアーカイブを `jabara.torch.load_state` で読み出す。複製元の `if args.gpu is None:` を `if args.jabara: ... elif args.gpu is None:` に置き換える。
6. 461 行目: `--jabara` 指定時に `save_checkpoint` が `torch.save` の代わりに `jabara.torch.save_state` で `<filename>.jbr` を書き、最良モデルなら `model_best.pth.tar.jbr` にコピーして戻る。

## 実行

`uv sync --group integrations` のあとにリポジトリのルートで実行する。`DIR` は ImageNet 形式のフォルダ（`DIR/train/<class>/*.JPEG` と `DIR/val/<class>/*.JPEG`）である。スクリプトはチェックポイントをカレントディレクトリに書き出すため、実行ごとにディレクトリを分ける。`--no-accel` で CPU に固定し、`-b 8 -j 0` で負荷を抑える。

Jabara なし:

```bash
ROOT=$(pwd)
mkdir -p data/outputs/integrations/pytorch_imagenet/plain
cd data/outputs/integrations/pytorch_imagenet/plain
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_imagenet/main.py" DIR \
	-a resnet18 --epochs 2 -b 8 -j 0 --no-accel --seed 0
```

Jabara あり（`--jabara` を追加する）:

```bash
ROOT=$(pwd)
mkdir -p data/outputs/integrations/pytorch_imagenet/jabara
cd data/outputs/integrations/pytorch_imagenet/jabara
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_imagenet/main.py" DIR \
	-a resnet18 --epochs 2 -b 8 -j 0 --no-accel --seed 0 --jabara
```

再開するには、エポック 2 のアーカイブがある Jabara 実行ディレクトリで次を実行する。`--epochs` は総エポック数なので、`--epochs 3` でさらに 1 エポック学習する。

```bash
cd "$ROOT/data/outputs/integrations/pytorch_imagenet/jabara"
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_imagenet/main.py" DIR \
	-a resnet18 --epochs 3 -b 8 -j 0 --no-accel --seed 0 --jabara --resume checkpoint.pth.tar.jbr
```

ログには `=> loaded checkpoint 'checkpoint.pth.tar.jbr' (epoch 2)` に続いて `Epoch: [2]` が出る。`--epochs 2` のままでは、チェックポイントを読み込むだけで学習せずに終了する。

アーカイブから再開するときは必ず `--jabara` を付ける。付けないと `torch.load` がファイルを受け付けない。

`uv run jabara ls checkpoint.pth.tar.jbr` で、チェックポイントのテンソルを役割、コーデック、サイズつきで一覧できる。

## 出力

| `--jabara` なし | `--jabara` あり |
| --- | --- |
| `checkpoint.pth.tar` | `checkpoint.pth.tar.jbr` |
| `model_best.pth.tar` | `model_best.pth.tar.jbr` |

Jabara の実行では `.tar` ファイルは残らない。どちらの形式にも同じ辞書（`epoch`、`arch`、`state_dict`、`best_acc1`、`optimizer`、`scheduler`）が保存される。

`save_state` はこの辞書を pickle なしで保存し、すべての値を同じ型・同じ値で復元する。`best_acc1` も dtype とビット列を保つ。モデルの `OrderedDict` は `mnasnet*` モデルが必須とする `_metadata` 属性も保持するため、復元したチェックポイントは `torch.load` の戻り値と一致する。テストは `resnet18` と `mnasnet0_5` の再開を検証する。

`resnet18` では、`jabara ls` が示す役割は次のとおりである。`state_dict` 配下の 122 テンソル（重み、`BatchNorm` バッファ、`num_batches_tracked`）は `weight`、`optimizer/state/<n>/momentum_buffer` の 62 個のモーメンタムバッファは `momentum`、`best_acc1` は `other` になる。

`--gpu` を指定して再開すると、`load_state` は全テンソルを `<device type>:<gpu>` に配置する。これは複製元が `torch.load` に渡す `loc` と同じである。`--gpu` がない場合、複製元の `torch.load` は各テンソルを保存時のデバイスへ戻す。アーカイブはデバイスを記録しないため、`load_state` は学習に使うデバイスへ配置する。

## 拒否するもの

`--jabara` を 1 より大きい `--world-size` または `--multiprocessing-distributed` と併用すると、学習開始前に停止する。

```text
main.py: error: --jabara does not support distributed training (--world-size above 1 or --multiprocessing-distributed); run a single process, or run without --jabara
```

分散学習では複製元が複数プロセスから同じ `checkpoint.pth.tar` に書き込み、ラップされたモデルの `state_dict` キーが `module.` で始まる。この経路を覆うテストがないため、この複製では `--jabara` 付きでの分散学習を拒否する。1 プロセスで複数 GPU を使う `DataParallel` は許可している。`tests/integrations/test_pytorch_imagenet.py` は CPU 上の `DataParallel` モデルで `module.` キーが `save_state` と `load_state` を往復できることを確認している。スクリプト自体の複数 GPU 実行は試していない。

## 決定性

`--seed` を付けると、同じマシンでの 2 回の実行は Jabara の有無にかかわらず同一のチェックポイントで終わり、テストがこれを検証する。複製元は乱数状態をチェックポイントに保存しないため、再開時は再度シードを設定し、エポック 1 のシャッフル、ランダムクロップ、反転を繰り返す。したがって、Jabara の有無にかかわらず、中断せず続けた実行とは一致しない。テストでは、Jabara チェックポイントからの再開が同じエポックの通常チェックポイントからの再開と同じ結果になることを確認する。

## テスト

`tests/integrations/test_pytorch_imagenet.py` は複製元の `--dummy` オプションで `resnet18` を CPU 上で実行する。`--dummy` は `FakeData(1281167, (3, 224, 224), 1000)` を使って学習するため短縮できない。そこでテストは `tests/integrations/run_imagenet_small.py` 経由で起動し、`torchvision.datasets.FakeData` を学習画像 16 枚、検証画像 8 枚、64×64 ピクセルの同じクラスに差し替えたうえで、`main.py` を `__main__` として無変更で実行する。
