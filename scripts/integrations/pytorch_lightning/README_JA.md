# PyTorch Lightning による ImageNet 学習

[English](README.md) / 日本語

[`imagenet.py`](imagenet.py) は、PyTorch Lightning 公式の ImageNet 学習サンプル（`LightningModule` に載せた `torchvision` モデル、モーメンタム付き SGD、`LightningCLI`）に、Jabara の行を囲みのブロックとして加えたものである。`--jabara` を付けると、`Trainer` が書くチェックポイントがすべて Jabara アーカイブになり、`fit --ckpt_path` もアーカイブを読む。`--jabara` を付けなければ、学習も、書かれるチェックポイントも複製元と同じである。出力は 2 つ異なる。`--help` に `--jabara` が載ることと、`config.yaml` に `jabara: false` が加わることで、複製元のスクリプトは、このファイルを読み込むと `jabara: false` を受け付けない。Lightning のスクリプトに必要なのは、`Trainer` への `plugins=[JabaraCheckpointIO()]` である。ブロックの残りの大半は `LightningCLI` への対処で、このスクリプトが `LightningCLI` を使い、`LightningCLI` が `--ckpt_path` を自分で開くためにある（ブロック 3）。自分で `Trainer` を作るスクリプトには、どれも要らない。

## 複製元

- リポジトリ: [Lightning-AI/pytorch-lightning](https://github.com/Lightning-AI/pytorch-lightning)
- パス: `examples/pytorch/domain_templates/imagenet.py`
- タグ: `2.6.6`。`uv.lock` が固定する `lightning` パッケージ（2.6.6）と同じリリースである。
- コミット: [`771017e4f39b314b49abd4a1d65905c74268d248`](https://github.com/Lightning-AI/pytorch-lightning/blob/771017e4f39b314b49abd4a1d65905c74268d248/examples/pytorch/domain_templates/imagenet.py)
- 複製元ファイルの SHA-256: `a7892e5f7fbc0b21d1a6512a899639d69b82037bb0ecc6acfe4366e4700efcd7`
- ライセンス: Apache License 2.0。全文は [`LICENSE`](LICENSE) にあり、そのコミットのリポジトリ直下の `LICENSE` を複製した。複製元のライセンスヘッダはファイルの先頭に残してある。そのコミットのリポジトリに `NOTICE` ファイルはない。[`../THIRD_PARTY.md`](../THIRD_PARTY.md) も参照。

このファイルを選んだ理由。`Trainer` で学習し、最良のチェックポイントを保存し（`ModelCheckpoint` が `val_acc1` の最良のエポックを残す）、再開でき（`fit --ckpt_path`）、テストで置き換えられないダウンロードを要さない公式サンプルだからである。画像フォルダは `ImageFolder` で読み、テストはこれを `FakeData` に置き換える。`examples/pytorch/` のほかのサンプルのうち、再開できるものも `LightningCLI` のスクリプトであり、同じ上書きを要する。`Trainer` を自分で作るサンプルには `ckpt_path` がない。ここでは `Trainer` がスクリプト内で生成されないので、Jabara を加える変更は `LightningCLI` のサブクラスになる。

## Jabara ブロック

1. 14 行目: この複製が改変されていることの注記。Apache License 2.0 の 4(b) 項が求める。
2. 57 行目: `import inspect`、`lightning.pytorch.plugins.io` の `CheckpointIO`、`from jabara.lightning import JabaraCheckpointIO`、`from jabara.torch import load_state`。
3. 186 行目: `LightningCLI` のサブクラス `JabaraCLI`。`add_arguments_to_parser` が `--jabara` を定義する。`instantiate_trainer` は、`--jabara` のとき、`--trainer.plugins` で設定されたプラグインのあとに `JabaraCheckpointIO()` を足して、`Trainer` に渡す。設定されたプラグインのなかに、すでに `CheckpointIO` があれば、`Trainer` は 1 つしか受け取れないので、メッセージを出して止まる。`_parse_ckpt_path` は、`LightningCLI` の非公開メソッドを上書きする。このメソッドは Lightning 2.5.5 から 2.6.6 にあり、このブロックはこの範囲で書き、テストした（`uv.lock` は 2.6.6 に固定している）。この範囲では、`LightningCLI.__init__` が `fit`、`validate`、`test`、`predict` のたびにこれを呼び、チェックポイントのハイパーパラメータを読むために `--ckpt_path` を `torch.load` で開く。`torch.load` はアーカイブを開けない。`--jabara` のとき、上書きはこの読み込みを呼ばず、代わりに `load_state` でアーカイブを読む。アーカイブに `hyper_parameters` があれば、スクリプトは学習を始める前に止まり、コマンドラインか設定ファイルで渡すか、`--jabara` を付けずに通常のチェックポイントから再開するように伝える。黙って飛ばすと、通常の再開ならチェックポイントから復元される値より、コマンドラインの値が優先されてしまう。このモデルは `save_hyperparameters` を呼ばないので、アーカイブに `hyper_parameters` は入っておらず（テストは、チェックポイントに `hyper_parameters` がないことを確かめる）、再開は進む。`_check_ckpt_path_hook` は、`--jabara` のとき Lightning に `_parse_ckpt_path(self)` がなければ、メッセージを出して止まる。2.5.5 より前の `LightningCLI` は `--ckpt_path` を開かないので上書きは呼ばれず、あとのバージョンでメソッドが変わることもあるからである。`--jabara` がなければ、`_parse_ckpt_path` は複製元のコードを実行する。
4. 235 行目: `LightningCLI(` を `JabaraCLI(` に置き換える。元の行は `# upstream: ` コメントとして残してある。

`uv run python scripts/integrations/check_upstream.py` は、同じ一覧をファイルから表示する。

## 実行

リポジトリのルートで、`uv sync --group integrations` のあとに実行する。`DIR` は ImageNet 形式のフォルダ（`DIR/train/<クラス>/*.JPEG` と `DIR/val/<クラス>/*.JPEG`）である。ロガーがないため、スクリプトは `config.yaml` と `checkpoints/` をカレントディレクトリに書く。実行ごとにディレクトリを分ける。スクリプトのシードは 42 である。`--trainer.accelerator cpu` で CPU に固定し（複製元の既定 `auto` は GPU を選ぶ）、`--model.batch_size 8 --model.workers 0` で小さく動かす。

Jabara なし:

```bash
ROOT=$(pwd)
mkdir -p data/outputs/integrations/pytorch_lightning/plain
cd data/outputs/integrations/pytorch_lightning/plain
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_lightning/imagenet.py" fit \
	--model.data_path DIR --model.batch_size 8 --model.workers 0 \
	--trainer.accelerator cpu --trainer.max_epochs 2
```

Jabara あり: `--jabara` を足す。

```bash
ROOT=$(pwd)
mkdir -p data/outputs/integrations/pytorch_lightning/jabara
cd data/outputs/integrations/pytorch_lightning/jabara
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_lightning/imagenet.py" fit \
	--model.data_path DIR --model.batch_size 8 --model.workers 0 \
	--trainer.accelerator cpu --trainer.max_epochs 2 --jabara
```

再開するには、新しいディレクトリで、`--jabara` とアーカイブを指定して実行する。`CHECKPOINT` は `jabara/checkpoints/` にあるファイルの名前で、下の出力の `epoch=0-step=2` がその例である。`--trainer.max_epochs` は合計で、再開した実行は、ファイル名のエポックより後のエポックを学習する。

```bash
mkdir -p "$ROOT/data/outputs/integrations/pytorch_lightning/resumed"
cd "$ROOT/data/outputs/integrations/pytorch_lightning/resumed"
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_lightning/imagenet.py" fit \
	--model.data_path DIR --model.batch_size 8 --model.workers 0 \
	--trainer.accelerator cpu --trainer.max_epochs 3 --jabara \
	--ckpt_path ../jabara/checkpoints/CHECKPOINT.ckpt
```

ログには `Restored all states from the checkpoint at ../jabara/checkpoints/CHECKPOINT.ckpt` が出る。アーカイブから再開するときは、必ず `--jabara` を付ける。付けないと、`torch.load` がファイルを受け付けない。

これらのコマンドの出力を示す。フォルダは 2 クラスで、`train` に各 8 枚、`val` に各 4 枚のランダムな 64×64 ピクセルの JPEG 画像を置いたもの（ImageNet ではない）である。最初の 2 つは `--trainer.max_epochs 2` で実行した。

```text
plain/checkpoints/epoch=0-step=2.ckpt     93615373 bytes
jabara/checkpoints/epoch=0-step=2.ckpt    79855541 bytes
resumed/checkpoints/epoch=1-step=4.ckpt   79845828 bytes
```

チェックポイントのテンソルをロール、コーデック、サイズつきで一覧するには、直前のコマンドが残す `resumed` ディレクトリで `uv run --project "$ROOT" jabara ls ../jabara/checkpoints/epoch=0-step=2.ckpt` を実行する。

## 出力

どちらの実行も、`config.yaml` と、Lightning が決めた名前の `checkpoints/<名前>.ckpt` を書く。`--jabara` のとき `.ckpt` はアーカイブであり、`torch.load` 用のファイルではない。`jabara ls`、`jabara verify`、`JabaraCheckpointIO` がそれを読む。`config.yaml` には `jabara: true` が記録される。

`ModelCheckpoint(monitor="val_acc1", mode="max")` は最良のエポックの 1 ファイルだけを残し、置き換えたファイルを `remove_checkpoint` で消す。テストは、どちらの実行も `epoch=1-step=4.ckpt` だけを残すことを確かめる。`save_last` を指定した 2 つ目の `ModelCheckpoint`（`--trainer.callbacks+=ModelCheckpoint --trainer.callbacks.save_last=link`、および `true`）を足すと、`last.ckpt` は複製元と同じようにシンボリックリンクまたはコピーになり、アーカイブである。テストは両方を確かめる。

`resnet18` の場合、`jabara ls` が示すロールは次のとおりである。テンソルは 188 個。`state_dict` 配下の 122 個（重み、`BatchNorm` のバッファ、`num_batches_tracked`）は `weight`、`optimizer_states/0/state/<n>/momentum_buffer` の 62 個の SGD モーメンタムバッファは `momentum`、`ModelCheckpoint` が状態として持つ 4 個のテンソル（`best_model_score`、`current_score`、`kth_value`、`best_k_models` のスコア）は `other` になる。学習率スケジューラ、ループのカウンタ、その他の値は、アーカイブのスケルトンに入る JSON の値である。アーカイブには、Lightning がプラグインに渡したチェックポイントの辞書、つまり `epoch`、`global_step`、`pytorch-lightning_version`、`state_dict`、`loops`、`callbacks`、`optimizer_states`、`lr_schedulers` が入る。

サイズ。上のファイルは、テストのラッパーを通さずにスクリプトを実際に実行した結果で、上記の小さなフォルダと、ランダムに初期化した `resnet18` によるものである。素のファイルが 93,615,373 バイト、アーカイブが 79,855,541 バイトだった。テストの実行は、下のメモリ上のデータで `epoch=1-step=4.ckpt` が 93,615,373 バイトと 79,800,010 バイトだった。ImageNet 自体は小さなダウンロードではないため、ImageNet での実行はしていない。これらの数値は、ほかのモデル、データ、学習段階については何も示さない。

## 再開で復元されるもの

Lightning がチェックポイントのファイルから復元するのは、モデルの重み、オプティマイザとスケジューラの状態、ループの進行（`epoch`、`global_step`）、コールバックの状態である。プラグインがあるときそのファイルはアーカイブであり、`load_checkpoint` は保存された辞書を、テンソルをビットまで保って返す。テストは、素のチェックポイントと、同じエポックの Jabara チェックポイントから、それぞれ別のディレクトリで再開し、2 つの実行が等しいチェックポイントで終わることを確かめる。比べるのは、重み、オプティマイザの状態、スケジューラの状態、ループの進行、コールバックの状態で、dtype、形状、すべてのビットまで一致を見る。無視する違いは、`ModelCheckpoint` が記録する実行ディレクトリの絶対パスだけである。

Lightning は乱数の状態をチェックポイントに入れない（入るのは `state_dict`、`loops`、`callbacks`、`optimizer_states`、`lr_schedulers` とバージョンのフィールドだけである）。再開したスクリプトはもう一度シードを設定するため、再開後のエポックは、最初のエポックが引いたシャッフルとランダムクロップ、反転を引く。そのため、チェックポイントから再開した実行は、Jabara の有無にかかわらず、止まらずに続けた実行とは一致しない。テストデータで 1 回測ったところ、再開した実行と、中断しない 3 エポックの実行の最終重みは異なっていた。テストはこれを確かめていない。

## 拒否するもの

ローカルでないチェックポイントのディレクトリは、最初の保存で失敗する。`JabaraCheckpointIO` がローカルのファイルだけを読み書きするためである。`--trainer.callbacks+=ModelCheckpoint --trainer.callbacks.dirpath=memory://checkpoints` と `--jabara` を指定すると、実行は次のメッセージで止まる。

```text
memory://checkpoints/epoch=0-step=2.ckpt: JabaraCheckpointIO reads and writes local files only; pass a plain path
```

チェックポイントは 1 つも書かれない。プラグインに `allow_lossy` はないので、不可逆なチェックポイントは作られない。ここで確かめたのは 1 プロセス、1 デバイスである。テストは CPU で `--trainer.devices 1`（複製元の既定）を使い、複数デバイスでの実行は試していない。

## テスト

`tests/integrations/test_pytorch_lightning.py` は、CPU 上で `resnet18`、バッチサイズ 8、2 または 3 エポックでスクリプトを実行する。複製元は ImageNet のフォルダを `torchvision.datasets.ImageFolder` で読むため、テストは `tests/integrations/run_lightning_small.py` 経由でスクリプトを起動する。ランナーは `ImageFolder` を、学習画像 16 枚、検証画像 8 枚、2 クラス、64×64 ピクセルの `FakeData` に差し替えてから、`imagenet.py` を `__main__` として無変更で実行する。`FakeData` は画像をインデックスから決めるので、どの実行も同じデータを見る。どのテストもネットワークを必要としない。複製元の行も Jabara のブロックも、そのままである。もう 1 回の実行では、`check_upstream.py` がスクリプトから復元した複製元のファイルを実行し、`--jabara` なしのスクリプトが複製元のファイルと同じチェックポイントで終わることを示す。テストファイルは約 40 秒かかる。
