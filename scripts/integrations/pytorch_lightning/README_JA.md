# PyTorch Lightning による ImageNet 学習

[English](README.md) / 日本語

[`imagenet.py`](imagenet.py) は、PyTorch Lightning 公式の ImageNet 学習サンプル（`LightningModule` に載せた `torchvision` モデル、モーメンタム付き SGD、`LightningCLI`）に、Jabara の行を[囲みのブロック](../README_JA.md)として加えたものである。`--jabara` を付けると、`Trainer` が書くチェックポイントがすべて Jabara アーカイブになり、`fit --ckpt_path` もアーカイブを読み出す。`--jabara` を付けなければ、学習も、書かれるチェックポイントも複製元と同じである。違う出力は二つで、`--help` に `--jabara` が載ることと、`config.yaml` に `jabara: false` が加わることである。複製元のスクリプトにこのファイルを読み込ませると、`jabara: false` を受け付けない。

Lightning のスクリプトに必要なのは、`Trainer` に渡す `plugins=[JabaraCheckpointIO()]` だけである。ブロックの残りの大半は `--ckpt_path` を自分で開く `LightningCLI` への対処である（ブロック 3）。自分で `Trainer` を作るスクリプトには、どれも要らない。

## 複製元

- リポジトリ: [Lightning-AI/pytorch-lightning](https://github.com/Lightning-AI/pytorch-lightning)
- パス: `examples/pytorch/domain_templates/imagenet.py`
- タグ: `2.6.6`。`uv.lock` が固定する `lightning` パッケージのリリースである。
- コミット: [`771017e4f39b314b49abd4a1d65905c74268d248`](https://github.com/Lightning-AI/pytorch-lightning/blob/771017e4f39b314b49abd4a1d65905c74268d248/examples/pytorch/domain_templates/imagenet.py)
- 複製元ファイルの SHA-256: `a7892e5f7fbc0b21d1a6512a899639d69b82037bb0ecc6acfe4366e4700efcd7`
- ライセンス: Apache License 2.0。[`LICENSE`](LICENSE) は、そのコミットのリポジトリ直下の `LICENSE` である。そのコミットのリポジトリに `NOTICE` ファイルはない。複製元のライセンスヘッダはファイルの先頭に残してある。[`../THIRD_PARTY.md`](../THIRD_PARTY.md) も参照。

## Jabara ブロック

1. 14 行目: この複製が改変されていることの注記。Apache License 2.0 の第 4 条 (b) が求める。
2. 57 行目: `import inspect`、`lightning.pytorch.plugins.io` の `CheckpointIO`、`from jabara.lightning import JabaraCheckpointIO`、`from jabara.torch import load_state`。
3. 186 行目: `LightningCLI` のサブクラス `JabaraCLI`。次のメソッドを持つ。
   - `add_arguments_to_parser` は `--jabara` を定義する。
   - `instantiate_trainer` は、`--jabara` のとき、`--trainer.plugins` のプラグインのあとに `JabaraCheckpointIO()` を足して `Trainer` に渡す。`Trainer` が受け取れる `CheckpointIO` は一つなので、そのプラグインのなかにすでに `CheckpointIO` があれば、メッセージを出して止まる。
   - `_parse_ckpt_path` は、`LightningCLI` の非公開メソッドを上書きする。このブロックを書いてテストした範囲である Lightning 2.5.5 から 2.6.6 では（`uv.lock` は 2.6.6 に固定している）、`LightningCLI.__init__` が `fit`、`validate`、`test`、`predict` のたびにこのメソッドを呼ぶ。このメソッドはチェックポイントのハイパーパラメータを `--ckpt_path` から `torch.load` で読むが、`torch.load` はアーカイブを開けない。`--jabara` のとき、上書きしたメソッドは代わりに `load_state` でアーカイブを読み出す。アーカイブに `hyper_parameters` があれば、スクリプトは学習の前に止まり、コマンドラインか設定ファイルで渡すか、`--jabara` を付けずに通常のチェックポイントから再開するように伝える。これを無視すると、通常の再開ならチェックポイントから復元される値を、コマンドラインの値が上書きしてしまう。このモデルは `save_hyperparameters` を呼ばないので、アーカイブに `hyper_parameters` はなく（テストが確かめる）、再開は進む。`--jabara` がなければ、上書きしたメソッドは複製元のコードを実行する。
   - `_check_ckpt_path_hook` は、`--jabara` のとき Lightning に `_parse_ckpt_path(self)` がなければ、メッセージを出して止まる。2.5.5 より前の `LightningCLI` は `--ckpt_path` を開かないので上書きは呼ばれず、新しいバージョンではメソッドが変わる可能性があるからである。
4. 235 行目: `LightningCLI(` を `JabaraCLI(` に置き換える。

## 実行

リポジトリのルートで、`uv sync --group integrations` のあとに実行する。`DIR` は ImageNet 形式のフォルダ（`DIR/train/<class>/*.JPEG` と `DIR/val/<class>/*.JPEG`）である。ロガーがないので、スクリプトは `config.yaml` と `checkpoints/` をカレントディレクトリに書く。実行ごとにディレクトリを分ける。スクリプトのシードは 42 である。複製元の既定のアクセラレータ `auto` は GPU を選ぶので、`--trainer.accelerator cpu` で CPU に固定する。`--model.batch_size 8 --model.workers 0` で小さく動かす。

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

再開するには、新しいディレクトリで、`--jabara` とアーカイブを指定して実行する。`CHECKPOINT` は `jabara/checkpoints/` にあるファイルの名前で、下の出力の `epoch=0-step=2` がその例である。`--trainer.max_epochs` は合計で、再開した実行はファイル名のエポックより後のエポックを学習する。

```bash
mkdir -p "$ROOT/data/outputs/integrations/pytorch_lightning/resumed"
cd "$ROOT/data/outputs/integrations/pytorch_lightning/resumed"
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_lightning/imagenet.py" fit \
	--model.data_path DIR --model.batch_size 8 --model.workers 0 \
	--trainer.accelerator cpu --trainer.max_epochs 3 --jabara \
	--ckpt_path ../jabara/checkpoints/CHECKPOINT.ckpt
```

ログには `Restored all states from the checkpoint at ../jabara/checkpoints/CHECKPOINT.ckpt` が出る。アーカイブから再開するときは、必ず `--jabara` を付ける。付けないと、Lightning の `torch.load` がファイルを受け付けない。

ImageNet ではないフォルダで、これらのコマンドが書いたファイルを示す。フォルダは 2 クラスで、クラスごとに `train` に 8 枚、`val` に 4 枚のランダムな 64×64 ピクセルの JPEG 画像を置いた。最初の二つは `--trainer.max_epochs 2` で実行した。

```text
plain/checkpoints/epoch=0-step=2.ckpt     93615373 bytes
jabara/checkpoints/epoch=0-step=2.ckpt    79855541 bytes
resumed/checkpoints/epoch=1-step=4.ckpt   79845828 bytes
```

直前のコマンドが残す `resumed` ディレクトリで `uv run --project "$ROOT" jabara ls ../jabara/checkpoints/epoch=0-step=2.ckpt` を実行すると、チェックポイントのテンソルを役割、コーデック、サイズつきで一覧できる。

## 出力

どちらの実行も、`config.yaml` と、Lightning が決めた名前の `checkpoints/<name>.ckpt` を書く。`--jabara` のとき `.ckpt` はアーカイブであり、`torch.load` では読めない。`jabara ls`、`jabara verify`、`JabaraCheckpointIO` がそれを読み出す。`config.yaml` には `jabara: true` が記録される。

`ModelCheckpoint(monitor="val_acc1", mode="max")` は最良のエポックのファイルだけを残し、置き換えたファイルを `remove_checkpoint` で消す。テストでは、どちらの実行も `epoch=1-step=4.ckpt` だけを残す。`save_last` を指定した二つ目の `ModelCheckpoint`（`--trainer.callbacks+=ModelCheckpoint --trainer.callbacks.save_last=link`、または `true`）を足すと、`last.ckpt` はアーカイブになり、複製元と同じようにシンボリックリンクかコピーになる。テストは両方の値を確かめる。

アーカイブには、Lightning がプラグインに渡したチェックポイントの辞書、つまり `epoch`、`global_step`、`pytorch-lightning_version`、`state_dict`、`loops`、`callbacks`、`optimizer_states`、`lr_schedulers` が入る。`resnet18` では、`jabara ls` はテンソルを 188 個示す。`state_dict` 配下の 122 個（重み、`BatchNorm` のバッファ、`num_batches_tracked`）は `weight`、`optimizer_states/0/state/<n>/momentum_buffer` の 62 個の SGD モーメンタムバッファは `momentum`、`ModelCheckpoint` が状態として持つ 4 個（`best_model_score`、`current_score`、`kth_value`、`best_k_models` のスコア）は `other` になる。スケジューラ、ループのカウンタ、その他の値はアーカイブのスケルトンに入る JSON の値である。

上のサイズはランダムに初期化した `resnet18` でスクリプトを直接実行した結果である。テストのメモリ上のデータ（「テスト」を参照）では、`epoch=1-step=4.ckpt` は Jabara なしで 93,615,373 バイト、アーカイブで 79,800,010 バイトだった。ImageNet 自体はダウンロードが大きいため、ImageNet での実行はしていない。これらの数値はほかのモデル、データ、学習段階については何も示さない。

## 再開で復元されるもの

Lightning はチェックポイントのファイルから、モデルの重み、オプティマイザとスケジューラの状態、ループの進行（`epoch`、`global_step`）、コールバックの状態を復元する。プラグインがあるとき、そのファイルはアーカイブであり、`load_checkpoint` は保存した辞書をテンソルまでビット単位で同一に返す。テストは、通常のチェックポイントと、同じエポックの Jabara チェックポイントから、別々のディレクトリで再開する。二つの実行がこれらのすべてについて dtype、形状、全ビットまで等しいチェックポイントで終わることを確かめる。違ってよいのは、`ModelCheckpoint` が記録する実行ディレクトリの絶対パスだけである。

チェックポイントには乱数の状態が入らない。再開したスクリプトはもう一度シードを設定するので、再開後のエポックは最初のエポックのシャッフル、ランダムクロップ、反転を繰り返す。そのため、チェックポイントから再開した実行は、Jabara の有無にかかわらず、止まらずに続けた実行とは一致しない。テストデータで 1 回確かめたところ、再開した実行と、中断しない 3 エポックの実行とで最終の重みが異なった。テストはこれを確かめていない。

## 拒否するもの

`JabaraCheckpointIO` はローカルのファイルだけを読み書きするので、ローカルでないチェックポイントのディレクトリは最初の保存で失敗する。`--trainer.callbacks+=ModelCheckpoint --trainer.callbacks.dirpath=memory://checkpoints` と `--jabara` を指定すると、チェックポイントを一つも書かずに、次のメッセージで止まる。

```text
memory://checkpoints/epoch=0-step=2.ckpt: JabaraCheckpointIO reads and writes local files only; pass a plain path
```

プラグインに `allow_lossy` はないので、非可逆なチェックポイントは作られない。テストは 1 プロセス、1 デバイスで、CPU 上で `--trainer.devices 1`（複製元の既定）を使う。複数デバイスでの実行は試していない。

## テスト

`tests/integrations/test_pytorch_lightning.py` は、CPU 上で `resnet18`、バッチサイズ 8、2 または 3 エポックでスクリプトを実行する。スクリプトは `tests/integrations/run_lightning_small.py` 経由で起動する。このランナは複製元の `torchvision.datasets.ImageFolder` を、学習画像 16 枚、検証画像 8 枚、2 クラス、64×64 ピクセルの `FakeData` に差し替えてから、`imagenet.py` を `__main__` として無変更で実行する。`FakeData` は各画像をインデックスから決めるので、どの実行も同じデータを使い、どのテストもネットワークを必要としない。もう 1 回の実行では、`check_upstream.py` がスクリプトから復元した複製元のファイルを実行し、`--jabara` なしのスクリプトが同じチェックポイントで終わることを示す。テストファイルは約 40 秒かかる。
