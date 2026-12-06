# PyTorch Lightning による ImageNet 学習

[English](README.md) / 日本語

[`imagenet.py`](imagenet.py) は、PyTorch Lightning 公式の ImageNet 学習サンプル（`LightningModule` に載せた `torchvision` モデル、モーメンタム付き SGD、`LightningCLI`）に、Jabara の行を[囲みブロック](../README_JA.md)として加えたスクリプトである。`--jabara` を付けると、`Trainer` が書き出すチェックポイントがすべて Jabara アーカイブになり、`fit --ckpt_path` もアーカイブを読み出す。`--jabara` を付けなければ、学習も保存されるチェックポイントも複製元と変わらない。異なる出力は二つで、`--help` に `--jabara` が表示されることと、`config.yaml` に `jabara: false` が追加されることである。この `config.yaml` を複製元のスクリプトに読み込ませると `jabara: false` が拒否される。

Lightning のスクリプトに必要な変更は、`Trainer` に `plugins=[JabaraCheckpointIO()]` を渡すことだけである。ブロックの残りの大半は、`--ckpt_path` を直接開く `LightningCLI` への対処である（ブロック 3）。自分で `Trainer` を組み立てるスクリプトには、これらの対処は不要である。

## 複製元

- リポジトリ: [Lightning-AI/pytorch-lightning](https://github.com/Lightning-AI/pytorch-lightning)
- パス: `examples/pytorch/domain_templates/imagenet.py`
- タグ: `2.6.6`（`uv.lock` で固定している `lightning` パッケージのリリース）
- コミット: [`771017e4f39b314b49abd4a1d65905c74268d248`](https://github.com/Lightning-AI/pytorch-lightning/blob/771017e4f39b314b49abd4a1d65905c74268d248/examples/pytorch/domain_templates/imagenet.py)
- 複製元ファイルの SHA-256: `a7892e5f7fbc0b21d1a6512a899639d69b82037bb0ecc6acfe4366e4700efcd7`
- ライセンス: Apache License 2.0。[`LICENSE`](LICENSE) はそのコミットのリポジトリ直下の `LICENSE` である（そのコミットに `NOTICE` ファイルはない）。複製元のライセンスヘッダはファイルの先頭に残してある。[`../THIRD_PARTY.md`](../THIRD_PARTY.md) も参照する。

## Jabara ブロック

1. 14 行目: Apache License 2.0 の第 4 条 (b) が求める、改変版である旨の注記。
2. 57 行目: `import inspect`、`lightning.pytorch.plugins.io` の `CheckpointIO`、`from jabara.lightning import JabaraCheckpointIO`、`from jabara.torch import load_state`。
3. 186 行目: `LightningCLI` のサブクラス `JabaraCLI`。次の四つのメソッドを持つ。
   - `add_arguments_to_parser`: `--jabara` を定義する。
   - `instantiate_trainer`: `--jabara` 指定時、`--trainer.plugins` のプラグイン一覧に `JabaraCheckpointIO()` を追加して `Trainer` に渡す。`Trainer` が受け取れる `CheckpointIO` は一つだけなので、すでに別の `CheckpointIO` が含まれていればメッセージを出して停止する。
   - `_parse_ckpt_path`: `LightningCLI` の非公開メソッドを上書きする。このブロックを書いて検証した Lightning 2.5.5〜2.6.6（`uv.lock` は 2.6.6 に固定）では、`LightningCLI.__init__` が `fit`、`validate`、`test`、`predict` のたびにこのメソッドを呼ぶ。複製元の実装はチェックポイントのハイパーパラメータを `--ckpt_path` から `torch.load` で読むため、Jabara アーカイブを開けない。`--jabara` 指定時は上書き側が代わりに `load_state` でアーカイブを読み出す。アーカイブに `hyper_parameters` が含まれている場合、スクリプトは学習前に停止し、コマンドラインか設定ファイルで渡すか、`--jabara` を付けずに通常のチェックポイントから再開するよう案内する。これを無視すると、通常の再開なら復元される値をコマンドラインの既定値が上書きしてしまう。このモデルは `save_hyperparameters` を呼ばないためアーカイブに `hyper_parameters` は入らず（テストで検証）、再開がそのまま進む。`--jabara` がなければ複製元のコードを実行する。
   - `_check_ckpt_path_hook`: `--jabara` 指定時に Lightning に `_parse_ckpt_path(self)` がなければメッセージを出して停止する。2.5.5 未満の `LightningCLI` は `--ckpt_path` を開かないため上書きが呼ばれず、新しいバージョンではメソッドが変わる可能性もある。
4. 235 行目: `LightningCLI(` を `JabaraCLI(` に置き換える。

## 実行

`uv sync --group integrations` のあとにリポジトリのルートで実行する。`DIR` は ImageNet 形式のフォルダ（`DIR/train/<class>/*.JPEG` と `DIR/val/<class>/*.JPEG`）である。ロガーがないため、スクリプトは `config.yaml` と `checkpoints/` をカレントディレクトリに書き出す。実行ごとにディレクトリを分ける。スクリプトのシードは 42 である。複製元の既定アクセラレータ `auto` は GPU を選ぶため、`--trainer.accelerator cpu` で CPU に固定する。`--model.batch_size 8 --model.workers 0` で負荷を抑える。

Jabara なし:

```bash
ROOT=$(pwd)
mkdir -p data/outputs/integrations/pytorch_lightning/plain
cd data/outputs/integrations/pytorch_lightning/plain
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_lightning/imagenet.py" fit \
	--model.data_path DIR --model.batch_size 8 --model.workers 0 \
	--trainer.accelerator cpu --trainer.max_epochs 2
```

Jabara あり（`--jabara` を追加する）:

```bash
ROOT=$(pwd)
mkdir -p data/outputs/integrations/pytorch_lightning/jabara
cd data/outputs/integrations/pytorch_lightning/jabara
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_lightning/imagenet.py" fit \
	--model.data_path DIR --model.batch_size 8 --model.workers 0 \
	--trainer.accelerator cpu --trainer.max_epochs 2 --jabara
```

再開するには、新しいディレクトリで `--jabara` とアーカイブのパスを指定して実行する。`CHECKPOINT` は `jabara/checkpoints/` 内のファイル名（下の出力例では `epoch=0-step=2`）である。`--trainer.max_epochs` は総エポック数であり、再開した実行はファイル名のエポックより後のエポックを学習する。

```bash
mkdir -p "$ROOT/data/outputs/integrations/pytorch_lightning/resumed"
cd "$ROOT/data/outputs/integrations/pytorch_lightning/resumed"
uv run --project "$ROOT" python "$ROOT/scripts/integrations/pytorch_lightning/imagenet.py" fit \
	--model.data_path DIR --model.batch_size 8 --model.workers 0 \
	--trainer.accelerator cpu --trainer.max_epochs 3 --jabara \
	--ckpt_path ../jabara/checkpoints/CHECKPOINT.ckpt
```

ログには `Restored all states from the checkpoint at ../jabara/checkpoints/CHECKPOINT.ckpt` が出る。アーカイブから再開するときは必ず `--jabara` を付ける。付けないと Lightning の `torch.load` がファイルを受け付けない。

ImageNet 以外の合成フォルダ（2 クラス、クラスごとに `train` 8 枚・`val` 4 枚のランダムな 64×64 ピクセル JPEG 画像）でこれらのコマンドを実行したところ、次のファイルが生成された。最初の二つは `--trainer.max_epochs 2` で実行している。

```text
plain/checkpoints/epoch=0-step=2.ckpt     93615373 bytes
jabara/checkpoints/epoch=0-step=2.ckpt    79855541 bytes
resumed/checkpoints/epoch=1-step=4.ckpt   79845828 bytes
```

上のコマンドを実行したあとの `resumed` ディレクトリで `uv run --project "$ROOT" jabara ls ../jabara/checkpoints/epoch=0-step=2.ckpt` を実行すると、チェックポイントのテンソルを役割、コーデック、サイズつきで一覧できる。

## 出力

どちらの実行も、`config.yaml` と Lightning が決めた名前の `checkpoints/<name>.ckpt` を書き出す。`--jabara` 指定時の `.ckpt` ファイルは `torch.load` では読めない Jabara アーカイブであり、`jabara ls`、`jabara verify`、`JabaraCheckpointIO` で読み出す。`config.yaml` には `jabara: true` が記録される。

`ModelCheckpoint(monitor="val_acc1", mode="max")` は最良エポックのファイルだけを残し、置き換えたファイルを `remove_checkpoint` で削除する。テストではどちらの実行も `epoch=1-step=4.ckpt` だけが残る。`save_last` を指定した二つ目の `ModelCheckpoint`（`--trainer.callbacks+=ModelCheckpoint --trainer.callbacks.save_last=link` または `true`）を加えると、`last.ckpt` はアーカイブとなり、複製元の設定どおりシンボリックリンクまたはコピーとして保存される。テストは両方の値を検証する。

アーカイブには Lightning がプラグインへ渡すチェックポイント辞書（`epoch`、`global_step`、`pytorch-lightning_version`、`state_dict`、`loops`、`callbacks`、`optimizer_states`、`lr_schedulers`）が入る。`resnet18` では `jabara ls` が 188 個のテンソルを表示する。`state_dict` 配下の 122 個（重み、`BatchNorm` バッファ、`num_batches_tracked`）が `weight`、`optimizer_states/0/state/<n>/momentum_buffer` の 62 個の SGD モーメンタムバッファが `momentum`、`ModelCheckpoint` の状態にある 4 個（`best_model_score`、`current_score`、`kth_value`、`best_k_models` のスコア）が `other` である。スケジューラ、ループカウンタ、その他の値はアーカイブのスケルトンに JSON の値として保存される。

上記のサイズは、ランダム初期化した `resnet18` でスクリプトを直接実行した結果である。テストのメモリ上データ（「テスト」を参照）では、`epoch=1-step=4.ckpt` は Jabara なしで 93,615,373 バイト、アーカイブで 79,800,010 バイトだった。ImageNet 本体はダウンロード容量が大きいため実行していない。これらの数値は他のモデル、データ、学習段階には一般化できない。

## 再開で復元されるもの

Lightning はチェックポイントからモデルの重み、オプティマイザとスケジューラの状態、ループの進行（`epoch`、`global_step`）、コールバックの状態を復元する。プラグインを使う場合、そのファイルはアーカイブであり、`load_checkpoint` は保存した辞書を全テンソルを含めてビット単位で同一に返す。テストでは通常チェックポイントと同一エポックの Jabara チェックポイントから別々のディレクトリで再開し、`ModelCheckpoint` が記録する実行ディレクトリの絶対パスを除き、すべての項目が dtype・形状・全ビットまで一致するチェックポイントで終わることを検証する。

チェックポイントには乱数状態が含まれない。再開したスクリプトは再度シードを設定するため、再開後のエポックは最初のエポックのシャッフル、ランダムクロップ、反転を繰り返す。したがって、Jabara の有無にかかわらず、中断せず続けた実行とは一致しない。テストデータで 1 回確認したところ、再開した実行と中断しない 3 エポック実行で最終の重みが異なった。テストはこの違いを検証していない。

## 拒否するもの

`JabaraCheckpointIO` はローカルファイルだけを読み書きするため、ローカル以外のチェックポイントディレクトリを指定すると最初の保存で失敗する。`--trainer.callbacks+=ModelCheckpoint --trainer.callbacks.dirpath=memory://checkpoints` と `--jabara` を指定すると、チェックポイントを一つも書かずに次のメッセージで終了する。

```text
memory://checkpoints/epoch=0-step=2.ckpt: JabaraCheckpointIO reads and writes local files only; pass a plain path
```

プラグインに `allow_lossy` はないため、非可逆なチェックポイントは書き出されない。テストは CPU 上の 1 プロセス・1 デバイス（`--trainer.devices 1`、複製元の既定）で実行する。複数デバイスでの実行は試していない。

## テスト

`tests/integrations/test_pytorch_lightning.py` は CPU 上で `resnet18`、バッチサイズ 8、2 または 3 エポックでスクリプトを実行する。起動には `tests/integrations/run_lightning_small.py` を使い、複製元の `torchvision.datasets.ImageFolder` を学習画像 16 枚、検証画像 8 枚、2 クラス、64×64 ピクセルの `FakeData` に差し替えてから、`imagenet.py` を `__main__` として無変更で実行する。`FakeData` は各画像をインデックスから決定的に生成するため、どの実行も同じデータを使い、ネットワーク接続を要しない。もう 1 回の実行では `check_upstream.py` で復元した複製元ファイルを実行し、`--jabara` なしのスクリプトが同じチェックポイントで終わることを確認する。テストファイル全体の実行時間は約 40 秒である。
