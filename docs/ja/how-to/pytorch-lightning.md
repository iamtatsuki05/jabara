% translated-from: blob 5243ff8b857c
# PyTorch Lightning

`JabaraCheckpointIO` は PyTorch Lightning のチェックポイントを Jabara アーカイブとして保存する。`Trainer` に追加すると、保存と学習の再開に使える。

例を実行する前に、Jabara を `lightning` extra 付きでインストールする（{doc}`../getting-started/installation` を参照）。

例では小さなモデルを CPU で学習する。次のコードを `tiny_lightning.py` として保存する。リポジトリでは `docs/_snippets/tiny_lightning.py` にある。手元のモデルで試す場合は、普段使っている `LightningModule` と `Trainer` をそのまま使える。

```{literalinclude} ../../_snippets/tiny_lightning.py
:language: python
```

完全な学習スクリプトの例は、[`scripts/integrations/pytorch_lightning`](https://github.com/iamtatsuki05/jabara/blob/main/scripts/integrations/pytorch_lightning/README_JA.md) にある。公式の Lightning `imagenet.py` に `--jabara` フラグ付きで同じプラグインを加えたもので、実行コマンドと変更箇所を示している。

## プラグインを Trainer に渡す

`JabaraCheckpointIO` は、Lightning の `CheckpointIO` インターフェースを実装したプラグインである。これを `plugins` に渡す。プラグインを通して書き出すチェックポイントは、Lightning が選んだパスに Jabara アーカイブとして保存される。この例では、`ModelCheckpoint` がエポックごとにチェックポイントを一つ書き出す。

```{testcode}
import os

from jabara.lightning import JabaraCheckpointIO
from tiny_lightning import Regressor, make_loader, make_trainer

trainer = make_trainer(JabaraCheckpointIO())
trainer.fit(Regressor(), make_loader())
print(sorted(os.listdir("checkpoints")))
```

```{testoutput}
['epoch=0-step=4.ckpt', 'epoch=1-step=8.ckpt']
```

ファイルの拡張子は `.ckpt` のままだが、形式は `torch.load` で読めるファイルではなく Jabara のアーカイブである。`JabaraCheckpointIO` で読み込めるほか、`jabara ls`、`jabara verify`、`jabara.container.Archive` でもほかの Jabara アーカイブと同じように開ける。Lightning の API のうち二つは直接読めない（後述の「アーカイブを読めるもの」を参照）。

`JabaraCheckpointIO` のコンストラクタは `threads` と `assign`（Assigner。{doc}`choose-codecs` を参照）を受け取る。`threads` に 1 未満を渡すと `ValueError` が発生する。

### 可逆圧縮と完全なアーカイブ

このプラグインには `allow_lossy` オプションがなく、非可逆なテンソルは書かない。Assigner が非可逆コーデックを選んだ場合、保存は `LossyNotAllowedError` で失敗する。また完全なアーカイブしか書かないため、`JabaraCheckpointIO(delta="first")` は `ValueError` を発生させる。`ModelCheckpoint` は `last.ckpt` をその場で上書きし、評価の低いチェックポイントを任意の順序で削除するため、差分のベースを安全に保持できない。差分チェックポイントが必要な場合は、{doc}`hugging-face-trainer` のアダプタを使うか、チェックポイントのディレクトリに対して `jabara compress --recursive --delta first` を実行する。

`jabara.lightning` をインポートすると PyTorch と Lightning も読み込まれるため、インポートだけでも `lightning` extra が必要である。Jabara のコアモジュールは PyTorch をインポートしない。

## 保存されるもの

プラグインは、モデルの重み、オプティマイザ状態、ループの状態、コールバックの状態を含む、Lightning から渡されたチェックポイントの辞書を保存する。各テンソルは役割のラベル付きでアーカイブの要素になる。

```{testcode}
from collections import Counter

from jabara.container import Archive

with Archive.open("checkpoints/epoch=1-step=8.ckpt") as archive:
    print(sorted(Counter(stat.meta.role for stat in archive.stats()).items()))
```

```{testoutput}
[('adam_m', 4), ('adam_v', 4), ('other', 1), ('step', 4), ('weight', 4)]
```

`state_dict` の下にあるテンソルには役割 `weight` が付く。残りのテンソルは `OptimizerSchema` に従い、AdamW の一次モーメントと二次モーメントは `adam_m` と `adam_v`、未知の名前のテンソルは `other` になる。この例での `other` は `ModelCheckpoint` の `kth_value` である。すべてのテンソルは dtype、形状、ビットをそのまま保つ。

テンソル以外の値はすべて、単純な JSON の値か、それらの dict、list、tuple でなければならない。それ以外の値が含まれていると、チェックポイント内の場所を示す `UnsupportedStateError` が発生する。このプラグインが書くアーカイブに pickle データは含まれない。`storage_options` には非対応であり、`save_checkpoint` に渡すと `TypeError` が発生する。

## 再開

`JabaraCheckpointIO` を設定した `Trainer` で、いつもどおり `ckpt_path` を `fit` に渡す。これらのアーカイブを読めるのは、このプラグインを使う `Trainer` だけである。

```{testcode}
resumed = make_trainer(JabaraCheckpointIO(), max_epochs=3)
resumed.fit(Regressor(), make_loader(), ckpt_path="checkpoints/epoch=1-step=8.ckpt")
print(resumed.current_epoch, resumed.global_step)
```

```{testoutput}
3 12
```

`load_checkpoint` は保存した辞書を返す。テンソルはすべてビット単位で同一に復元される。`map_location` には `None`、デバイス文字列、`torch.device` を指定できる。`TorchCheckpointIO` が受け付ける dict や callable を渡すと `ValueError` が発生する。プラグインは `weights_only` を無視する。このプラグインが書いたアーカイブに pickle データは含まれない。torch ファイルから圧縮したアーカイブは、常に `weights_only=True` で読み込む。

## アーカイブを読めるもの

`JabaraCheckpointIO` を設定した `Trainer` では、`ckpt_path` を渡した `Trainer.fit`、`validate`、`test`、`predict` がプラグイン経由でアーカイブを読み込める。Lightning の入り口のうち二つはプラグインを通さず直接 `torch.load` を呼ぶため、アーカイブを読めない。

- `LightningModule.load_from_checkpoint(path)`。
- Lightning 2.5.5 以降の `LightningCLI` で、いずれかのサブコマンドに `--ckpt_path` を渡したとき。保存されたハイパーパラメータをモデル設定へ統合するため、チェックポイントファイルを直接読み込む。それより前のバージョンではこのファイルを読まない。

どちらもアーカイブに対して `UnpicklingError` を発生させる。

```{testcode}
try:
    Regressor.load_from_checkpoint("checkpoints/epoch=1-step=8.ckpt")
except Exception as error:
    print(type(error).__name__)
```

```{testoutput}
UnpicklingError
```



### 推論用の重みを読み込む

推論用にモジュールを読み込むには、`load_state` でアーカイブを読み込み、その `state_dict` を `load_state_dict` に渡す。読み込んだ重みは元のモデルの `state_dict` とビット単位で同一である。

```{testcode}
import torch

from jabara.torch import load_state

state = load_state("checkpoints/epoch=1-step=8.ckpt")
model = Regressor()
model.load_state_dict(state["state_dict"])
print(all(torch.equal(a, b) for a, b in zip(model.parameters(), trainer.lightning_module.parameters())))
```

```{testoutput}
True
```



### ハイパーパラメータからモデルを復元する

保存されたハイパーパラメータからモデルを組み立てるために `load_from_checkpoint` を使いたい場合は、`load_state` が返した辞書をメモリ上のバッファに保存し、そのファイルオブジェクトを渡す。

```{testcode}
import io

buffer = io.BytesIO()
torch.save(state, buffer)
buffer.seek(0)
model = Regressor.load_from_checkpoint(buffer)
```



### 通常のチェックポイントファイルに戻す

`LightningCLI` を含め Lightning のどの呼び出しでも読める通常のチェックポイントファイルがディスク上に必要なら、先にアーカイブを復元する。`decompress_file` と `jabara decompress` は `.jbr` で終わるパスを要求するため、復元前に `.jbr` を付けた名前へコピーする。復元したファイルからは `.jbr` が外れる。

```{testcode}
import shutil

from jabara.files import decompress_file

shutil.copy("checkpoints/epoch=1-step=8.ckpt", "restored.ckpt.jbr")
restored = decompress_file("restored.ckpt.jbr")
model = Regressor.load_from_checkpoint(restored)
print(restored)
```

```{testoutput}
restored.ckpt
```

## ローカルのパスのみ

`JabaraCheckpointIO` が読み書きするのはローカルのファイルだけである。`s3://`、`gs://`、`memory://`、`file://` のような URL スキームを含むパスを渡すと、ファイルへ触れる前に `ValueError` が発生する。`file://` の対象は通常のローカルパスとして書くこと。`default_root_dir` や `ModelCheckpoint(dirpath=...)` にリモート URL を指定すると、`Trainer` は最初の保存で失敗する。

```{testcode}
try:
    JabaraCheckpointIO().save_checkpoint({}, "s3://bucket/last.ckpt")
except ValueError as error:
    print(error)
```

```{testoutput}
s3://bucket/last.ckpt: JabaraCheckpointIO reads and writes local files only; pass a plain path
```

チェックポイントのパスがシンボリックリンクか、複数のハードリンクを持つファイルである場合、保存するとそのパスは新しい通常ファイルに置き換わる。プラグインは新しいアーカイブを書いて対象パスへリネームするため、元のリンク先ファイルのデータはそのまま残る。読み込み時は通常どおりシンボリックリンクをたどる。

## ストラテジー

`JabaraCheckpointIO` がチェックポイントを圧縮するのは、`Trainer` のストラテジーが保存処理をプラグインへ委ねたときだけである。Lightning 2.6 での動作はストラテジーによって決まる。

### 単一デバイスとプロセス数を問わない DDP には対応する。

`strategy="ddp"` ではグローバルランク 0 のプロセスだけがチェックポイントの保存と削除を行うため、同じアーカイブで競合が起きない。`strategy="ddp_spawn"`、`"ddp_fork"`、`"ddp_notebook"` では、ワーカを起動するランクなしの親プロセスも、`fit` の終わりにワーカが学習済みの重みを返すための一時ファイルをプラグイン経由で読み込んで削除する。`ckpt_path` で再開するときは全プロセスがアーカイブを読み出すため、`TorchCheckpointIO` と同じく全プロセスから読めるファイルシステムに置く必要がある。CPU 上の 2 プロセスの DDP でアーカイブから再開した学習は、中断せずに続けた学習と同じパラメータで終わる。
### DeepSpeed、`FSDPStrategy(state_dict_type="sharded")`、`ModelParallelStrategy()` では圧縮されない。

これらのストラテジーはプラグインを使わず独自のコードでチェックポイントをディレクトリとして保存するため、書き出されるファイルは Jabara のアーカイブにならない。`ModelParallelStrategy` は既定の `save_distributed_checkpoint=True` でこの動作になる。
### `FSDPStrategy(state_dict_type="full")` と `ModelParallelStrategy(save_distributed_checkpoint=False)` では保存時に圧縮されるが、再開に失敗する。

`state_dict_type="full"` は `FSDPStrategy` の既定値であるため、`strategy="fsdp"` もこれに当たる。どちらのストラテジーもプラグイン経由で 1 ファイルとして保存するためアーカイブが作られる。しかし再開時にはプラグインを通さず独自に読み込む（`FSDPStrategy` は Lightning の遅延読み込み、`ModelParallelStrategy` は `torch.load` を使う）ため、`ckpt_path` を渡した `fit` がエラーになる。「アーカイブを読めるもの」の手順で先にアーカイブを復元し、復元したファイルから再開すること。

### ストラテジーに関する警告

Lightning は実行中のストラテジーをプラグインへ伝えない。そのためプラグインは学習前に非対応ストラテジーを拒否できず、ストラテジーが直接書いたチェックポイントも認識できない。プラグインがそれを検出できるのは、`save_top_k` の維持などで `ModelCheckpoint` がそのディレクトリの削除を依頼したときだけである。その際、プラグインは `TorchCheckpointIO` と同じくディレクトリを削除し、プロセスごとに一度だけ警告を出す。

```text
JabaraCheckpointIO removed a checkpoint directory, as Lightning's TorchCheckpointIO does. The training strategy saved it with its own code, not through the plugin, so its checkpoints are not compressed. See 'Strategies' in Jabara's PyTorch Lightning guide
```

チェックポイントを一度も削除しない学習では警告が出ない。プラグインを使う前に、ストラテジーを確認すること。
