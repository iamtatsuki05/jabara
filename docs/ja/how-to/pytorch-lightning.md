% translated-from: blob 8ead319ce6f6
# PyTorch Lightning で Jabara を使う

このガイドでは、Lightning の `Trainer` のチェックポイントを Jabara のアーカイブとして保存する方法と、そこから再開する方法を説明する。前提は、Lightning のスクリプトがあること、Jabara を `lightning` extra 付きでインストールしてあることである（{doc}`../getting-started/installation` を参照）。

例では、小さなモデルを CPU で学習する。次のファイルを `tiny_lightning.py` として保存する（クローンでは `docs/_snippets/tiny_lightning.py`）。例はこのファイルをインポートする。自分の `LightningModule` と `Trainer` を使うときは、これを置き換える。

```{literalinclude} ../../_snippets/tiny_lightning.py
:language: python
```

公式の Lightning の `imagenet.py` のサンプルは、実際のスクリプトで同じプラグインを使っており、`--jabara` フラグを持つ。コマンドと、追加している行の正確な内容は、クローンの [`scripts/integrations/pytorch_lightning`](https://github.com/iamtatsuki05/jabara/blob/main/scripts/integrations/pytorch_lightning/README_JA.md) を参照すること。

## プラグインを Trainer に渡す

`JabaraCheckpointIO` は、Lightning の `CheckpointIO` である。これを `plugins` に渡すと、Lightning が書くチェックポイントのファイルは、Lightning が選んだパスのまま、すべて Jabara のアーカイブになる。この例では、`ModelCheckpoint` がエポックごとに一つ書く。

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

ファイルには、Lightning が付けた `.ckpt` の名前がそのまま残る。これらは Jabara のアーカイブであり、`torch.load` で読むファイルではない。これらは `JabaraCheckpointIO` で読める。`jabara ls`、`jabara verify`、`jabara.container.Archive` も、ほかのアーカイブと同じようにこれらを開ける。

コンストラクタは `threads` と `assign` を受け取る。`threads` が 1 未満なら `ValueError` が発生する。`assign` は Assigner である（{doc}`choose-codecs` を参照）。このプラグインは、非可逆なテンソルを書かない。`allow_lossy` がなく、非可逆なコーデックを選ぶ Assigner を渡すと、保存が `LossyNotAllowedError` で失敗する。

`jabara.lightning` は、インポートするときに torch と Lightning をインポートするので、インポートするだけでも `lightning` extra が必要である。torch をインポートすることのないコアのモジュールとは、この点が異なる。

## 保存されるもの

プラグインは、Lightning から渡されたチェックポイントの辞書を保存する。この辞書には、モデルの重み、オプティマイザ状態、ループの状態、コールバックの状態が入っている。各テンソルは、役割を持つアーカイブの要素になる。

```{testcode}
from collections import Counter

from jabara.container import Archive

with Archive.open("checkpoints/epoch=1-step=8.ckpt") as archive:
    print(sorted(Counter(stat.meta.role for stat in archive.stats()).items()))
```

```{testoutput}
[('adam_m', 4), ('adam_v', 4), ('other', 1), ('step', 4), ('weight', 4)]
```

`state_dict` の下にあるテンソルは、役割が `weight` になる。残りは `OptimizerSchema` に従う。AdamW の一次モーメントと二次モーメントは `adam_m` と `adam_v` で、名前が未知のテンソルは `other` である。ここでの `other` のテンソルは、`ModelCheckpoint` が保持している `kth_value` である。テンソルの dtype、形状、ビットは変わらない。

テンソルでない値は、すべて単純な JSON の値か、それらの dict、list、tuple でなければならない。それ以外の値があると、保存は `UnsupportedStateError` を発生させ、チェックポイント内の場所を示す。このプラグインは pickle を使わない。`storage_options` には対応しておらず、渡すと `save_checkpoint` が `TypeError` を発生させる。

## 再開

プラグインを使わないときと同じように、パスを `fit` に渡す。アーカイブを読めるのはプラグインだけなので、プラグインを付けた `Trainer` を使う。

```{testcode}
resumed = make_trainer(JabaraCheckpointIO(), max_epochs=3)
resumed.fit(Regressor(), make_loader(), ckpt_path="checkpoints/epoch=1-step=8.ckpt")
print(resumed.current_epoch, resumed.global_step)
```

```{testoutput}
3 12
```

`load_checkpoint` は、保存された辞書を、すべてのテンソルをビット単位で同一にして返す。`map_location` には、`None`、文字列、`torch.device` を指定できる。`TorchCheckpointIO` が受け付ける dict や callable を指定すると、`ValueError` が発生する。このプラグインは unpickle を行わないので、`weights_only` は無視される。

## ローカルのパスのみ

プラグインが読み書きするのは、ローカルのファイルである。URL スキームを持つパス（`s3://`、`gs://`、`memory://`、`file://`）を渡すと、ファイルを読み書きする前に `ValueError` が発生する。そのため、`default_root_dir` や `ModelCheckpoint(dirpath=...)` がリモートの `Trainer` は、最初の保存で失敗する。`file://` のパスは、通常のパスとして書くこと。

```{testcode}
try:
    JabaraCheckpointIO().save_checkpoint({}, "s3://bucket/last.ckpt")
except ValueError as error:
    print(error)
```

```{testoutput}
s3://bucket/last.ckpt: JabaraCheckpointIO reads and writes local files only; pass a plain path
```
