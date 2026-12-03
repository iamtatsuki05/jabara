% translated-from: blob 64b44fe8d90d
# PyTorch Lightning で Jabara を使う

`JabaraCheckpointIO` を使うと、Lightning の `Trainer` のチェックポイントを Jabara のアーカイブとして保存し、そこから学習を再開できる。Jabara は `lightning` extra 付きでインストールする（{doc}`../getting-started/installation` を参照）。

例では、小さなモデルを CPU で学習する。例はこのファイルをインポートするので、`tiny_lightning.py` として保存しておく（クローンでは `docs/_snippets/tiny_lightning.py`）。実際には、このファイルの代わりに自分の `LightningModule` と `Trainer` を使う。

```{literalinclude} ../../_snippets/tiny_lightning.py
:language: python
```

[`scripts/integrations/pytorch_lightning`](https://github.com/iamtatsuki05/jabara/blob/main/scripts/integrations/pytorch_lightning/README_JA.md) は、Lightning の公式の `imagenet.py` のサンプルに、`--jabara` フラグを付けたときだけ有効になる形で同じプラグインを加えたものである。実行するコマンドと、加えた行も載せている。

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

ファイル名は `.ckpt` のままだが、中身は Jabara のアーカイブであり、`torch.load` で読むファイルではない。`JabaraCheckpointIO` はこれらを読める。`jabara ls`、`jabara verify`、`jabara.container.Archive` も、ほかのアーカイブと同じようにこれらを開ける。Lightning の呼び出しのうち二つは、これらを読めない（後の「アーカイブを読めるもの」を参照）。

コンストラクタは、`threads` と、Assigner である `assign` を受け取る（{doc}`choose-codecs` を参照）。`threads` が 1 未満なら `ValueError` が発生する。このプラグインには `allow_lossy` がなく、非可逆なテンソルを書くことはない。そのため、非可逆なコーデックを選ぶ Assigner を渡すと、保存が `LossyNotAllowedError` で失敗する。書くのは完全なアーカイブだけで、`JabaraCheckpointIO(delta="first")` は `ValueError` を発生させる。`ModelCheckpoint` は `last.ckpt` をその場で書き換え、順位の低いチェックポイントを任意の順序で削除するので、ベースを安全に残せない。差分を保存するには、{doc}`hugging-face-trainer` のアダプタを使うか、チェックポイントのディレクトリに `jabara compress --recursive --delta first` を実行する。

`jabara.lightning` をインポートすると torch と Lightning もインポートされるので、インポートだけでも `lightning` extra が必要である。コアのモジュールは torch をインポートしない。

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

`state_dict` の下にあるテンソルは、役割が `weight` になる。残りは `OptimizerSchema` に従う。AdamW の一次モーメントと二次モーメントは `adam_m` と `adam_v` で、名前が未知のテンソルは `other` である。ここでの `other` のテンソルは、`ModelCheckpoint` が保持している `kth_value` である。どのテンソルも、dtype、形状、ビットは変わらない。

テンソルでない値は、すべて単純な JSON の値か、それらの dict、list、tuple でなければならない。それ以外の値があると、保存は `UnsupportedStateError` を発生させる。このエラーは、チェックポイント内の場所を示す。このプラグインが書くアーカイブには pickle が入らない。`storage_options` には対応しておらず、渡すと `save_checkpoint` が `TypeError` を発生させる。

## 再開

いつもどおりパスを `fit` に渡す。アーカイブを読めるのはプラグインだけなので、プラグインを付けた `Trainer` を使う。

```{testcode}
resumed = make_trainer(JabaraCheckpointIO(), max_epochs=3)
resumed.fit(Regressor(), make_loader(), ckpt_path="checkpoints/epoch=1-step=8.ckpt")
print(resumed.current_epoch, resumed.global_step)
```

```{testoutput}
3 12
```

`load_checkpoint` は、保存した辞書を、どのテンソルもビット単位で同一のまま返す。`map_location` には、`None`、文字列、`torch.device` を指定できる。`TorchCheckpointIO` が受け付ける dict や callable を指定すると、`ValueError` が発生する。このプラグインは `weights_only` を無視する。プラグインが書いたアーカイブには pickle が入っておらず、torch のファイルのアーカイブは常に `weights_only=True` で読むからである。

## アーカイブを読めるもの

プラグインを付けた `Trainer` では、`ckpt_path` を渡した `Trainer.fit`、`validate`、`test`、`predict` は読み込みにプラグインを使うので、アーカイブを読める。Lightning の呼び出しのうち二つは、自分で `torch.load` を使ってファイルを開くので、アーカイブを読めない。

- `LightningModule.load_from_checkpoint(path)`。
- Lightning 2.5.5 以降の `LightningCLI` に、サブコマンドを問わず `--ckpt_path` を渡したとき。`LightningCLI` は、チェックポイントのハイパーパラメータをモデルの設定に統合するために、このファイルを読む。それより前のバージョンは、このファイルを読まない。

どちらも `UnpicklingError` が発生する。

```{testcode}
try:
    Regressor.load_from_checkpoint("checkpoints/epoch=1-step=8.ckpt")
except Exception as error:
    print(type(error).__name__)
```

```{testoutput}
UnpicklingError
```

推論用にモジュールを読み込むには、`load_state` でアーカイブを読み、その `state_dict` を読み込む。これはモデルの `state_dict` とビット単位で同一である。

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

`load_from_checkpoint` は、ファイルにあるハイパーパラメータからモデルを組み立て、ファイルオブジェクトも受け付ける。これを使うには、`load_state` が返した辞書をメモリ上のバッファに保存する。

```{testcode}
import io

buffer = io.BytesIO()
torch.save(state, buffer)
buffer.seek(0)
model = Regressor.load_from_checkpoint(buffer)
```

Lightning のどの呼び出しでも読める通常のチェックポイントが必要なら、アーカイブを復元する。`decompress_file` と `jabara decompress` が受け付けるのは `.jbr` で終わるパスだけなので、先にアーカイブをそのような名前にコピーする。復元したファイルの名前には `.jbr` が付かず、`LightningCLI` もこのファイルを読める。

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

プラグインが読み書きするのは、ローカルのファイルだけである。URL スキームを持つパス（`s3://`、`gs://`、`memory://`、`file://`）を渡すと、ファイルを読み書きする前に `ValueError` が発生する。`file://` のパスは、通常のパスとして書くこと。`default_root_dir` や `ModelCheckpoint(dirpath=...)` がリモートの `Trainer` は、最初の保存で失敗する。

```{testcode}
try:
    JabaraCheckpointIO().save_checkpoint({}, "s3://bucket/last.ckpt")
except ValueError as error:
    print(error)
```

```{testoutput}
s3://bucket/last.ckpt: JabaraCheckpointIO reads and writes local files only; pass a plain path
```

シンボリックリンクであるチェックポイントのパスや、ハードリンクが 2 つ以上あるファイルは、`TorchCheckpointIO` と同じように置き換える。プラグインは新しいアーカイブを書いてパスの上にリネームするので、その名前は通常のファイルになり、リンクが指していたファイルはデータを保つ。読み込みはリンクをたどる。

## ストラテジー

プラグインがチェックポイントを圧縮するのは、`Trainer` のストラテジーがチェックポイントをプラグインに渡したときだけである。Lightning 2.6 では、これはストラテジーによって決まる。

- **単一デバイスと、プロセス数を問わない DDP: 対応する。** `strategy="ddp"` では、チェックポイントを保存し削除するのはグローバルランク 0 のプロセスだけなので、二つのプロセスが同じアーカイブを書いたり削除したりすることはない。`strategy="ddp_spawn"`、`"ddp_fork"`、`"ddp_notebook"` では、ワーカを起動したプロセス（ランクを持たない）も、一時ファイルをプラグイン経由で読んで削除する。このファイルは、`fit` の終わりにワーカが学習済みの重みを渡すためのものである。`ckpt_path` で再開するときは、すべてのプロセスがアーカイブを読む。そのため、`TorchCheckpointIO` と同じく、アーカイブはすべてのプロセスが読めるファイルシステムに置く必要がある。CPU 上の 2 プロセスの DDP で、アーカイブから再開した学習は、中断しなかった学習と同じパラメータで終わる。
- **DeepSpeed、`FSDPStrategy(state_dict_type="sharded")`、`ModelParallelStrategy()`: 圧縮されない。** これらのストラテジーは、各チェックポイントをプラグインを通さずに独自のコードでディレクトリとして保存する。そのため、ディレクトリの中のファイルはアーカイブではない。`ModelParallelStrategy` は、既定の `save_distributed_checkpoint=True` でこの動作になる。
- **`FSDPStrategy(state_dict_type="full")` と `ModelParallelStrategy(save_distributed_checkpoint=False)`: 保存はされるが、再開できない。** `state_dict_type="full"` は `FSDPStrategy` の既定値なので、`strategy="fsdp"` もこれに当たる。これらのストラテジーは一つのファイルをプラグイン経由で保存するので、そのファイルはアーカイブになる。しかし読み戻すときは、プラグインを通さずに自分で読む（`FSDPStrategy` は Lightning の遅延読み込み、`ModelParallelStrategy` は `torch.load` を使う）ので、そのアーカイブを `ckpt_path` に渡した `fit` はエラーになる。「アーカイブを読めるもの」のとおりにアーカイブを先に復元し、復元したファイルから再開すること。

Lightning は、どのストラテジーが動いているかをプラグインに知らせない。そのため、プラグインは学習の前にストラテジーを拒否できず、ストラテジーが自分で書いたチェックポイントも見えない。プラグインが気づけるのは、`ModelCheckpoint` がそうしたディレクトリを削除するとき（たとえば `save_top_k` 個だけ残すため）だけである。このとき、プラグインは `TorchCheckpointIO` と同じくディレクトリを削除し、プロセスごとに一度だけ警告する。

```text
JabaraCheckpointIO removed a checkpoint directory, as Lightning's TorchCheckpointIO does. The training strategy saved it with its own code, not through the plugin, so its checkpoints are not compressed. See 'Strategies' in Jabara's PyTorch Lightning guide
```

チェックポイントを一度も削除しない学習では、警告は出ない。プラグインに任せる前に、ストラテジーを確認すること。
