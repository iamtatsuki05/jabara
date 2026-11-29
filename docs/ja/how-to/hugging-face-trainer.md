% translated-from: blob 6806c708bb81
# Hugging Face の Trainer で Jabara を使う

このガイドでは、Hugging Face の `Trainer` が保存するすべてのチェックポイントを圧縮する方法と、圧縮したチェックポイントから学習を再開する方法を説明する。前提は、学習スクリプトがあること、Jabara を `hf` extra 付きでインストールしてあることである（{doc}`../getting-started/installation` を参照）。Jabara が対応するのは、シングルプロセスの学習である。

例では、ランダムに初期化した小さな GPT-2 を CPU で学習する。どの例も数秒で終わる。次のファイルを `tiny_trainer.py` として保存する（クローンでは `docs/_snippets/tiny_trainer.py`）。例はこのファイルをインポートする。自分のスクリプトでは、これまでどおりに `TrainingArguments` と `Trainer` を作ればよい。

```{literalinclude} ../../_snippets/tiny_trainer.py
:language: python
```

公式の `run_clm.py` のサンプルは、実際のスクリプトで同じ呼び出しを行っており、`--jabara` フラグを持つ。コマンドと、追加している行の正確な内容は、クローンの [`scripts/integrations/transformers`](https://github.com/iamtatsuki05/jabara/blob/main/scripts/integrations/transformers/README_JA.md) を参照すること。

## すべてのチェックポイントを圧縮する

学習の前に、引数を検査し、`Trainer` を作って、Jabara をアタッチする。

```{testcode}
import jabara.hf
from tiny_trainer import make_arguments, make_trainer

args = make_arguments()
jabara.hf.check_arguments(args)
trainer = make_trainer(args)
jabara.hf.attach(trainer)
trainer.train()
```

`attach` が変更するのは、この `Trainer` のインスタンスだけである。保存のたびに、まず通常のチェックポイントを書く。`Trainer` 自身による古いチェックポイントのローテーションもここで行われる。次に Jabara が、モデルのファイル（`*.safetensors`）と `optimizer.pt` を、検証済みのアーカイブに置き換える。保存はアーカイブの書き込みが終わってから戻るので、学習が進んでいる間に、チェックポイントが半分だけ圧縮された状態になることはない。{doc}`../explanation/synchronous-save` を参照。

`attach` は `threads`、`assign`、`allow_lossy` を受け取る。`threads` は、ファイルのテンソルのチャンクを符号化するスレッドプールの大きさを決める。`assign` は Assigner である（{doc}`choose-codecs` を参照）。`allow_lossy=True` は、非可逆な Assigner に必要な明示的な許可である（{doc}`lossy` を参照）。

### Trainer を作る前に `check_arguments` を呼ぶ

`push_to_hub` が設定されていると、`Trainer(...)` は Hub のリポジトリを作る。この処理は、`attach` が設定を拒否できるようになる前に行われる。`jabara.hf.check_arguments(args)` は `TrainingArguments` だけから設定を拒否するので、何も作られない。`attach` に渡すのと同じ `threads` を渡すこと。`attach` は、同じ検査をもう一度行う。DeepSpeed と FSDP を拒否できるのは `attach` だけである。これらを報告するのは、構築済みの `Trainer` だけだからである。

## チェックポイントのディレクトリの中身

```{testcode}
import os

names = sorted(os.listdir("out/checkpoint-4"))
print([n for n in names if n.endswith(".jbr")])
print("model.safetensors" in names, "optimizer.pt" in names)
print("trainer_state.json" in names, "scheduler.pt" in names)
```

```{testoutput}
['model.safetensors.jbr', 'optimizer.pt.jbr']
False False
True True
```

重みとオプティマイザ状態はアーカイブになる。ほかのファイルは、`Trainer` が書いたままである。`trainer_state.json`、`scheduler.pt`、`rng_state.pth`、設定ファイルがこれに当たる。アーカイブの中身を確認するには、そのディレクトリに対して `jabara ls` または `jabara verify` を実行する。

Jabara は、ファイルを追加または削除した後、ディレクトリの更新時刻を元に戻す。`Trainer` は、チェックポイントをローテーションするとき、この時刻で並べ替える。そのため、Jabara によって、どのチェックポイントが最新に見えるかが変わることはない。

## 再開

最初の実行のときと同じように、再開する `Trainer` にも Jabara をアタッチする。

```{testcode}
before = sorted(os.listdir("out/checkpoint-2"))
resumed = make_trainer(make_arguments())
jabara.hf.attach(resumed)
resumed.train(resume_from_checkpoint="out/checkpoint-2")
print(resumed.state.global_step)
print(sorted(os.listdir("out/checkpoint-2")) == before)
```

```{testoutput}
4
True
```

`Trainer` は、`model.safetensors` と `optimizer.pt` を名前で開く。アタッチした `Trainer` は、読み込みのたびに、この二つのファイルをアーカイブの隣に復元し、元の読み込み処理を実行して、復元したファイルを削除する。アーカイブには手を触れないので、ディレクトリは再開前の状態のままである。

再開すると `There were missing keys in the checkpoint model loaded: ['lm_head.weight']` と表示される。このモデルは `lm_head.weight` を埋め込みと共有しているので、失われた重みはない。Jabara を使わない `Trainer` でも、同じ行が表示される。

`attach` なしで同じ呼び出しを行うと、ディレクトリに `model.safetensors` がないので失敗する。

```{testcode}
plain = make_trainer(make_arguments())
try:
    plain.train(resume_from_checkpoint="out/checkpoint-2")
except ValueError as error:
    print(error)
```

```{testoutput}
Can't find a valid checkpoint at out/checkpoint-2
```

## 最後に最良のモデルを読み込む

`load_best_model_at_end` に追加の手順は要らない。アタッチした `Trainer` は、`state.best_model_checkpoint` の重みを、読み込む前にそのアーカイブから復元する。

```{testcode}
args = make_arguments(
    "best", eval_strategy="steps", eval_steps=2, load_best_model_at_end=True, metric_for_best_model="loss"
)
best = make_trainer(args)
jabara.hf.attach(best)
best.train()
print(sorted(n for n in os.listdir(best.state.best_model_checkpoint) if n.endswith(".jbr")))
```

```{testoutput}
['model.safetensors.jbr', 'optimizer.pt.jbr']
```

## 中断した保存や再開からの復旧

保存の最中に `Exception`、`KeyboardInterrupt`、`SystemExit` が発生すると、各モデルファイルと `optimizer.pt` は、三つの形のいずれかで残る。ディスク上のアーカイブはすべて完全で検証済みであり、一時ファイルは残らない。

- **元のファイルだけがある。** アーカイブを書いている途中で中断した。この保存が書いたアーカイブは Jabara が削除したので、通常の `Trainer` でそのディレクトリを読み込める。
- **元のファイルとアーカイブが並んでいる。** すべてのアーカイブを書いて検証し終え、元のファイルを削除している途中で中断した。アーカイブは、`Trainer` が保存した元のファイルを符号化したものである。
- **アーカイブだけがある。** このファイルの削除は終わっている。通常の `Trainer` では、このディレクトリを読み込めない。Jabara が必要である。

同じディレクトリへの古い保存が、元のファイルの隣にアーカイブを残すこともある。そのアーカイブが元のファイルを符号化したものとは限らず、ディスク上の情報からは二つの場合を区別できない。

Jabara をアタッチした再開は、これらのどの状態も、`Trainer` が保存したとおりに読み込む。元のファイルがあればそれを、なければアーカイブを読む。再開そのものが中断した場合も、ディレクトリは見つけたときの状態のままにする。アーカイブと並んでいる元のファイルは、削除しない。

復旧するときは、元のファイルを `Trainer` が保存したファイルとみなし、ディレクトリをどのような状態にしたいかを選ぶ。

- ディレクトリを圧縮したままにするには、元のファイルと並んでいるアーカイブを削除して、もう一度圧縮する。古い保存が残した古いアーカイブも、これで置き換わる。
- Jabara なしでもディレクトリを読み込めるようにするには、元のファイルと並んでいるアーカイブを削除し、単独で残っているアーカイブを、そのディレクトリに対する `jabara decompress` で復元する。
- `Trainer` に任せるには、同じステップをもう一度保存する。保存は元のファイルを上書きし、最後にはチェックポイントが圧縮された状態になる。

次の例は、`optimizer.pt` をそのアーカイブの隣に復元して二つ目の状態を作り、ディレクトリをもう一度圧縮する。

```{testcode}
from jabara.files import SUFFIX, compress_dir, decompress_file

checkpoint = "out/checkpoint-4"
decompress_file(f"{checkpoint}/optimizer.pt{SUFFIX}", keep=True)
print(sorted(n for n in os.listdir(checkpoint) if n.startswith("optimizer")))
os.remove(f"{checkpoint}/optimizer.pt{SUFFIX}")
compress_dir(checkpoint)
print(sorted(n for n in os.listdir(checkpoint) if n.startswith("optimizer")))
```

```{testoutput}
['optimizer.pt', 'optimizer.pt.jbr']
['optimizer.pt.jbr']
```

電源断や `SIGKILL` のような強制終了では、後始末が行われない。`*.tmp` ファイルが残ることがあり、これは削除してよい。また、元のファイルすべての隣にアーカイブが残ることがある。再開では元のファイルが使われる。再開中にクラッシュすると、復元した元のファイルがアーカイブの隣に残ることがある。そのファイルは完全であり、後の再開で使われる。

ディレクトリに元のファイルとそのアーカイブが並んでいる間は、`jabara decompress` はそのディレクトリを拒否し、`jabara compress` も拒否する。先に、組になったファイルの一方を削除すること。

## 拒否される設定

`check_arguments` と `attach` は、次の設定に対して `ValueError` を発生させる。メッセージは次のとおりである。

```{testcode}
from unittest import mock

from transformers import TrainingArguments


def refusal(args, **kwargs):
    try:
        jabara.hf.check_arguments(args, **kwargs)
    except ValueError as error:
        print(error)


refusal(make_arguments("o"), threads=0)
refusal(make_arguments("o", push_to_hub=True, hub_strategy="checkpoint"))
with mock.patch.object(TrainingArguments, "world_size", new_callable=mock.PropertyMock, return_value=2):
    refusal(make_arguments("o"))  # a stand-in for a launch with two processes
```

```{testoutput}
threads must be at least 1, got 0
hub_strategy='checkpoint' uploads checkpoint folders in the background, which would race with compression; use 'every_save' or 'end'
jabara.hf supports single-process training only
```

`hub_strategy='all_checkpoints'` も、同じように拒否される。`attach` は、DeepSpeed と FSDP も拒否し、そのメッセージは `jabara.hf does not support DeepSpeed: it saves and loads sharded checkpoints itself` と `jabara.hf does not support FSDP: it saves and loads sharded checkpoints itself` である。どちらのエンジンも、分割した状態を独自の形式で保存し、独自のコードで読み込むので、`attach` がラップする読み込み処理は使われない。拒否はすべて、`attach` が何かを変更する前に行われる。

## 圧縮をやめる

`jabara.hf.detach(trainer)` は、`attach` が置き換えたメソッドを元に戻す。以後の保存は通常の保存になる。すでに圧縮したチェックポイントは圧縮されたままで、そこから再開するには Jabara のアタッチが必要である。

```{testcode}
stopped = make_trainer(make_arguments("stopped"))
jabara.hf.attach(stopped)
jabara.hf.detach(stopped)
stopped.train()
print(sorted(n for n in os.listdir("stopped/checkpoint-4") if n.startswith(("model", "optimizer"))))
```

```{testoutput}
['model.safetensors', 'optimizer.pt']
```

`attach` の後で、置き換えられた四つのメソッドのどれかをさらに置き換えていると、`detach` は `RuntimeError` を発生させ、何も変更しない。同じ `Trainer` に `attach` をもう一度呼ぶと、前の設定が置き換わる。

## 互換性

`jabara.hf` は、transformers が安定性を保証しない `Trainer` の非公開メソッドを四つ置き換え、チェックポイントのファイル名 `model*.safetensors` と `optimizer.pt` に依存している。テストの対象は transformers 5.20.2 と 5.24.1 である。これらのメソッドの名前やシグネチャを変えたリリースでは、`attach` が動かなくなる。
