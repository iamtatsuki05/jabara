% translated-from: blob 10536d1c53e3
# Hugging Face の Trainer で Jabara を使う

Jabara は、Hugging Face の `Trainer` が保存するすべてのチェックポイントを圧縮し、そこから学習を再開できるようにする。Jabara は、1 プロセスの学習と、複数プロセスによる分散データ並列学習に対応する（後述の「複数プロセス」を参照）。Jabara は `hf` extra 付きでインストールする（{doc}`../getting-started/installation` を参照）。

例では、ランダムに初期化した小さな GPT-2 を CPU で学習する。例はこのファイルをインポートするので、`tiny_trainer.py` として保存しておく（クローンでは `docs/_snippets/tiny_trainer.py`）。自分のスクリプトの `TrainingArguments` と `Trainer` は、そのままでよい。

```{literalinclude} ../../_snippets/tiny_trainer.py
:language: python
```

[`scripts/integrations/transformers`](https://github.com/iamtatsuki05/jabara/blob/main/scripts/integrations/transformers/README_JA.md) は、公式の `run_clm.py` のサンプルに、`--jabara` フラグを付けたときだけ有効になる形で同じ呼び出しを加えたものである。実行するコマンドと、加えた行も載せている。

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

`attach` が変更するのは、この `Trainer` のインスタンスだけである。保存のたびに、まず通常のチェックポイントが書かれる。`Trainer` による古いチェックポイントのローテーションも、ここに含まれる。そのあと Jabara が、モデルのファイル（`*.safetensors`）と `optimizer.pt` を検証済みのアーカイブに置き換える。保存はアーカイブを書き終えてから戻るので、半分だけ圧縮されたチェックポイントを残したまま学習が先に進むことはない（{doc}`../explanation/synchronous-save` を参照）。

`attach` は `threads`、`assign`、`allow_lossy` も受け取る。`threads` は、チャンクを符号化するスレッドプールの大きさを決める。`assign` は Assigner であり（{doc}`choose-codecs` を参照）、非可逆な Assigner を使うには `allow_lossy=True` が必要である（{doc}`lossy` を参照）。

### Trainer を作る前に `check_arguments` を呼ぶ

`push_to_hub` を設定していると、`Trainer(...)` は、`attach` が設定を拒否できる時点より前に Hub のリポジトリを作る。`jabara.hf.check_arguments(args)` は `TrainingArguments` だけを見て、何かが作られる前に設定を拒否する。`attach` に渡すのと同じ `threads` を渡す。`attach` も同じ検査をもう一度行う。DeepSpeed と FSDP を拒否できるのは `attach` だけである。これらを報告するのは、作り終えた `Trainer` だけだからである。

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

重みとオプティマイザ状態はアーカイブになる。`save_pretrained` が重みを複数のファイル（`model-00001-of-00002.safetensors` など）に分けたモデルでは、ファイルごとにアーカイブができ、`model.safetensors.index.json` はそのまま残る。ほかのファイル、つまり `trainer_state.json`、`scheduler.pt`、`rng_state.pth`、設定ファイルは、`Trainer` が書いたままである。アーカイブの中身を確認するには、ディレクトリに対して `jabara ls` か `jabara verify` を実行する。

Jabara は、ファイルを追加または削除したあと、ディレクトリの更新時刻を元に戻す。`Trainer` はこの時刻を基準にチェックポイントをローテーションするので、どのチェックポイントが最新に見えるかは Jabara によって変わらない。

## 再開

再開する `Trainer` にも Jabara をアタッチする。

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

`Trainer` は、`model.safetensors`（または `model.safetensors.index.json` が挙げるファイル）と `optimizer.pt` を名前で開く。アタッチした `Trainer` は、読み込みのたびにこれらをアーカイブの隣に復元し、元の読み込み処理を実行してから削除する。アーカイブには手を付けず、ディレクトリは最後には元の状態に戻る。

再開すると、Jabara を使わない場合と同じように `There were missing keys in the checkpoint model loaded: ['lm_head.weight']` と表示される。このモデルは `lm_head.weight` を埋め込みと共有しているので、失われた重みはない。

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

`load_best_model_at_end` には、追加の手順は要らない。アタッチした `Trainer` は、`state.best_model_checkpoint` の重みを読み込む前に、そのアーカイブから復元する。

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

保存の最中に `Exception`、`KeyboardInterrupt`、`SystemExit` が発生すると、各モデルファイルと `optimizer.pt` は、次の三つの状態のどれかで残る。ディスク上のアーカイブはどれも完全で検証済みであり、一時ファイルは残らない。

- **元のファイルだけがある。** アーカイブを書いている途中で中断した。この保存のアーカイブは Jabara が削除したので、Jabara を使わない `Trainer` でもディレクトリを読み込める。
- **元のファイルとアーカイブが並んでいる。** すべてのアーカイブを書いて検証したあと、元のファイルを削除している途中で中断した。アーカイブは元のファイルを符号化したものである。
- **アーカイブだけがある。** 元のファイルは削除済みである。ディレクトリを読み込めるのは、Jabara をアタッチした `Trainer` だけである。

同じディレクトリへの以前の保存が、元のファイルの隣にアーカイブを残していることもある。そのアーカイブが元のファイルを符号化したものとは限らない。ファイル名からは二つの場合を区別できないが、ディレクトリに `jabara compress --dry-run --keep` を実行すれば、何も変更せずに、そのようなアーカイブをメモリ上で復元して元のファイルと比べるので、区別できる（後述）。

Jabara をアタッチした再開は、元のファイルがあればそれを、なければアーカイブを読む。再開が中断した場合も、ディレクトリは再開前の状態のままにし、アーカイブと並んでいる元のファイルは削除しない。

復旧するときは、元のファイルを `Trainer` が保存したファイルとみなし、次のどれかを選ぶ。

- ディレクトリを圧縮したままにするには、元のファイルと並んでいるアーカイブをそれぞれ削除してから、もう一度圧縮する。以前の保存が残した古いアーカイブも、これで置き換わる。
- Jabara なしでもディレクトリを読み込めるようにするには、元のファイルと並んでいるアーカイブをそれぞれ削除する。そのあと、ディレクトリに対して `jabara decompress` を実行し、残ったアーカイブを復元する。
- `Trainer` に任せるには、同じステップをもう一度保存する。保存は元のファイルを上書きし、最後にはチェックポイントが圧縮された状態になる。

次の例は、`optimizer.pt` をアーカイブの隣に復元して二つ目の状態を作る。そのあとアーカイブを削除し、ディレクトリをもう一度圧縮する。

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

電源断や `SIGKILL` のような強制終了では、後始末が行われない。削除してよい `*.tmp` ファイルが残ることがあり、元のファイルすべての隣にアーカイブが残ることもある。再開では元のファイルが使われる。再開中にクラッシュすると、復元した元のファイルがアーカイブの隣に残ることがある。そのファイルは完全であり、次の再開で使われる。

ディレクトリに元のファイルとそのアーカイブが並んでいる間は、`jabara decompress` と、`--keep` を付けない `jabara compress` はそのディレクトリを拒否する。`jabara compress --keep` は代わりに組ごとに確かめる。アーカイブから元のファイルが戻る組はそのまま残し、それ以外の組は、分かったことと取るべき手順を示して拒否する（{doc}`../reference/cli` を参照）。終了ステータス 0 で終われば、アーカイブの隣にあるモデルのファイルと `optimizer.pt` はどれもアーカイブと照合済みで、それを削除しても失うものはない。

## チェックポイントを差分として保存する

`delta="first"` は、各チェックポイントを、その実行で完全に圧縮されている最も古い以前のチェックポイント、つまり最初のものとの差分として保存する。

```text
jabara.hf.attach(trainer, delta="first")
```

- `save_total_limit` は引き続き働くが、ベースは残る。残るチェックポイントがベースとして必要とするチェックポイントは、削除されず、上限に数えられる。`save_total_limit=2` なら、実行は最初のチェックポイントと最新のチェックポイントを残す。このモードでは、アダプタがチェックポイントの回転を自分で行い、`Trainer` と同じく最新のものと最良のものを残す。
- `save_total_limit=1` は `ValueError` で拒否される。この上限では、学習の最後に `Trainer` が最良のもの以外のチェックポイントをすべて削除し、ベースも消えるからである。
- 再開と `load_best_model_at_end` は、`jabara decompress --recursive` と同じく、ベースを隣のチェックポイントのディレクトリの中からインデックスの CRC-32 で見つける。欠けているか、あっても壊れていれば、何も復元する前に `BaseMismatchError` で止まり、そのベースを挙げる。
- シンボリックリンクであるチェックポイントのディレクトリは、ベースには使わない。再開はそのリンクの先を探さないからである。ローテーションもそれを削除せず、`save_total_limit` にも数えない。その隣の保存は、全体を書くか、別のチェックポイントとの差分になる。ローテーションは、チェックポイントのディレクトリの外（そのようなリンクの先や、実行のディレクトリ自身）にある差分アーカイブが必要とするチェックポイントも残す。
- ローテーションがベースを削除するのは、それに対して書いた差分アーカイブのすべてが、代わりに復元できるコピーを読むときに限る。確かめるため、そのコピーは全体を復号する。差分が先に読むコピー（`run/backup` にあるものなど）のデータが壊れていると、そのコピーを移動するまで、ベースは `save_total_limit` を超えて残る。警告は出ない。
- ベースのアーカイブが壊れたチェックポイントは、残すチェックポイントがそれとの差分である間はローテーションでも残り、ベースには使われない。次の保存は、全体を書くか、別のチェックポイントとの差分になる。インデックスは開けるがチャンクの一部を復号できないベースは、保存の途中で初めてわかる。そのときそのチェックポイントは全体を書き、ベースを挙げた `DamagedBaseWarning` を出して、学習を続ける。その後の保存は、別のチェックポイントとの差分になる。この警告は学習のプロセスごとに一度出る。再開した学習は、最初の保存でそのベースをもう一度試し、そのチェックポイントも全体を書いて、もう一度警告する。
- 保存が中断されたあとのチェックポイントは、元のファイルを持ち、ベースにはならない。次の保存は完全な形か、もっと古いチェックポイントとの差分で書かれ、中断された保存は何も削除しない。
- 最初のチェックポイントを自分で削除したり移動したりしないこと。あるのは `"first"` だけである。連鎖にすると、どの上限でも回転できないほどすべてのチェックポイントを残すことになる。

## 複数プロセス

`torchrun` や `accelerate launch` で起動する分散データ並列学習では、ほかの呼び出しは要らない。どのプロセスもスクリプトを実行するので、どのプロセスも `check_arguments` と `attach` を呼ぶ。確かめたのは、1 台のマシンの 2 プロセスを `torchrun` で起動し、CPU と gloo バックエンドを使った場合である。

- `Trainer` がファイルの書き込みを許すプロセス（`args.should_save`、グローバルランク 0 のプロセス）が、`Trainer` の保存のあとに各チェックポイントを圧縮し、古いチェックポイントを回転する。`delta="first"` でも同じである。ほかのプロセスは、アーカイブを書くことも、復元することも、削除することもない。
- 再開と `load_best_model_at_end` では、どのプロセスもチェックポイントを読む。プロセス 0 がファイルを復元し、どのプロセスもその完了を待ち、どのプロセスもファイルを読み込み、もう一度全員を待ってから、プロセス 0 が復元したファイルを削除する。
- そのため出力ディレクトリは、あるプロセスが書いたファイルが、書いた直後からほかのプロセスに見えるファイルシステムに置く必要がある。そうでないと、復元したファイルがまだ見えないプロセスが、プロセス 0 は復元したのに、プロセス 0 がファイルを復元しなかったと述べる `JabaraError` を発生させる。
- プロセス 0 がチェックポイントを圧縮している間、ほかのプロセスは次の学習ステップでそれを待つ。`ddp_timeout`（既定値は 1800 秒）より長く待ったプロセスは、エラーで止まる。`Trainer` の保存と 1 つのチェックポイントの圧縮を合わせてそれより長くかかりうるなら、`TrainingArguments` の `ddp_timeout` を大きくする。
- プロセス 0 がアーカイブを復元できない場合（たとえば壊れている場合）、プロセス 0 はそのエラーを発生させ、ほかのプロセスは、プロセス 0 がファイルを復元しなかったことを述べる `JabaraError` を発生させる。どのプロセスも何も読み込まない。
- あるプロセスで `Trainer` 自身の読み込みが失敗した場合、そのプロセスは、ほかのプロセスが読み込みを終えたあとでエラーを発生させ、`torchrun` が残りのプロセスを止める。
- 読み込みの途中でプロセスが落ちた場合、ほかのプロセスは、ランチャーに止められるまで、または `ddp_timeout` が過ぎるまで待つ。`torchrun` は 1 つのプロセスが失敗するとすぐに止める。`srun` のように止めないランチャーでは `ddp_timeout` まで待つことになり、GPU の NCCL バックエンドでは、落ちたプロセスにそのときまで気づかないことがある。このとき、復元したファイルがアーカイブの横に残ることがある。これは中断した再開が残す状態と同じであり（前述の「中断した保存や再開からの復旧」を参照）、次の再開はそのファイルを使う。
- 自分のホスト名の名前解決や、自分のアドレスの逆引きが遅いマシンでは、Jabara の有無にかかわらず、起動がその問い合わせを待つ。`torchrun` は起動時と終了時に問い合わせ、各プロセスはランチャーのストアに接続するときに問い合わせる。学習は数秒で終わるのに、起動に数分かかるのがその症状である。GitHub Actions の macOS ランナでは、この問い合わせが 1 回ごとに 35 秒かかった。リゾルバが `/etc/hosts` より先に mDNSResponder に問い合わせ、そこでは mDNSResponder が応答しなかったためである。`/etc/sysinfo.conf` に `host: cache file mdns`、`addrinfo: cache file mdns`、`nameinfo: cache file mdns` を書き、環境変数 `SYSINFO_CONF_ENABLE=1` を設定すると、問い合わせは `/etc/hosts` からすぐに答えられ、2 プロセスの起動は 320 秒ではなく 8〜21 秒になった。
- 複数プロセスでの `save_on_each_node=True` は拒否される。ノードが共有するファイルシステムでは、2 つのプロセスが同じチェックポイントを圧縮してしまうからである。
- `torch.nn.DataParallel` で複数の GPU を使う 1 つのプロセスは単一のプロセスであり、アダプタも 1 プロセスとして扱う。GPU では確かめていない。

確かめていないもの：複数のマシン、ネットワークファイルシステム、NCCL バックエンドでの GPU、マシンごとに別のディスクを使う構成、`torchrun` 以外のランチャー、Windows（Windows 版の PyTorch では `torchrun` が起動しない）、`ddp_timeout` に迫るほど大きなチェックポイント。なお CPU では、5.18 より前の transformers は、Jabara の有無にかかわらず、複数プロセスの学習を再開できない。`Trainer` が `optimizer.pt` をデバイス `cpu:0` に読み込もうとし、torch がそれを拒否するからである。そのため、これらのリリースでは 2 プロセスの再開を確かめていない。

## 拒否される設定

`check_arguments` と `attach` が発生させる `ValueError` のメッセージは、次のとおりである。

```{testcode}
from unittest import mock

from transformers import TrainingArguments
from transformers.training_args import ParallelMode


def refusal(args, **kwargs):
    try:
        jabara.hf.check_arguments(args, **kwargs)
    except ValueError as error:
        print(error)


refusal(make_arguments("o"), threads=0)
refusal(make_arguments("o", push_to_hub=True, hub_strategy="checkpoint"))
# Stand-ins for a launch with two processes: by torchrun, and on TPU.
two = mock.patch.object(TrainingArguments, "world_size", new_callable=mock.PropertyMock, return_value=2)
for mode in (ParallelMode.DISTRIBUTED, ParallelMode.TPU):
    with two, mock.patch.object(TrainingArguments, "parallel_mode", new_callable=mock.PropertyMock, return_value=mode):
        refusal(make_arguments("o", save_on_each_node=True))
```

```{testoutput}
threads must be at least 1, got 0
hub_strategy='checkpoint' uploads checkpoint folders in the background, which would race with compression; use 'every_save' or 'end'
jabara.hf does not support save_on_each_node with more than one process: on a file system that the nodes share, two processes would compress the same checkpoint
jabara.hf supports more than one process only in distributed data-parallel training (torchrun or accelerate launch), not with parallel_mode='tpu'
```

`hub_strategy='all_checkpoints'` も、同じように拒否される。`attach` は DeepSpeed と FSDP も拒否し、メッセージはそれぞれ `jabara.hf does not support DeepSpeed: it keeps the model and optimizer state in a global_step* folder inside the checkpoint, which the adapter neither compresses nor restores` と `jabara.hf does not support FSDP: it saves the optimizer state as optimizer.bin or in a torch.distributed.checkpoint folder, which the adapter does not restore` である。アダプタが扱うのは、チェックポイントのディレクトリの直下にあるファイルだけである。`Trainer` の引数で FSDP を使うときの既定である完全な state dict では、`optimizer.bin` は圧縮されるが復元されず、再開はオプティマイザとスケジューラの状態を読まないまま、エラーも出さずに続行してしまう。XLA 上の FSDP は `jabara.hf does not support FSDP on XLA` で拒否される。`attach` は、テンソル並列、コンテキスト並列、シーケンス並列や、`from_pretrained` に渡した `distributed_config` でプロセスに分割したモデルも拒否し、メッセージは `jabara.hf does not support a model split over its processes (tensor, context, or sequence parallelism, or a distributed_config): only one process compresses and restores` である。拒否はすべて、`attach` が何かを変更する前に行われる。

## 圧縮をやめる

`jabara.hf.detach(trainer)` は `attach` が置き換えたメソッドを元に戻すので、以後の保存は通常の保存になる。すでに圧縮したチェックポイントは圧縮されたままであり、そこから再開するには、引き続き Jabara のアタッチが必要である。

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

`attach` のあとで、置き換えられた四つのメソッドのどれかをさらに置き換えていると、`detach` は `RuntimeError` を発生させ、何も変更しない。同じ `Trainer` に `attach` をもう一度呼ぶと、前の設定が置き換わる。

## 互換性

`jabara.hf` は `Trainer` の非公開メソッドを四つ置き換える。transformers は、これらのメソッドの安定性を保証していない。また、チェックポイントのファイル名 `model*.safetensors` と `optimizer.pt` に依存している。テストの対象は、`hf` extra が許す最も古い transformers 5.10.1 と、5.20.2、5.24.1 である。これらのメソッドのどれかについて名前やシグネチャを変えたリリースでは、`attach` が動かなくなる。
