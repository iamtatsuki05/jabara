% translated-from: blob 09572528e829
# Hugging Face Trainer

Jabara は Hugging Face の `Trainer` が保存するチェックポイントを圧縮する。圧縮済みのチェックポイントから学習を再開できる。1 プロセスの学習と、複数プロセスによる分散データ並列学習に対応する（後述の「複数プロセス」を参照）。

例を実行する前に、Jabara を `hf` extra 付きでインストールする（{doc}`../getting-started/installation` を参照）。

以下の例では、ランダムに初期化した小さな GPT-2 モデルを CPU で学習する。例からインポートできるよう、次のファイルを `tiny_trainer.py` として保存する（リポジトリのクローンでは `docs/_snippets/tiny_trainer.py`）。自分のコードでは、既存の `TrainingArguments` と `Trainer` をそのまま使える。

```{literalinclude} ../../_snippets/tiny_trainer.py
:language: python
```

完全な学習スクリプトの例は、[`scripts/integrations/transformers`](https://github.com/iamtatsuki05/jabara/blob/main/scripts/integrations/transformers/README_JA.md) にある。公式の `run_clm.py` に `--jabara` フラグ付きで同じ呼び出しを加えたもので、実行コマンドと変更箇所を示している。

## すべてのチェックポイントを圧縮する

`train()` を呼ぶ前に、引数を検査し、`Trainer` を作って、Jabara をアタッチする。

```{testcode}
import jabara.hf
from tiny_trainer import make_arguments, make_trainer

args = make_arguments()
jabara.hf.check_arguments(args)
trainer = make_trainer(args)
jabara.hf.attach(trainer)
trainer.train()
```

`attach` が変更するのは、渡した `Trainer` インスタンスだけである。保存のたびに、まず `Trainer` が通常のチェックポイントを書き出し、古いチェックポイントのローテーションを実行する。そのあと Jabara が、モデルの重みファイル（`*.safetensors`）と `optimizer.pt` を検証済みのアーカイブに置き換える。保存処理は、すべてのアーカイブを書き出して検証するまで待機する。学習はチェックポイントの圧縮が完了してから進む（{doc}`../explanation/synchronous-save` を参照）。

`attach` は `threads`、`assign`、`allow_lossy` も受け取る。`threads` はチャンクを符号化するスレッドプールの大きさを決める。`assign` にはコーデックを選ぶための Assigner を渡す（{doc}`choose-codecs` を参照）。非可逆な Assigner を渡すときは、`allow_lossy=True` も指定する必要がある（{doc}`lossy` を参照）。

### Trainer を作る前に `check_arguments` を呼ぶ

`push_to_hub` を有効にしていると、`attach` が非対応の設定を拒否する前に `Trainer(...)` が Hub リポジトリを作ってしまう。先に `jabara.hf.check_arguments(args)` を呼ぶ。これで、リポジトリを作る前に `TrainingArguments` の不備を検出できる。`attach` に渡す予定の `threads` と同じ値を渡す。`attach` も同じ検査を繰り返すほか、作成済みの `Trainer` でなければ検出できない DeepSpeed と FSDP の検査を行う。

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

モデルの重みとオプティマイザ状態は `.jbr` アーカイブとして保存される。`save_pretrained` がモデルを `model-00001-of-00002.safetensors` のような複数ファイルに分割した場合、Jabara は分割ファイルごとにアーカイブを一つ作り、`model.safetensors.index.json` は変更しない。`trainer_state.json`、`scheduler.pt`、`rng_state.pth` や設定ファイルなどのメタデータは、`Trainer` が書き出したまま残る。アーカイブを確認するには、チェックポイントのディレクトリに対して `jabara ls` または `jabara verify` を実行する。

ファイルを追加・削除したあと、Jabara はチェックポイントのディレクトリの更新時刻を元に戻す。`Trainer` は更新時刻を使って古いチェックポイントをローテーションするため、どのチェックポイントが最新とみなされるかは変わらない。

## 再開

圧縮済みのチェックポイントから再開するときも、事前に `Trainer` へ Jabara をアタッチする。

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

チェックポイントを読み込む際、`Trainer` は `model.safetensors`（または `model.safetensors.index.json` に載っている分割ファイル）と `optimizer.pt` をファイル名で開く。アタッチされたアダプタは、それらのファイルをアーカイブの隣へ一時的に復元し、元の読み込み処理を実行したあとで復元ファイルを削除する。アーカイブには手を付けないため、ディレクトリは元の状態に戻る。

再開時には、Jabara を使わないときと同じく `There were missing keys in the checkpoint model loaded: ['lm_head.weight']` と表示される。このモデルは `lm_head.weight` を入力埋め込みと共有しているため、重みは失われていない。

`attach` を呼ばずに再開しようとすると、`model.safetensors` が見つからず失敗する。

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

`load_best_model_at_end` に追加の手順は要らない。アタッチされた `Trainer` は、`state.best_model_checkpoint` から重みを読み込む前に、アーカイブからファイルを復元する。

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

保存中に `Exception`、`KeyboardInterrupt`、`SystemExit` が起きると、各モデルファイルと `optimizer.pt` は次の三つの状態のどれかで残る。ディスク上に残るアーカイブはすべて完全かつ検証済みであり、一時ファイルは残らない。

- **元のファイルだけがある。** Jabara がアーカイブを書き出している途中で中断した状態である。Jabara はその保存で作った途中のアーカイブを削除しているため、Jabara なしの通常の `Trainer` でディレクトリを読み込める。
- **元のファイルとアーカイブの両方がある。** すべてのアーカイブを書き出して検証したあと、元のファイルを削除している途中で中断した状態である。アーカイブの中身は元のファイルと一致している。
- **アーカイブだけがある。** 元のファイルは削除済みである。このディレクトリを読み込めるのは、Jabara をアタッチした `Trainer` だけである。

### 古いアーカイブがないか確認する

同じディレクトリへ以前行った保存によって、新しい元のファイルの隣に古いアーカイブが残っている場合もある。この場合、アーカイブは古くなっており、元のファイルと一致しないことがある。ファイル名だけでは古いアーカイブと中断した保存を区別できない。ディレクトリに対して `jabara compress --dry-run --keep` を実行する。各アーカイブをメモリ上で復元し、元のファイルと比較できる。ディスク上のファイルは変更しない。

Jabara をアタッチして再開するとき、アダプタは元のファイルがあればそれを読み込み、なければアーカイブを読み出す。再開が途中で中断してもディレクトリは元の状態のまま保たれ、アーカイブの隣にある元のファイルが削除されることはない。

### 復旧方法を選ぶ

中断したディレクトリを復旧するときは、元のファイルを `Trainer` が保存した正しい版とみなし、次のいずれかを選ぶ。

- チェックポイントを圧縮したままにするなら、元のファイルの隣にあるアーカイブをすべて削除してから、ディレクトリをもう一度圧縮する。以前の保存が残した古いアーカイブも、これで置き換わる。
- Jabara なしで読み込める状態にするなら、元のファイルの隣にあるアーカイブをすべて削除し、ディレクトリに対して `jabara decompress` を実行して残りのアーカイブを復元する。
- `Trainer` に自動で復旧させるなら、同じステップをもう一度保存する。新しい保存で元のファイルが上書きされ、チェックポイントが圧縮された状態で完了する。

次の例では、`optimizer.pt` をアーカイブの隣に復元して二つ目の状態を再現し、アーカイブを削除してからディレクトリをもう一度圧縮する。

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

### 強制終了した場合

電源断や `SIGKILL` のような強制終了では、後始末が実行されない。削除してよい `*.tmp` ファイルや、元のファイルの隣に並んだアーカイブが残ることがある。次回の再開では元のファイルが使われる。再開中に強制終了すると、完全に復元された元のファイルがアーカイブの隣に残ることがあり、次の再開ではそのファイルが使われる。

ディレクトリ内に元のファイルとそのアーカイブが並んでいる間は、`jabara decompress` と `--keep` なしの `jabara compress` は実行を拒否する。`jabara compress --keep` は組ごとに検査を行う。アーカイブを復元すると元のファイルと一致する組はそのまま残し、一致しない組は原因と対処法を示して拒否する（{doc}`../reference/cli` を参照）。`jabara compress --keep` が終了ステータス 0 で完了すれば、アーカイブの隣にあるすべてのモデルファイルと `optimizer.pt` はアーカイブと一致すると検査済みであるため、元のファイルを削除してもデータは失われない。

## チェックポイントを差分として保存する

`delta="first"` を渡すと、各チェックポイントはその学習で最も古い完全圧縮済みのチェックポイント（通常は最初のチェックポイント）との差分として保存される。

```text
jabara.hf.attach(trainer, delta="first")
```

### 保存数と再開の条件

- `save_total_limit` は引き続き保存数の上限として働き、ベースとなるチェックポイントも上限に数えられる。残っているチェックポイントからベースとして参照されるチェックポイントは削除されない。たとえば `save_total_limit=2` の場合、最初のチェックポイントと最新のチェックポイントが残る。このモードではアダプタがチェックポイントのローテーションを担い、`Trainer` と同じく最新と最良のチェックポイントを残す。
- `save_total_limit=1` を指定すると `ValueError` が発生する。学習終了時に `Trainer` が最良以外のチェックポイントをすべて削除するため、ベースも消えてしまうからである。
- 再開時と `load_best_model_at_end` の実行時、Jabara は `jabara decompress --recursive` と同じく、同じ階層のチェックポイントのディレクトリからインデックスの CRC-32 が一致するベースを探す。ベースが欠けているか壊れている場合は、何も復元せずに `BaseMismatchError` で停止し、該当するベースの名前を示す。
### ベースのコピーとシンボリックリンク

- シンボリックリンクであるチェックポイントのディレクトリはベースに使われない。再開時にシンボリックリンクをたどらないためである。ローテーションはシンボリックリンクを削除せず、`save_total_limit` にも数えない。シンボリックリンクの隣に保存するチェックポイントは、完全なアーカイブとして書くか、別の通常のチェックポイントとの差分にする。また、通常のチェックポイントのディレクトリの外（シンボリックリンクの先や学習の実行ディレクトリ直下など）にある差分アーカイブがベースとして必要とするチェックポイントも、ローテーションでは削除しない。
- ローテーションがベースを削除するのは、そのベースを参照するすべての差分アーカイブが、代わりに別の正常なコピーを読み出せるときだけである。Jabara は代替コピーの全体を復号し、壊れていないことを確かめる。もし差分アーカイブが先に読む場所（`run/backup` など）に壊れたコピーがあると、その壊れたコピーを退避するまで、ローテーションは警告を出さずに元のベースを `save_total_limit` を超えて保持する。
### 破損したベースと中断した保存

- ベースのアーカイブが壊れている場合、依存するチェックポイントが残っている間はローテーションでもそのベースを保持し、新しい保存のベースには使わない。以降の保存は完全なアーカイブとして書くか、別の正常なチェックポイントとの差分にする。インデックスは読めるがチャンクが壊れているベースは、保存の途中で初めて検出される。その場合、保存中のチェックポイントは完全なアーカイブとして書き出し、ベースの名前を示す `DamagedBaseWarning` を出して学習を続ける。次の保存からは別のベースを使う。この警告は学習プロセスごとに一度だけ出る。学習を再開すると、最初の保存でそのベースをもう一度試し、完全なアーカイブとして書いて再度警告を出す。
- 保存が中断されたチェックポイントは元のファイルのまま残るため、ベースにはなれない。次の保存は完全なアーカイブとして書くか、より古い圧縮済みチェックポイントとの差分にし、中断した保存が何かを削除することはない。
- 最初のチェックポイントを自分で削除したり移動したりしないこと。対応するモードは `"first"` のみである。差分の連鎖を許すと、ローテーションで連鎖内のすべてのチェックポイントを残さなければならなくなるためである。

## 複数プロセス

`torchrun` や `accelerate launch` で起動する分散データ並列学習では、Jabara の追加呼び出しは要らない。すべてのプロセスがスクリプトを実行し、`check_arguments` と `attach` を呼ぶ。この動作は、1 台のマシン上で `torchrun` を使い、CPU と gloo バックエンドの 2 プロセスで検証している。

### プロセス間の保存と復元

- チェックポイントの書き込みを許可されたプロセス（`args.should_save`、グローバルランク 0）だけが、`Trainer` の保存後にチェックポイントを圧縮し、古いチェックポイントをローテーションする。`delta="first"` の場合も同じである。ほかのプロセスはアーカイブの書き込み、復元、削除を行わない。
- 再開時と `load_best_model_at_end` では、すべてのプロセスがチェックポイントを読み込む。まずプロセス 0 がファイルを復元する。全プロセスが復元完了を待ってから読み込む。全プロセスの読み込みが終わると、プロセス 0 が復元ファイルを削除する。
- 出力ディレクトリは、あるプロセスが書いたファイルが即座にほかのプロセスからも見えるファイルシステムに置く必要がある。そうでない場合、復元ファイルがまだ見えないプロセスが、実際にはプロセス 0 が復元を終えているにもかかわらず、復元されなかったと報告する `JabaraError` を発生させる。
- プロセス 0 がチェックポイントを圧縮している間、ほかのプロセスは次の学習ステップで待機する。待機時間が `ddp_timeout`（既定値は 1800 秒）を超えるとエラーで終了する。チェックポイント 1 回分の保存と圧縮がこの時間を超える可能性があるなら、`TrainingArguments` で `ddp_timeout` を増やす。
### 再開中のエラー

- アーカイブの破損などでプロセス 0 が復元に失敗すると、プロセス 0 は原因のエラーを発生させ、ほかのプロセスはプロセス 0 がファイルを復元しなかったと報告する `JabaraError` を発生させる。中途半端な状態を読み込むプロセスはない。
- あるプロセスで `Trainer` 自身の読み込み処理が失敗すると、ほかのプロセスが読み込みを終えたあとでそのプロセスがエラーを発生させ、`torchrun` が残りのプロセスを停止する。
- 読み込み中にプロセスが落ちると、残ったプロセスはランチャが停止するか `ddp_timeout` が経過するまで待機する。`torchrun` は 1 プロセスが失敗すると即座に全体を停止する。`srun` のように即座に止めないランチャでは `ddp_timeout` まで待ち続け、GPU の NCCL バックエンドではその時点まで停止に気づかないことがある。このあと、復元したファイルがアーカイブの隣に残る場合がある。これは前述の「中断した保存や再開からの復旧」で説明した再開中断時と同じ状態であり、次回の再開ではそのファイルが使われる。
### 起動が遅い場合

- ホスト名の名前解決やアドレスの逆引きが遅いマシンでは、Jabara の有無にかかわらず複数プロセスの起動が停滞する。`torchrun` は起動時と終了時に名前解決を行い、各プロセスもランチャのストアへ接続する際に名前解決を行う。学習自体は数秒でも起動に数分かかることがある。GitHub Actions の macOS ランナでは、リゾルバが `/etc/hosts` より先に mDNSResponder へ問い合わせて無応答になったため、1 回ごとに 35 秒かかった。`/etc/sysinfo.conf` に `host: cache file mdns`、`addrinfo: cache file mdns`、`nameinfo: cache file mdns` を書き、環境変数 `SYSINFO_CONF_ENABLE=1` を設定すると `/etc/hosts` から即座に解決され、2 プロセスの起動時間が 320 秒から 8〜21 秒に短縮された。
### 対応構成と検証範囲

- 複数プロセスでの `save_on_each_node=True` は拒否される。ノード間で共有されたファイルシステム上で、2 つのプロセスが同じチェックポイントを同時に圧縮してしまうためである。
- `torch.nn.DataParallel` を使って 1 プロセスから複数 GPU を駆動する構成は単一プロセスとして扱われる。この構成は GPU 上で検証していない。

複数ノードのクラスタ、ネットワークファイルシステム、NCCL バックエンドを使う GPU、ノードごとに独立したディスク、`torchrun` 以外のランチャ、Windows（Windows 版 PyTorch では `torchrun` が起動しない）、`ddp_timeout` に近づくほど巨大なチェックポイントは検証していない。また CPU 環境では、5.18 より前の transformers は Jabara の有無にかかわらず複数プロセスの再開ができない。`Trainer` が `optimizer.pt` をデバイス `cpu:0` に読み込もうとして PyTorch に拒否されるためである。したがって、それらのバージョンでは 2 プロセスの再開を検証していない。

## 拒否される設定

非対応の設定を渡すと、`check_arguments` と `attach` は次のメッセージで `ValueError` を発生させる。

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

`hub_strategy='all_checkpoints'` も同様に拒否される。

`attach` は DeepSpeed を `jabara.hf does not support DeepSpeed: it keeps the model and optimizer state in a global_step* folder inside the checkpoint, which the adapter neither compresses nor restores` で、FSDP を `jabara.hf does not support FSDP: it saves the optimizer state as optimizer.bin or in a torch.distributed.checkpoint folder, which the adapter does not restore` で拒否する。

アダプタが扱うのはチェックポイントのディレクトリ直下のファイルだけである。`Trainer` で FSDP を使うときの既定である完全な state dict では、`optimizer.bin` が圧縮されるのに復元されず、オプティマイザとスケジューラの状態が抜けたままエラーなしで再開が進んでしまう。

XLA 上の FSDP は `jabara.hf does not support FSDP on XLA` で拒否される。

`attach` は、テンソル並列、コンテキスト並列、シーケンス並列や、`from_pretrained` に渡した `distributed_config` でプロセス間に分割したモデルも拒否し、`jabara.hf does not support a model split over its processes (tensor, context, or sequence parallelism, or a distributed_config): only one process compresses and restores` を発生させる。

これらの検査はすべて、`attach` が `Trainer` を変更する前に実行される。

## 圧縮をやめる

`jabara.hf.detach(trainer)` を呼ぶと、置き換えた `Trainer` のメソッドが元に戻り、以後の保存は圧縮されなくなる。すでに圧縮済みのチェックポイントはそのまま残り、そこから再開するには引き続き Jabara のアタッチが必要である。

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

`attach` のあとで、置き換えられた四つのメソッドのどれかをさらに上書きしていると、`detach` は `RuntimeError` を発生させて `Trainer` を変更しない。同じ `Trainer` に `attach` をもう一度呼ぶと、以前の Jabara の設定が上書きされる。

## 互換性

`jabara.hf` は、transformers が安定な API と保証していない `Trainer` の非公開メソッド四つを置き換え、チェックポイントのファイル名 `model*.safetensors` と `optimizer.pt` に依存している。テストでは、`hf` extra が許可する最古の transformers 5.10.1 と、5.20.2、5.24.1 を検証している。将来のリリースでこれら四つのメソッド名やシグネチャが変わると、`attach` は動かなくなる。
