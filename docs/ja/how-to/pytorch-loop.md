% translated-from: blob 11b653da4255
# 素の PyTorch のループで状態を保存して読み込む

このガイドでは、自分で書いた学習ループのモデルとオプティマイザ状態を、`save_state` と `load_state` で保存して読み込む方法を説明する。前提は、Jabara を `torch` extra 付きでインストールしてあることである（{doc}`../getting-started/installation` を参照）。最初の保存と読み込みは、{doc}`../getting-started/tutorial` で扱っている。

## ループの中で保存して読み込む

`save_state` は、保存できる任意の入れ子の状態とパスを受け取る。`load_state` は、同じ入れ子の状態を返す。`Trainer` のアダプタと同じように、重みとオプティマイザ状態を二つのアーカイブに保存する。

```{testcode}
import torch

from jabara.schemas import WeightsSchema
from jabara.torch import load_state, save_state

torch.manual_seed(0)
model = torch.nn.Linear(4, 2)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
for _ in range(3):
    optimizer.zero_grad()
    model(torch.randn(8, 4)).square().mean().backward()
    optimizer.step()

save_state(model.state_dict(), "model.jbr", schema=WeightsSchema())
save_state(optimizer.state_dict(), "optimizer.jbr")

model.load_state_dict(load_state("model.jbr"))
optimizer.load_state_dict(load_state("optimizer.jbr"))
```

どちらの呼び出しも、元のサイズと保存サイズを持つ `ArchiveInfo` を返す。各テンソルの役割はスキーマが決める。モデルには `WeightsSchema` が必要で、オプティマイザ状態には必要ない理由は、次の節以降で説明する。

復元した状態は、コンテナの型、キーの型、キーの順序、dtype、形状、ビットが、保存した状態と同じになる。すべてのテンソルが `requires_grad` フラグを保ち、`nn.Parameter` は `nn.Parameter` として戻る。

## `save_state` が受け付けるもの

テンソルの葉は、`torch.Tensor` か `nn.Parameter` そのもの（サブクラスではないもの）で、dtype は Jabara が扱うものなら何でもよい。`bfloat16`、`bool`、複素数型も含む。共役ビューや負のビューは、そのビューが表す値として保存される。連続でないテンソルは、連続にして保存される。GPU 上のテンソルは、先に CPU にコピーされる。

ほかの葉は、`None`、`bool`、`int`、`str`、`float` で、`inf` と `nan` も含む。コンテナは `dict`、`list`、`tuple`、`collections.OrderedDict` である。dict のキーには、文字列のほか、オプティマイザの `state` の整数キーのような、単純な値を使える。

## 拒否されるもの

それ以外のものは、状態の中の場所を示すエラーを発生させる。Jabara は pickle にフォールバックしないので、アーカイブに名前が書かれたクラスをインポートすることもない。

```{testcode}
import collections

from jabara.errors import JabaraError


class Tagged(torch.Tensor):
    pass


for state in [
    {"w": torch.zeros(2).as_subclass(Tagged)},
    {"seen": {1, 2}},
    {"counts": collections.defaultdict(int)},
    {"sparse": torch.eye(2).to_sparse()},
    {"meta": torch.empty(2, device="meta")},
    {"q": torch.zeros(2, dtype=torch.float8_e4m3fn)},
]:
    try:
        save_state(state, "refused.jbr")
    except JabaraError as error:
        print(type(error).__name__, error)
```

```{testoutput}
UnsupportedStateError cannot store ...Tagged at 'w'
UnsupportedStateError cannot store builtins.set at 'seen'
UnsupportedStateError cannot store collections.defaultdict at 'counts'
UnsupportedStateError tensor 'sparse': a sparse_coo tensor has no dense data to store
UnsupportedStateError tensor 'meta': a meta tensor has no dense data to store
UnsupportedDtypeError tensor 'q': dtype torch.float8_e4m3fn is not supported
```

- テンソルのサブクラスは、基底クラスとして戻ってしまう。サブクラスそのものを復元するには、アーカイブに名前が書かれたクラスをインポートすることになる。ほかのサポート外の値と同じように、拒否される。
- テンソルでも単純な値でもない値は、同じ理由で拒否される。`set`、カスタムオブジェクト、`dict`、`list`、`tuple` のサブクラスのインスタンスがこれに当たる。
- スパーステンソルには保存できる密なデータがなく、メタテンソルにはデータがない。
- Jabara が扱わない dtype では、`UnsupportedDtypeError` が発生する。

保存する前に、このような値を変換すること。`tensor.as_subclass(torch.Tensor)`、`list(values)`、`dict(counts)` を使う。

## デバイスに読み込む

`load_state` は、すべてのテンソルを `map_location` に移す。既定は `"cpu"` である。`map_location` はデバイスで、テンソルを CPU に置いたままにする `None`、`"cpu"` のような文字列、`torch.device` のいずれかである。`torch.load` が受け取る dict や callable は、ここでは `map_location` の形式に含まれない。GPU のあるマシンでは、`map_location="cuda"` を渡すと、状態を GPU に置ける。

```{testcode}
for location in [None, "cpu", torch.device("cpu")]:
    print(load_state("model.jbr", map_location=location)["weight"].device)
```

```{testoutput}
cpu
cpu
cpu
```

## スキーマで役割を選ぶ

テンソルの役割は、Assigner と分析が読むラベルである（{doc}`../explanation/tensor-roles` を参照）。スキーマは、各テンソルのパス（入れ子の状態のどこにあるか）から役割を決める。`save_state` は、何も渡さなければ `OptimizerSchema` を使う。`OptimizerSchema` が役割を割り当てるのはオプティマイザが使う名前なので、名前が `weight` と `bias` であるモデルの `state_dict` は、役割 `other` になる。

```{testcode}
from jabara.container import Archive

save_state(model.state_dict(), "unlabelled.jbr")
for path in ["unlabelled.jbr", "model.jbr", "optimizer.jbr"]:
    with Archive.open(path) as archive:
        print(path, sorted({stat.meta.role for stat in archive.stats()}))
```

```{testoutput}
unlabelled.jbr ['other']
model.jbr ['weight']
optimizer.jbr ['adam_m', 'adam_v', 'step']
```

`WeightsSchema` は、すべてのテンソルに役割 `weight` を与える。`jabara export-weights` と `RoleAssigner` は、この役割を読む。モデルとオプティマイザを一つのアーカイブに入れるには、必要なスキーマのサブクラスを作り、重みにはパスを見て役割を付ける。

```{testcode}
from jabara.schemas import OptimizerSchema


class TrainingSchema(OptimizerSchema):
    def role(self, path):
        return "weight" if path[:1] == ("model",) else super().role(path)


state = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
save_state(state, "training.jbr", schema=TrainingSchema())
with Archive.open("training.jbr") as archive:
    print(sorted({stat.meta.role for stat in archive.stats()}))
```

```{testoutput}
['adam_m', 'adam_v', 'step', 'weight']
```

`MuonSchema` が `OptimizerSchema` と異なるのは名前一つだけで、`momentum_buffer` に役割 `muon_momentum` を与える。ほかのオプティマイザ用のスキーマを書く方法は、{doc}`extend` で説明している。保存する前にスキーマを確認したいときは、`tensor_records(state, schema)` を使う。`save_state` が書くレコードを、名前と役割つきで返す。

## そのほかのオプション

`save_state` は、`threads`、`assign`（{doc}`choose-codecs` を参照）、`allow_lossy`（{doc}`lossy` を参照）、`base`（{doc}`delta-checkpoints` を参照）も受け取る。`load_state` が受け取るのは `threads` と `base` である。
