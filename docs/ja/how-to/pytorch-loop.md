% translated-from: blob 84869be7b731
# 素の PyTorch のループで状態を保存して読み込む

`save_state` と `load_state` は、自分で書いた学習ループのモデルとオプティマイザ状態を保存し、読み込む。Jabara は `torch` extra 付きでインストールする（{doc}`../getting-started/installation` を参照）。最初の保存と読み込みの例は、{doc}`../getting-started/tutorial` にある。

## ループの中で保存して読み込む

`save_state` は入れ子の状態とパスを受け取り、`load_state` は同じ入れ子の状態を返す。`Trainer` のアダプタと同じように、重みとオプティマイザ状態を二つのアーカイブに保存する。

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

`save_state` は、元のサイズと保存サイズを持つ `ArchiveInfo` を返す。各テンソルの役割はスキーマが決める（後の「スキーマで役割を選ぶ」を参照）。

復元した状態は、コンテナの型、キーの型、キーの順序、dtype、形状、ビットが、保存した状態と同じになる。各テンソルは `requires_grad` フラグを保ち、`nn.Parameter` は `nn.Parameter` として戻る。

## `save_state` が受け付けるもの

テンソルの葉は、型が `torch.Tensor` か `nn.Parameter` そのものであるオブジェクトである。dtype は、`bfloat16`、`bool`、複素数型を含め、Jabara が対応するものなら何でもよい。共役ビューや負のビューは、そのビューが表す値として保存される。連続でないテンソルは、連続にして保存される。GPU 上のテンソルは、先に CPU にコピーされる。

ほかの葉は、`None`、`bool`、`int`、`str`、`float` で、`inf` と `nan` も含む。コンテナは `dict`、`list`、`tuple`、`collections.OrderedDict` である。dict のキーには、文字列のほか、オプティマイザの `state` の整数キーのような、単純な値を使える。

## 拒否されるもの

それ以外のものを渡すと、状態の中での場所を示すエラーが発生する。Jabara は pickle にフォールバックしないので、`save_state` が書いたアーカイブを読み込むときに、アーカイブに名前が書かれたクラスをインポートすることはない。torch のファイルのアーカイブは、PyTorch の制限付き unpickler である `torch.load(weights_only=True)` で読む。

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

テンソルのサブクラスは拒否される。基底クラスとして戻ってしまううえ、サブクラスそのものを復元するには、アーカイブに名前が書かれたクラスをインポートすることになるからである。`set`、カスタムオブジェクト、`dict`、`list`、`tuple` のサブクラスのインスタンスも、同じ理由で拒否される。このような値は、保存する前に、たとえば `tensor.as_subclass(torch.Tensor)`、`list(values)`、`dict(counts)` で変換する。

## デバイスに読み込む

`load_state` は、すべてのテンソルを `map_location` に移す。既定は `"cpu"` である。指定できるのは、テンソルを CPU に置いたままにする `None`、`"cpu"` のような文字列、`torch.device` である。`torch.load` と違い、dict や callable は受け取らない。GPU のあるマシンでは、`map_location="cuda"` を渡す。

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

テンソルの役割は、Assigner と分析が読むラベルである（{doc}`../explanation/tensor-roles` を参照）。スキーマは、入れ子の状態でのテンソルのパスから役割を決める。スキーマを渡さなければ、`save_state` は `OptimizerSchema` を使う。`OptimizerSchema` が役割を割り当てるのは、オプティマイザが使う名前である。モデルの `state_dict` のテンソルの名前は `weight` と `bias` なので、役割は `other` になる。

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

`WeightsSchema` は、すべてのテンソルに役割 `weight` を与える。`jabara export-weights` と `RoleAssigner` は、この役割を読む。モデルとオプティマイザを一つのアーカイブに入れるには、スキーマのサブクラスを作り、重みの役割をパスから決める。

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

`MuonSchema` が `OptimizerSchema` と異なるのは名前一つだけで、`momentum_buffer` に役割 `muon_momentum` を与える。ほかのオプティマイザ用のスキーマを書く方法は、{doc}`extend` で説明している。保存する前にスキーマを確認するには、`tensor_records(state, schema)` を呼ぶ。これは、`save_state` が書くはずのレコードを、名前と役割つきで返す。

## リンクであるパス

`save_state` はアーカイブを一時的な名前で書き、パスの上にリネームする。そのため、途中で落ちても書きかけのアーカイブは残らない。パスがシンボリックリンクか、ハードリンクが 2 つ以上あるファイルのときは、その名前が新しい通常のアーカイブになり、リンクが指していたファイルは古いデータのまま別の名前に残る。リンク先のないシンボリックリンクも同じように置き換える。`torch.save` はこれと違い、シンボリックリンクではリンク先に書き込み（リンク先がなければ作る）、ハードリンクではすべての名前に書き込む。そのため、"latest" のようなリンクや、チェックポイントを別のディスクに書かせるためのリンクを置いても、`save_state` の書き込み先は変わらない。リンクはその名前のアーカイブになり、元のリンク先は古い内容のまま残る。`load_state` はリンクをたどって読む。

## そのほかのオプション

`save_state` は、`threads`、`assign`（{doc}`choose-codecs` を参照）、`allow_lossy`（{doc}`lossy` を参照）、`base`（{doc}`delta-checkpoints` を参照）も受け取る。`load_state` が受け取るのは `threads` と `base` である。
