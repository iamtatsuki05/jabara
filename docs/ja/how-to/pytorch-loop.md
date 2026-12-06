% translated-from: blob 9d0f71f1c2e2
# 素の PyTorch のループで状態を保存して読み込む

独自の PyTorch 学習ループでモデルの重みとオプティマイザ状態を保存・読み込みするには、`save_state` と `load_state` を使う。例を実行する前に、Jabara を `torch` extra 付きでインストールする（{doc}`../getting-started/installation` を参照）。基本的な使い方は {doc}`../getting-started/tutorial` で説明している。

## ループの中で保存して読み込む

`save_state` は入れ子になった Python の状態オブジェクトを指定パスのアーカイブへ書き出し、`load_state` は復元した状態を返す。`Trainer` アダプタと同じ構成に合わせ、モデルの重みとオプティマイザ状態を二つのアーカイブへ分けて保存する。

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

`save_state` は元のサイズと圧縮後のサイズを持つ `ArchiveInfo` を返す。各テンソルの役割はスキーマで決まる（後述の「スキーマで役割を選ぶ」を参照）。

`load_state` はコンテナの型、キーの型、キーの順序、dtype、形状、テンソルのビット列をそのまま保つ。各テンソルの `requires_grad` フラグも維持され、`nn.Parameter` は `nn.Parameter` として復元される。

## `save_state` が受け付ける値

末端のテンソルは、型が `torch.Tensor` または `nn.Parameter` そのもので、Jabara が対応する dtype（`bfloat16`、`bool`、複素数型を含む）でなければならない。共役ビューや符号反転ビューは、そのビューが表す値へ実体化してから符号化される。メモリ上で連続でないテンソルは連続配置にして保存し、GPU 上のテンソルは先に CPU へコピーする。

テンソル以外の末端の値として、`None`、`bool`、`int`、`str`、`float`（`inf` と `nan` を含む）を使える。コンテナは `dict`、`list`、`tuple`、`collections.OrderedDict` に対応する。辞書のキーには文字列のほか、オプティマイザの `state` で使われる整数のパラメータ ID のような単純な値も使える。

## `save_state` が拒否する値

対応していない値を渡すと、状態辞書内の場所を示すエラーが発生する。Jabara は pickle にフォールバックしないため、`save_state` が作ったアーカイブを読み込むときに、ファイル内に名前が書かれた任意のクラスをインポートすることはない。既存の PyTorch チェックポイントから圧縮したアーカイブは、PyTorch の制限付き unpickler（`torch.load(weights_only=True)`）で読み込む。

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

テンソルのサブクラスは拒否される。そのまま保存すると基底クラスとして戻ってしまい、サブクラスを維持するにはアーカイブに名前が書かれたクラスをインポートする必要があるからである。同じ理由で、`set`、カスタムオブジェクト、`dict`・`list`・`tuple` のサブクラスも拒否される。保存前に `tensor.as_subclass(torch.Tensor)`、`list(values)`、`dict(counts)` などで通常の型へ変換すること。

## デバイスに読み込む

`load_state` は読み込んだ全テンソルを `map_location` へ配置する。既定値は `"cpu"` である。`None`（テンソルを CPU に置く）、`"cpu"` のようなデバイス文字列、または `torch.device` を指定できる。`torch.load` と異なり、dict や callable は受け付けない。GPU マシンでは `map_location="cuda"` を渡す。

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

テンソルの役割は、Assigner や分析ツールが参照するラベルである（{doc}`../explanation/tensor-roles` を参照）。スキーマは、入れ子の状態におけるテンソルのパスから役割を決める。`schema` を省略すると、`save_state` は `OptimizerSchema` を使う。`OptimizerSchema` はモデルのパラメータ名ではなくオプティマイザのテンソル名を識別するため、モデルの `state_dict` にある `weight` や `bias` には役割 `other` が付く。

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

`WeightsSchema` はすべてのテンソルに役割 `weight` を割り当てる。`jabara export-weights` と `RoleAssigner` はこの役割を参照する。モデルの重みとオプティマイザ状態を一つのアーカイブへまとめるには、`OptimizerSchema` のサブクラスを作り、パスに応じて `"weight"` を返すようにする。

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

`MuonSchema` は 1 箇所だけ `OptimizerSchema` と異なり、`momentum_buffer` に役割 `muon_momentum` を割り当てる。ほかのオプティマイザ向けのスキーマの書き方は {doc}`extend` を参照すること。保存前にスキーマの割り当て結果を確認するには、`tensor_records(state, schema)` を呼ぶ。`save_state` が書き出す予定のレコードが、名前と役割付きで返る。

## シンボリックリンクやハードリンクへの保存

`save_state` は一時ファイルへ書き出してから対象パスへリネームするため、クラッシュしても書きかけのアーカイブは残らない。対象パスがシンボリックリンク、または複数のハードリンクを持つファイルである場合、そのパスは新しい通常のアーカイブファイルに置き換わり、元のリンク先ファイルは別名のまま古いデータを保つ。リンク先のないシンボリックリンクも同じように置き換わる。

一方、`torch.save` はシンボリックリンクをたどってリンク先へ書き込み（リンク先がなければ作成する）、ハードリンクされたファイルのすべての名前を更新する。したがって、"latest" のようなシンボリックリンクや別ディスクを指すシンボリックリンクを置いても、`save_state` の書き込み先は切り替わらない。リンク自体がアーカイブに置き換わり、元のリンク先は変更されない。読み込み時の `load_state` は通常どおりリンクをたどる。

## そのほかのオプション

`save_state` は `threads`、`assign`（{doc}`choose-codecs` を参照）、`allow_lossy`（{doc}`lossy` を参照）、`base`（{doc}`delta-checkpoints` を参照）も受け取る。`load_state` も `threads` と `base` を受け取る。
