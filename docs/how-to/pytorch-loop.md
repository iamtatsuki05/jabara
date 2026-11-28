# Save and load state in a plain PyTorch loop

This guide shows how to save and load the model and the optimizer state of your own training loop with `save_state` and `load_state`. It assumes that you have installed Jabara with the `torch` extra (see {doc}`../getting-started/installation`). The {doc}`../getting-started/tutorial` covers the first save and load.

## Save and load in your loop

`save_state` takes any nested state that it can store and a path. `load_state` returns the same nested state. Save the weights and the optimizer state to two archives, as the `Trainer` adapter does:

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

Both calls return an `ArchiveInfo` with the raw and the stored size. The schema decides each tensor's role, and the next sections explain why the model needs `WeightsSchema` while the optimizer state does not.

The restored state has the same container types, key types, key order, dtypes, shapes, and bits as the saved state. Every tensor keeps its `requires_grad` flag, and an `nn.Parameter` comes back as an `nn.Parameter`.

## What `save_state` accepts

A tensor leaf is a `torch.Tensor` or an `nn.Parameter` of exactly that type, in any dtype that Jabara carries, including `bfloat16`, `bool`, and the complex types. A conjugate or negative view is stored as the values it shows. A non-contiguous tensor is stored contiguous. Tensors on a GPU are copied to CPU first.

The other leaves are `None`, `bool`, `int`, `str`, and `float`, with `inf` and `nan` included. Containers are `dict`, `list`, `tuple`, and `collections.OrderedDict`. Dict keys may be strings or other plain values, as the integer keys of an optimizer's `state` are.

## What it refuses

Anything else raises an error that names the place in the state. Jabara never falls back to pickle, so it never has to import a class that the archive names.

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

- A tensor subclass would come back as its base class, and restoring the subclass itself would mean importing a class that the archive names. It is refused like any other unsupported value.
- A value that is not a tensor or a plain value, such as a `set`, a custom object, or an instance of a `dict`, `list`, or `tuple` subclass, is refused for the same reason.
- A sparse tensor has no dense data to store, and a meta tensor has no data.
- A dtype that Jabara does not carry raises `UnsupportedDtypeError`.

Convert such values before you save: `tensor.as_subclass(torch.Tensor)`, `list(values)`, or `dict(counts)`.

## Load onto a device

`load_state` moves every tensor to `map_location`, which is `"cpu"` by default. `map_location` is a device: `None`, which keeps the tensors on the CPU, a string such as `"cpu"`, or a `torch.device`. A dict or a callable, as `torch.load` takes, is not a form of `map_location` here. On a machine with a GPU, pass `map_location="cuda"` to put the state on it.

```{testcode}
for location in [None, "cpu", torch.device("cpu")]:
    print(load_state("model.jbr", map_location=location)["weight"].device)
```

```{testoutput}
cpu
cpu
cpu
```

## Choose roles with a schema

The role of a tensor is a label that assigners and analysis read (see {doc}`../explanation/tensor-roles`). A schema names it from the tensor's path in the nested state. `save_state` uses `OptimizerSchema` when you pass none. It knows the names that optimizers use, so a model's `state_dict`, whose names are `weight` and `bias`, gets the role `other`:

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

`WeightsSchema` gives every tensor the role `weight`, and `jabara export-weights` and `RoleAssigner` read that role. To keep the model and the optimizer in one archive, subclass the schema that you need and name the weights by their path:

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

`MuonSchema` differs from `OptimizerSchema` in one name: it gives `momentum_buffer` the role `muon_momentum`. {doc}`extend` shows how to write a schema for another optimizer. `tensor_records(state, schema)` returns the records that `save_state` would write, with their names and roles, if you want to check a schema before you save.

## Other options

`save_state` also takes `threads`, `assign` (see {doc}`choose-codecs`), `allow_lossy` (see {doc}`lossy`), and `base` (see {doc}`delta-checkpoints`). `load_state` takes `threads` and `base`.
