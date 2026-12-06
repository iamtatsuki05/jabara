# Save and load state in a plain PyTorch loop

Use `save_state` and `load_state` to save and load model weights and optimizer state in a custom PyTorch training loop. Install Jabara with the `torch` extra before running these examples (see {doc}`../getting-started/installation`). For a basic walkthrough, see {doc}`../getting-started/tutorial`.

## Save and load in your loop

`save_state` writes a nested Python state object to an archive path, and `load_state` returns the restored state. Save model weights and optimizer state to two separate archives, matching the `Trainer` adapter layout:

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

`save_state` returns an `ArchiveInfo` containing the raw and compressed sizes. The schema assigns each tensor's role (see "Choose roles with a schema" below).

`load_state` preserves container types, key types, key order, dtypes, shapes, and exact tensor bits. Each tensor keeps its `requires_grad` flag, and every `nn.Parameter` is restored as an `nn.Parameter`.

## What `save_state` accepts

Every tensor leaf must have an exact type of `torch.Tensor` or `nn.Parameter` in a dtype that Jabara supports, including `bfloat16`, `bool`, and complex types. Conjugate or negative views are materialized to their represented values before encoding. Non-contiguous tensors are stored in contiguous layout, and GPU tensors are copied to CPU first.

Other supported leaf values are `None`, `bool`, `int`, `str`, and `float` (including `inf` and `nan`). Supported containers are `dict`, `list`, `tuple`, and `collections.OrderedDict`. Dictionary keys can be strings or other plain values, such as the integer parameter IDs in an optimizer's `state`.

## What `save_state` refuses

Any unsupported value raises an error that identifies its path in the state dictionary. Jabara never falls back to pickle, so loading an archive created by `save_state` never imports arbitrary classes named in the file. Archives compressed from existing PyTorch checkpoint files are loaded with PyTorch's restricted unpickler (`torch.load(weights_only=True)`).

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

Tensor subclasses are refused because they would otherwise come back as plain base tensors, and preserving the subclass would require importing a class named by the archive. For the same reason, `set`, custom objects, and subclasses of `dict`, `list`, or `tuple` are refused. Convert them to plain types before saving, for example with `tensor.as_subclass(torch.Tensor)`, `list(values)`, or `dict(counts)`.

## Load onto a device

`load_state` places all loaded tensors on `map_location`, which defaults to `"cpu"`. Pass `None` (to keep tensors on CPU), a device string such as `"cpu"`, or a `torch.device`. Unlike `torch.load`, `load_state` does not accept a dict or callable. On a GPU machine, pass `map_location="cuda"`.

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

A tensor role is a label used by assigners and analysis tools (see {doc}`../explanation/tensor-roles`). A schema determines each role from the tensor's path in the nested state. If you omit `schema`, `save_state` uses `OptimizerSchema`. Because `OptimizerSchema` recognizes optimizer tensor names rather than model parameter names, tensors in a model's `state_dict` named `weight` and `bias` receive the role `other`:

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

`WeightsSchema` assigns the role `weight` to every tensor, which `jabara export-weights` and `RoleAssigner` expect. If you want to store both model weights and optimizer state in one archive, subclass `OptimizerSchema` and assign `"weight"` based on the path:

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

`MuonSchema` matches `OptimizerSchema` except for one tensor name, assigning `momentum_buffer` the role `muon_momentum`. To write a schema for another optimizer, see {doc}`extend`. To inspect how a schema labels your state before saving, call `tensor_records(state, schema)`, which returns the records `save_state` would write with their names and roles.

## Saving to a symbolic or hard link

`save_state` writes to a temporary file and renames it over the target path so a crash never leaves a partial archive. If the target path is a symbolic link or a file with multiple hard links, that path is replaced by a new regular archive file, and the original linked file keeps its old data under its other name. A dangling symbolic link is replaced the same way.

By contrast, `torch.save` writes through a symbolic link into its target (creating the target if the link dangles) and updates every name of a hard-linked file. As a result, a "latest" symlink or a symlink pointing to another disk does not redirect `save_state`. The link itself is replaced by the archive, while the old target stays unchanged. `load_state` follows links normally when reading.

## Other options

`save_state` also accepts `threads`, `assign` (see {doc}`choose-codecs`), `allow_lossy` (see {doc}`lossy`), and `base` (see {doc}`delta-checkpoints`). `load_state` also accepts `threads` and `base`.
