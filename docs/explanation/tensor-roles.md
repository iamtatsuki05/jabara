# Tensor roles

A role is a metadata label attached to a tensor. The built-in roles are `weight`, `adam_m`, `adam_v`, `adam_vmax`, `momentum`, `muon_momentum`, `step`, and `other`.

Roles are not part of the tensor's bytes. A state schema assigns the role from the tensor's path in the saved state. An assigner uses the role to pick a codec.

## Why a tensor has a role

Roles let codecs and benchmarks treat weights, first moments, and second moments separately. An assigner reads each tensor's role to pick its codec, so weights can use one codec while optimizer moments use another (see {doc}`../how-to/choose-codecs`). `jabara bench` and `jabara.bench.compare` also report one row per candidate and role.

## Why the role is a label, not data

Because the role is not part of the tensor bytes, it plays no part in matching a tensor to its base. A delta archive restores against a base tensor with the same name, dtype, and shape, regardless of either tensor's role. Supporting a new optimizer therefore requires only a new state schema, not a new archive format (see {doc}`../how-to/extend`).

## Where the roles come from

`OptimizerSchema` sets each tensor's role from the last segment of its path. It maps `exp_avg` to `adam_m`, `exp_avg_sq` to `adam_v`, `max_exp_avg_sq` to `adam_vmax`, `momentum_buffer` to `momentum`, `step` to `step`, and all other paths to `other`. `MuonSchema` maps `momentum_buffer` to `muon_momentum`.

`WeightsSchema` assigns `weight` to every tensor. Safetensors files also assign `weight` to every tensor, with one exception. Tensors whose dtype Jabara has no native type for, such as FP8 types, `F4`, `F6_E2M3`, and `F6_E3M2`, are stored as `uint8` bytes with the role `other`.

`save_state` uses `OptimizerSchema` by default. Pass `WeightsSchema` when saving a model's `state_dict` to assign weight roles. Otherwise, those tensors receive the role `other` (see {doc}`../how-to/pytorch-loop`).
