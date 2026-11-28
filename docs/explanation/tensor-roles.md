# Tensor roles

A role is a label on a tensor: `weight`, `adam_m`, `adam_v`, `adam_vmax`, `momentum`, `muon_momentum`, `step`, or `other`. It is not part of the tensor's bytes. A schema assigns it from the tensor's path in the saved state, and an assigner can read it to pick a codec.

## Why optimizer state is treated per tensor

A checkpoint holds tensors that behave differently. Weights are what the model computes with. The first moment of Adam is a running mean of gradients, and the second moment is a running mean of squared gradients. They differ in sign, in spread, and in what a small error does to the next step. A step counter is a single number. One codec for all of them would be a compromise, and a lossy codec would apply one error rule to tensors that tolerate different errors.

Jabara therefore codes each tensor on its own and lets the assigner see its role. Weights can stay bit-exact while a moment uses another codec, and each can be compared separately: `jabara bench` and `jabara.bench.compare` report one row per candidate and role. See {doc}`../how-to/choose-codecs`.

## Why the role is a label, not data

The role takes no part in the bytes, so it plays no part in matching a tensor to its base. A delta archive reads back against a base whose tensor has the same name, dtype, and shape, whatever role either carries. A new optimizer needs a new schema, not a new archive format: see {doc}`../how-to/extend`.

## Where the roles come from

`OptimizerSchema` names a tensor by the last element of its path: `exp_avg` is `adam_m`, `exp_avg_sq` is `adam_v`, `max_exp_avg_sq` is `adam_vmax`, `momentum_buffer` is `momentum`, `step` is `step`, and anything else is `other`. `MuonSchema` gives `momentum_buffer` the role `muon_momentum`. `WeightsSchema` gives every tensor `weight`. A tensor of a safetensors file is a `weight`.

The default schema of `save_state` is `OptimizerSchema`, so a model's `state_dict` is `other` unless you pass `WeightsSchema` (see {doc}`../how-to/pytorch-loop`).
