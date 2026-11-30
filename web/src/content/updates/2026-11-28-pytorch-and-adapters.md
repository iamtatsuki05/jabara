---
title: PyTorch state, codec comparison, and the Trainer and Lightning adapters
date: 2026-11-28T05:29:50Z
---

`jabara.torch.save_state` and `load_state` store a PyTorch state, such as an optimizer's `state_dict()`, and restore it bit for bit. `jabara.files` compresses `.safetensors` and `.pt` files and checkpoint directories next to themselves ([#7](https://github.com/iamtatsuki05/jabara/pull/7)).

`jabara.bench.compare` runs a set of codecs on the same tensors and reports, for each one, the stored size and the encode and decode time ([#8](https://github.com/iamtatsuki05/jabara/pull/8)).

`JabaraCheckpointIO` makes PyTorch Lightning write each checkpoint as an archive ([#10](https://github.com/iamtatsuki05/jabara/pull/10)), and `jabara.hf.attach` compresses every checkpoint that a Hugging Face `Trainer` saves and restores it on resume ([#11](https://github.com/iamtatsuki05/jabara/pull/11)).
