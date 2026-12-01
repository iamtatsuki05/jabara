---
title: More checkpoint file formats
date: 2026-11-30T20:36:08Z
---

Checkpoint file formats are a registry, and a new format is one `CheckpointFormat` subclass. `jabara compress` now takes the `torch.save` files of Transformers, Accelerate, PyTorch Lightning, DeepSpeed, and Megatron-LM (taken apart from the pickle's opcodes without running it; tensor names come from PyTorch's restricted unpickler) ([#94](https://github.com/iamtatsuki05/jabara/pull/94)). It also takes NumPy `.npy` and `.npz`, GGUF, and Keras and HDF5 files. Each is restored byte for byte, and the formats reference lists the formats Jabara does not take, with the reason ([#95](https://github.com/iamtatsuki05/jabara/pull/95)).
