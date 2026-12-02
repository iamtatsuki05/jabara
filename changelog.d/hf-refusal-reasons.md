### Fixed

- `jabara.hf.attach` gives the real reasons when it refuses DeepSpeed and FSDP. DeepSpeed resumes only from its `global_step*` folder, past the wrapped loaders. FSDP (with its default full state dict) saves `optimizer.bin` and `pytorch_model_fsdp*.bin`, which the adapter does not restore, so a resume would go on without the optimizer state and without an error; the old message, "it saves and loads sharded checkpoints itself", was wrong for that case.
