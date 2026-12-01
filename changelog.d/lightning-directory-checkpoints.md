### Fixed

- `JabaraCheckpointIO.remove_checkpoint` no longer crashes on a checkpoint directory. DeepSpeed, sharded FSDP, and `ModelParallelStrategy` save each checkpoint as a directory without the plugin, and `ModelCheckpoint` hands it to the plugin when it rotates it out, which raised `PermissionError` (macOS) or `IsADirectoryError` (Linux) in the middle of training. The plugin now deletes the directory as Lightning's `TorchCheckpointIO` does and warns once that these checkpoints are not compressed.

### Changed

- The PyTorch Lightning guide and the scope page state which strategies the plugin covers: one device and DDP (rank 0 alone saves and removes; every process reads the archive on resume). DeepSpeed, sharded FSDP, and `ModelParallelStrategy` save without the plugin, and `FSDPStrategy(state_dict_type="full")` and `ModelParallelStrategy(save_distributed_checkpoint=False)` save archives they cannot resume from.
