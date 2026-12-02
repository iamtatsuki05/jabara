### Added

- `jabara.hf.attach` supports distributed data-parallel training with more than one process (`torchrun`, `accelerate launch`). The process that the `Trainer` lets save compresses, restores, rotates, and deletes; every process loads a restored checkpoint between two barriers, so none deletes a file that another still reads. A damaged archive stops every process: process 0 raises its error, and the others raise `JabaraError` naming it. Tested with two processes on one machine (CPU, gloo); several machines, network file systems, and GPUs with NCCL are not tested.

### Changed

- `jabara.hf.check_arguments` and `attach` no longer refuse more than one process in distributed data-parallel training. They still refuse more than one process in other modes (TPU, SageMaker), and `save_on_each_node` with more than one process; `attach` also refuses a model split over the processes: tensor, context, or sequence parallelism, or a `distributed_config` given to `from_pretrained`. Tested with two processes on one machine; not on Windows, where `torchrun` does not start with the Windows build of PyTorch.
