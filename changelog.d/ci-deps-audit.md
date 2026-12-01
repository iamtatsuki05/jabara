### Changed

- The `hf` extra requires `accelerate` 1.3 or later (was 1.0). transformers 5.0, the lowest release the extra allows, declares `accelerate>=1.1.0` but imports `get_module_size_with_ties`, which arrived in accelerate 1.2, and passes `keep_torch_compile` to `Accelerator.unwrap_model`, which arrived in 1.3.
- The `lightning` extra requires `lightning` 2.6 or later (was 2.4) and torch 2.10 or later (was 2.6). lightning 2.4 and 2.5 were never tested, and the tests use `WeightAveraging`, which arrived in 2.6. Up to torch 2.9, the state of `StochasticWeightAveraging` holds a function (`SWALR.anneal_func`), so `JabaraCheckpointIO` raised `UnsupportedStateError` at the first save of a run that used it.
