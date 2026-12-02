### Changed

- The `hf` extra requires `accelerate` 1.3 or later (was 1.0). transformers (5.0 to at least 5.10) declares `accelerate>=1.1.0` but imports `get_module_size_with_ties`, which arrived in accelerate 1.2, and passes `keep_torch_compile` to `Accelerator.unwrap_model`, which arrived in 1.3.
