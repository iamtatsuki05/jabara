### Changed

- The `hf` extra requires `accelerate` 1.1 or later (was 1.0): the `Trainer` of transformers 5.0, the lowest the extra allows, refuses an older accelerate. The `lightning` extra requires `lightning` 2.6 or later (was 2.4): 2.4 and 2.5 were never tested, and `WeightAveraging`, whose state the plugin keeps, arrived in 2.6.
