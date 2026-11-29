"""Run JabaraCLI of pytorch_lightning/imagenet.py on a tiny module that calls `save_hyperparameters`.

`python run_lightning_hparams.py SCRIPT ARGS...` takes `JabaraCLI` from the script, as it stands, and gives it
`Tiny` instead of the ImageNet model, which calls no `save_hyperparameters`. The environment variable
JABARA_TEST_LIGHTNING sets what the installed Lightning looks like: `hook-missing` (the private `_parse_ckpt_path`
does not exist, as before Lightning 2.5.5, so nothing calls the override) or `hook-signature` (it takes another
argument). Unset, Lightning is as installed.
"""

from __future__ import annotations

import os
import runpy
import sys

import torch
from lightning.pytorch import LightningModule
from lightning.pytorch.cli import LightningCLI
from torch.utils.data import DataLoader, TensorDataset


class Tiny(LightningModule):
    def __init__(self, batch_size: int = 4, lr: float = 0.1) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.net = torch.nn.Linear(8, 1)

    def on_train_start(self) -> None:
        strategy = self.trainer.strategy
        precision, io = type(strategy.precision_plugin).__name__, type(strategy.checkpoint_io).__name__
        print(f"TRAINING batch_size={self.hparams['batch_size']} precision={precision} checkpoint_io={io}", flush=True)

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        x, y = batch
        return torch.nn.functional.mse_loss(self.net(x), y)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=self.hparams["lr"], momentum=0.9)

    def train_dataloader(self) -> DataLoader[tuple[torch.Tensor, ...]]:
        x = torch.randn(16, 8, generator=torch.Generator().manual_seed(1))
        return DataLoader(TensorDataset(x, x.sum(dim=1, keepdim=True)), batch_size=self.hparams["batch_size"])


if __name__ == "__main__":
    script = sys.argv[1]
    sys.argv = [script, *sys.argv[2:]]
    simulate = os.environ.get("JABARA_TEST_LIGHTNING")
    namespace = runpy.run_path(script)  # not as __main__: defines JabaraCLI and runs nothing
    if simulate == "hook-missing":
        del LightningCLI._parse_ckpt_path
        namespace["JabaraCLI"]._parse_ckpt_path = lambda self: None  # nothing calls it, as in Lightning before 2.5.5
    elif simulate == "hook-signature":
        # Replaces Lightning's method on purpose: this simulates a Lightning whose hook takes another argument.
        LightningCLI._parse_ckpt_path = lambda self, other: None  # type: ignore[method-assign, assignment, misc]
    namespace["JabaraCLI"](
        Tiny,
        trainer_defaults={
            "max_epochs": 1,
            "accelerator": "cpu",
            "devices": 1,
            "logger": False,
            "enable_progress_bar": False,
        },
    )
