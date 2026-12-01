"""Two-process DDP run on CPU with `JabaraCheckpointIO`, for `test_lightning.py`.

Usage: python lightning_ddp.py OUT EPOCHS [CKPT_PATH]

Lightning's DDP launcher starts the second process by running this file again. Each process prints one JSON line per
plugin call (`call`, `rank`, `path`) and, at the end, its `global_step` and a digest of its parameters. `OUT/all`
keeps every epoch's checkpoint; `OUT/top` keeps one, so `ModelCheckpoint` removes the others.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, TensorDataset

from jabara.lightning import JabaraCheckpointIO


def emit(**event: object) -> None:
    sys.stdout.write(json.dumps({"rank": int(os.environ.get("LOCAL_RANK", "0")), **event}) + "\n")
    sys.stdout.flush()


class Recorded(JabaraCheckpointIO):
    def save_checkpoint(
        self, checkpoint: dict[str, Any], path: str | os.PathLike[str], storage_options: object = None
    ) -> None:
        emit(call="save", path=os.fspath(path))
        super().save_checkpoint(checkpoint, path, storage_options)

    def load_checkpoint(
        self,
        path: str | os.PathLike[str],
        map_location: object = None,
        weights_only: bool | None = None,
    ) -> dict[str, Any]:
        emit(call="load", path=os.fspath(path))
        return super().load_checkpoint(path, map_location, weights_only)

    def remove_checkpoint(self, path: str | os.PathLike[str]) -> None:
        emit(call="remove", path=os.fspath(path))
        super().remove_checkpoint(path)


class Tiny(L.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.net = torch.nn.Linear(2, 1)

    def training_step(self, batch: list[torch.Tensor], batch_idx: int) -> torch.Tensor:
        x, y = batch
        return torch.nn.functional.mse_loss(self.net(x), y)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.parameters(), lr=0.1)


def main() -> None:
    out, epochs = Path(sys.argv[1]), int(sys.argv[2])
    ckpt_path = sys.argv[3] if len(sys.argv) > 3 else None
    x = torch.randn(16, 2, generator=torch.Generator().manual_seed(0))
    trainer = L.Trainer(
        max_epochs=epochs,
        accelerator="cpu",
        devices=2,
        strategy="ddp",
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[
            ModelCheckpoint(dirpath=out / "all", save_top_k=-1),
            ModelCheckpoint(dirpath=out / "top", save_top_k=1, monitor="step", mode="max"),
        ],
        plugins=[Recorded()],
    )
    L.seed_everything(0, verbose=False)
    model = Tiny()
    trainer.fit(model, DataLoader(TensorDataset(x, x.sum(1, keepdim=True)), batch_size=4), ckpt_path=ckpt_path)
    params = b"".join(p.detach().numpy().tobytes() for p in model.parameters())
    emit(global_step=trainer.global_step, params=hashlib.sha256(params).hexdigest())


if __name__ == "__main__":
    main()
