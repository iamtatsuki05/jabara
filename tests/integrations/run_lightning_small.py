"""Run pytorch_lightning/imagenet.py on a tiny in-memory dataset: `python run_lightning_small.py SCRIPT ARGS...`.

Upstream reads `train/` and `val/` folders of ImageNet through `torchvision.datasets.ImageFolder`. This wrapper swaps
`ImageFolder` for `FakeData` with a few images, then runs the script unchanged, as `__main__`, so every line of the
script stays upstream's or Jabara's. FakeData draws each image and label from its index, so every run sees the same data.
"""

from __future__ import annotations

import runpy
import sys
from typing import Any

import torchvision.datasets

TRAIN, VAL, SIDE, CLASSES = 16, 8, 64, 2
FakeData = torchvision.datasets.FakeData


def tiny_image_folder(root: str, transform: Any = None, **kwargs: Any) -> Any:
    size = TRAIN if root.rstrip("/").endswith("train") else VAL
    return FakeData(size, (3, SIDE, SIDE), CLASSES, transform=transform)


if __name__ == "__main__":
    torchvision.datasets.ImageFolder = tiny_image_folder
    script = sys.argv[1]
    sys.argv = [script, *sys.argv[2:]]
    runpy.run_path(script, run_name="__main__")
