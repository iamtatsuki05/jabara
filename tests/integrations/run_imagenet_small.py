"""Run pytorch_imagenet/main.py with a small `--dummy` dataset: `python run_imagenet_small.py MAIN ARGS...`.

Upstream's `--dummy` builds `FakeData(1281167, (3, 224, 224), 1000, ...)` for training, and no option shortens it. This
wrapper replaces `torchvision.datasets.FakeData` with the same class at a smaller size and image size, then runs the
script unchanged, as `__main__`, so every line of the script stays upstream's or Jabara's.
"""

from __future__ import annotations

import runpy
import sys
from typing import Any

import torchvision.datasets

TRAIN, VAL, SIDE = 16, 8, 64
FakeData = torchvision.datasets.FakeData


def small_fake_data(size: int, image_size: tuple[int, int, int], *args: Any, **kwargs: Any) -> Any:
    return FakeData(TRAIN if size > 100_000 else VAL, (image_size[0], SIDE, SIDE), *args, **kwargs)


if __name__ == "__main__":
    torchvision.datasets.FakeData = small_fake_data
    main = sys.argv[1]
    sys.argv = [main, *sys.argv[2:]]
    runpy.run_path(main, run_name="__main__")
