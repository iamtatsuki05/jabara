"""Write the two preset checkpoints of the live demo: web/public/demo/presets/.

A small byte-level transformer is trained with AdamW on a fixed paragraph, and its weights and optimizer state are
saved as Jabara archives after step 50 and after step 100 of the same run. The Adam moments are therefore real
training state. `presets.json` lists the files with their sizes and SHA-256 and states how they were made, with the SHA-256 of this
script; the demo page reads it, and tests/web/test_demo_presets.py checks the files and this script against it and
against a fresh run of this script.

The script needs torch, so it runs on the host at authoring time and its output is committed.
Run from the repository root: uv run python web/scripts/make_demo_presets.py
"""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import torch
from torch import nn

from jabara.container import Archive
from jabara.schemas import OptimizerSchema
from jabara.torch import save_state

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "web" / "public" / "demo" / "presets"

SEED = 0
STEPS = (50, 100)
BATCH, CONTEXT = 16, 64
LEARNING_RATE, WEIGHT_DECAY = 3e-3, 0.01
D_MODEL, HEADS, FEEDFORWARD, LAYERS = 96, 4, 384, 2
# Part of the preset: changing a word changes the checkpoints, and the test then asks for a regeneration.
CORPUS = (
    "A training checkpoint holds the weights of a model and the state of its optimizer. "
    "Adam keeps two numbers for every weight, a running mean of the gradient and a running mean of its square, "
    "so a checkpoint of a model trained with Adam is about three times the size of the model alone. "
) * 4


class TinyGPT(nn.Module):
    """Byte embeddings, two pre-norm transformer blocks with causal attention, and an untied output layer."""

    def __init__(self) -> None:
        super().__init__()
        self.tok = nn.Embedding(256, D_MODEL)
        self.pos = nn.Embedding(CONTEXT, D_MODEL)
        block = nn.TransformerEncoderLayer(D_MODEL, HEADS, FEEDFORWARD, dropout=0.0, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, LAYERS, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D_MODEL)
        self.out = nn.Linear(D_MODEL, 256)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(ids.shape[1])
        mask = nn.Transformer.generate_square_subsequent_mask(ids.shape[1])
        x = self.blocks(self.tok(ids) + self.pos(positions), mask=mask, is_causal=True)
        return self.out(self.norm(x))


class _Schema(OptimizerSchema):
    """Weights live under `model/`; the optimizer's tensors are named by `OptimizerSchema`."""

    def role(self, path: tuple[object, ...]) -> str:
        return "weight" if path and path[0] == "model" else super().role(path)


def train() -> dict[int, dict[str, Any]]:
    """Train from `SEED` and return the state to save after each step in `STEPS`."""
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    model = TinyGPT()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    text = torch.tensor(list(CORPUS.encode()), dtype=torch.long)
    generator = torch.Generator().manual_seed(SEED)
    snapshots: dict[int, dict[str, Any]] = {}
    for step in range(1, max(STEPS) + 1):
        starts = torch.randint(0, len(text) - CONTEXT - 1, (BATCH,), generator=generator)
        batch = torch.stack([text[s : s + CONTEXT + 1] for s in starts.tolist()])
        loss = nn.functional.cross_entropy(model(batch[:, :-1]).flatten(0, 1), batch[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in STEPS:
            state = optimizer.state_dict()["state"]
            snapshots[step] = {
                "model": {k: v.clone() for k, v in model.state_dict().items()},
                "optimizer": {"state": {i: {k: v.clone() for k, v in s.items()} for i, s in state.items()}},
                "loss": float(loss.detach()),
            }
    return snapshots


def write(directory: Path) -> dict[str, Any]:
    """Train, write the archives into `directory`, and return the contents of presets.json."""
    directory.mkdir(parents=True, exist_ok=True)
    entries = []
    for step, state in train().items():
        loss = state.pop("loss")
        name = f"tiny-gpt-step-{step:03d}.jabara"
        save_state(state, directory / name, schema=_Schema(), threads=1)
        data = (directory / name).read_bytes()
        with Archive.open(directory / name) as archive:
            params = sum(archive.meta(n).nbytes for n in archive.names() if archive.meta(n).role == "weight") // 4
        entries.append(
            {
                "id": f"step-{step}",
                "title": f"Tiny GPT, step {step}",
                "file": name,
                "step": step,
                "loss": round(loss, 3),
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "parameters": params,
            }
        )
    return {
        "run": {
            "model": f"byte-level transformer, {LAYERS} blocks, width {D_MODEL}, {HEADS} heads, float32",
            "optimizer": f"AdamW, learning rate {LEARNING_RATE}, weight decay {WEIGHT_DECAY}",
            "data": f"one fixed paragraph of {len(CORPUS)} bytes, batches of {BATCH} windows of {CONTEXT} bytes",
            "seed": SEED,
            "torch": torch.__version__.split("+")[0],
            "platform": f"{platform.system()}-{platform.machine()}",
            "script": "web/scripts/make_demo_presets.py",
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "presets": entries,
    }


def main() -> None:
    manifest = write(OUT)
    (OUT / "presets.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for entry in manifest["presets"]:
        print(f"{entry['file']}: {entry['bytes']} bytes")


if __name__ == "__main__":
    main()
