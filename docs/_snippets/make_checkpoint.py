"""Write checkpoint-1000/, a small checkpoint directory with the files a Hugging Face Trainer saves."""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

torch.manual_seed(0)
model = torch.nn.Linear(16, 16)
optimizer = torch.optim.AdamW(model.parameters())
model(torch.randn(4, 16)).pow(2).mean().backward()
optimizer.step()

checkpoint = Path("checkpoint-1000")
checkpoint.mkdir(exist_ok=True)
save_file(model.state_dict(), checkpoint / "model.safetensors")
torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
(checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 1000}))
