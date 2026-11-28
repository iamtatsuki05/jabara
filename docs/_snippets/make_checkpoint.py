"""Write checkpoint-1000/, a small checkpoint directory with the files a Hugging Face Trainer saves."""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
for _ in range(3):
    batch = torch.randn(32, 256)
    optimizer.zero_grad()
    torch.nn.functional.mse_loss(model(batch), batch).backward()
    optimizer.step()

checkpoint = Path("checkpoint-1000")
checkpoint.mkdir(exist_ok=True)
save_file(model.state_dict(), checkpoint / "model.safetensors")
torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
(checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 1000}))
