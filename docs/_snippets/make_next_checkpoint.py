"""Write checkpoint-1100/ by training 3 more AdamW steps from checkpoint-1000/ (run make_checkpoint.py first)."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

torch.manual_seed(1)
model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256))
model.load_state_dict(load_file("checkpoint-1000/model.safetensors"))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
optimizer.load_state_dict(torch.load("checkpoint-1000/optimizer.pt", weights_only=True))
for _ in range(3):
    batch = torch.randn(32, 256)
    optimizer.zero_grad()
    torch.nn.functional.mse_loss(model(batch), batch).backward()
    optimizer.step()

checkpoint = Path("checkpoint-1100")
checkpoint.mkdir(exist_ok=True)
save_file(model.state_dict(), checkpoint / "model.safetensors")
torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
(checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 1100}))
