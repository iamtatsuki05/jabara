"""Write runs/seed-0/ and runs/seed-1/, two small runs that each keep checkpoint-2/ and checkpoint-4/."""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

for seed in (0, 1):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(1, 5):
        batch = torch.randn(32, 256)
        optimizer.zero_grad()
        torch.nn.functional.mse_loss(model(batch), batch).backward()
        optimizer.step()
        if step % 2 == 0:
            checkpoint = Path(f"runs/seed-{seed}/checkpoint-{step}")
            checkpoint.mkdir(parents=True, exist_ok=True)
            save_file(model.state_dict(), checkpoint / "model.safetensors")
            torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
            (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": step}))
