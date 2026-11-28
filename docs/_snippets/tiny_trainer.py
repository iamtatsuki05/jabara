"""A tiny randomly initialised GPT-2 and a Hugging Face Trainer for it that trains on CPU in a few seconds."""

from typing import Any

import torch
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments
from transformers.trainer_callback import PrinterCallback


def make_arguments(output_dir: str = "out", **kwargs: Any) -> TrainingArguments:
    return TrainingArguments(
        output_dir=output_dir,
        max_steps=4,
        save_steps=2,
        per_device_train_batch_size=4,
        use_cpu=True,
        report_to=[],
        disable_tqdm=True,
        logging_strategy="no",
        **kwargs,
    )


def make_trainer(args: TrainingArguments) -> Trainer:
    torch.manual_seed(0)
    model = GPT2LMHeadModel(
        GPT2Config(vocab_size=64, n_positions=16, n_embd=32, n_layer=2, n_head=2, bos_token_id=0, eos_token_id=1)
    )
    data = [{"input_ids": ids, "labels": ids} for ids in torch.randint(0, 64, (32, 16))]
    trainer = Trainer(model=model, args=args, train_dataset=data, eval_dataset=data[:8])
    trainer.remove_callback(PrinterCallback)  # it prints the training summary, which these pages do not show
    return trainer
