"""Run scripts/integrations/transformers/run_clm.py on CPU with and without --jabara, and resume the Jabara run."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

pytest.importorskip("datasets", reason="run_clm.py needs the integrations group: uv sync --group integrations")
pytest.importorskip("evaluate", reason="run_clm.py needs the integrations group: uv sync --group integrations")

SCRIPT = Path(__file__).parents[2] / "scripts" / "integrations" / "transformers" / "run_clm.py"
WORDS = ["the", "a", "checkpoint", "optimizer", "state", "weight", "compress", "restore", "train", "save", "model"]
STEPS = 6
SAVE_STEPS = 2


def make_inputs(root: Path) -> tuple[Path, Path]:
    g = torch.Generator().manual_seed(0)
    lines = [" ".join(WORDS[i] for i in torch.randint(0, len(WORDS), (12,), generator=g)) for _ in range(40)]
    text = root / "train.txt"
    text.write_text("\n".join(lines) + "\n")

    tokenizer = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.train([str(text)], trainers.WordLevelTrainer(special_tokens=["<unk>", "<eos>"]))
    model_dir = root / "model"
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", eos_token="<eos>")
    fast.model_max_length = 64
    fast.save_pretrained(model_dir)

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=len(fast),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    LlamaForCausalLM(config).save_pretrained(model_dir)
    return model_dir, text


def run(model_dir: Path, text: Path, out: Path, *extra: str) -> subprocess.Popen[bytes]:
    hf_home = out.parent / "hf"
    env = {
        **os.environ,
        "HF_HOME": str(hf_home),
        "HF_DATASETS_CACHE": str(hf_home / "datasets"),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    args = [
        sys.executable,
        str(SCRIPT),
        f"--model_name_or_path={model_dir}",
        f"--train_file={text}",
        f"--output_dir={out}",
        "--do_train",
        "--block_size=16",
        "--per_device_train_batch_size=2",
        f"--max_steps={STEPS}",
        f"--save_steps={SAVE_STEPS}",
        "--learning_rate=1e-2",
        "--seed=0",
        "--use_cpu",
        "--report_to=none",
        "--disable_tqdm=true",
        *extra,
    ]
    with (out.parent / f"{out.name}.log").open("wb") as log:
        return subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)


def wait(process: subprocess.Popen[bytes], out: Path) -> None:
    if process.wait(timeout=300) != 0:
        log = (out.parent / f"{out.name}.log").read_text(errors="replace")
        pytest.fail(f"run_clm.py exited with {process.returncode}:\n{log[-4000:]}")


def snapshot(directory: Path) -> dict[str, tuple[int, bytes]]:
    return {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in directory.iterdir()}


def test_run_clm_with_jabara_matches_the_plain_run_and_resumes(tmp_path: Path) -> None:
    model_dir, text = make_inputs(tmp_path)
    plain, packed, resumed = tmp_path / "plain", tmp_path / "jabara", tmp_path / "resumed"

    # --do_eval needs scikit-learn (evaluate's accuracy metric), which the integrations group installs.
    evaluation = ("--do_eval", "--validation_split_percentage=20")
    processes = [
        run(model_dir, text, plain, *evaluation),
        run(model_dir, text, packed, *evaluation, "--jabara", "--jabara_threads=2"),
    ]
    for process, out in zip(processes, (plain, packed), strict=True):
        wait(process, out)

    checkpoints = [f"checkpoint-{step}" for step in range(SAVE_STEPS, STEPS + 1, SAVE_STEPS)]
    assert sorted(p.name for p in packed.glob("checkpoint-*")) == checkpoints
    for name in checkpoints:
        assert {"model.safetensors", "optimizer.pt"} <= {p.name for p in (plain / name).iterdir()}
        packed_files = {p.name for p in (packed / name).iterdir()}
        assert {"model.safetensors.jbr", "optimizer.pt.jbr"} <= packed_files
        assert sorted(f for f in packed_files if f.endswith((".safetensors", "optimizer.pt"))) == []
    assert (packed / "model.safetensors").read_bytes() == (plain / "model.safetensors").read_bytes()
    assert (plain / "eval_results.json").exists()
    assert (packed / "eval_results.json").exists()

    middle = checkpoints[len(checkpoints) // 2]
    shutil.copytree(packed / middle, resumed / middle)
    before = snapshot(resumed / middle)
    wait(
        run(model_dir, text, resumed, *evaluation, "--jabara", f"--resume_from_checkpoint={resumed / middle}"), resumed
    )
    # Untouched middle checkpoint: the run continued from it instead of training and saving its steps again.
    assert snapshot(resumed / middle) == before
    assert sorted(p.name for p in resumed.glob("checkpoint-*")) == checkpoints[checkpoints.index(middle) :]
    assert (resumed / "model.safetensors").read_bytes() == (packed / "model.safetensors").read_bytes()


LOAD_TRAINING_ARGS = (
    "import sys, torch; a = torch.load(sys.argv[1], weights_only=False); "
    "print(type(a).__module__ + '.' + type(a).__qualname__)"
)


@pytest.mark.parametrize("variant", ["plain", "jabara"])
def test_training_args_load_without_the_script(tmp_path: Path, variant: str) -> None:
    model_dir, text = make_inputs(tmp_path)
    out = tmp_path / variant
    wait(run(model_dir, text, out, *(["--jabara"] if variant == "jabara" else [])), out)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for path in (out / "training_args.bin", next(out.glob("checkpoint-*")) / "training_args.bin"):
        # -I drops the current directory and PYTHON* variables, so only an importable class can load; a class
        # pickled from the script's __main__ (the script is not importable here) would fail.
        loaded = subprocess.run(
            [sys.executable, "-I", "-c", LOAD_TRAINING_ARGS, str(path)],
            cwd=elsewhere,
            capture_output=True,
            text=True,
            check=False,
        )
        assert loaded.returncode == 0, loaded.stderr[-2000:]
        assert loaded.stdout.strip() == "transformers.training_args.TrainingArguments"


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--jabara_threads=0"], "threads must be at least 1"),
        (["--push_to_hub", "--hub_strategy=checkpoint", "--hub_model_id=nobody/x"], "hub_strategy='checkpoint'"),
    ],
)
def test_run_clm_refuses_unsupported_options_before_building_the_trainer(
    tmp_path: Path, options: list[str], message: str
) -> None:
    model_dir, text = make_inputs(tmp_path)
    out = tmp_path / "refused"
    process = run(model_dir, text, out, "--jabara", *options)
    assert process.wait(timeout=300) != 0
    log = (tmp_path / "refused.log").read_text(errors="replace")
    assert message in log
    # Trainer.__init__ creates the Hub repository (init_hf_repo); the refusal must come before it.
    assert "init_hf_repo" not in log
