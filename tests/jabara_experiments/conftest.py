from __future__ import annotations

import hashlib
import io
import os
import shutil
import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from filelock import FileLock, Timeout

from jabara_experiments.llm.train import TrainConfig

REPO = Path(__file__).resolve().parents[2]

WORDS = ["the", "checkpoint", "optimizer", "state", "weight", "moment", "step", "loss", "delta"]


def shared_temp(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A directory every pytest-xdist worker of this session sees: the parent of the workers' base temporary
    directories. Without xdist it is the base directory itself, because its parent outlives the session and a result
    built there would be reused by the next one."""
    base = tmp_path_factory.getbasetemp()
    return base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base


def build_once(out: Path, build: Callable[[], object], *, wait: bool = True) -> bool:
    """Run `build`, which writes `out`, once per test session across pytest-xdist workers, under a file lock beside
    `out`. A marker beside `out`, written after `build` returns, says that it finished; without the marker `out` is
    removed and built again, so a build that failed half way is never read. Returns whether `out` is built, which is
    False only without `wait`, when another worker holds the lock."""
    done = out.with_name(f"{out.name}.done")
    if done.exists():
        return True
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(out.with_name(f"{out.name}.lock")))
    try:
        lock.acquire(timeout=-1 if wait else 0)
    except Timeout:
        return False
    with lock:
        if not done.exists():
            shutil.rmtree(out, ignore_errors=True)
            build()
            done.touch()
    return True


@pytest.fixture(scope="session")
def text_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    words = np.random.default_rng(0).choice(WORDS, size=3000)
    path = tmp_path_factory.mktemp("data") / "text.txt"
    path.write_text(" ".join(words), encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory: pytest.TempPathFactory, text_file: Path) -> Path:
    """A randomly initialised two-layer Llama with tied embeddings and a byte-level BPE tokenizer, saved locally."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<unk>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    tok.train_from_iterator([text_file.read_text(encoding="utf-8")], trainer)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>")
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    out = tmp_path_factory.mktemp("tiny-llama")
    LlamaForCausalLM(config).save_pretrained(out)
    tokenizer.save_pretrained(out)
    return out


@pytest.fixture
def train_config(tiny_model: Path, text_file: Path, tmp_path: Path) -> TrainConfig:
    return make_train_config(tiny_model, text_file, tmp_path / "train")


def make_train_config(model: Path, text: Path, out_dir: Path, **overrides: object) -> TrainConfig:
    fields: dict[str, Any] = {
        "model": str(model),
        "revision": None,
        "random_init": None,
        "optimizer": "adamw",
        "steps": 6,
        "saves": 3,
        "device": "cpu",
        "seed": 0,
        "dataset_url": "https://example.invalid/never-downloaded.txt",
        "dataset_sha256": hashlib.sha256(text.read_bytes()).hexdigest(),
        "dataset_path": text,
        "seq_len": 16,
        "batch_size": 2,
        "lr": 1e-3,
        "weight_decay": 0.01,
        "clip_norm": 1.0,
        "out_dir": out_dir,
    }
    return TrainConfig.model_validate({**fields, **overrides})


@pytest.fixture(scope="session")
def zstd_cli() -> str:
    path = shutil.which("zstd")
    if path is None:
        message = "the zstd command line tool is not on PATH; the tar | zstd baseline needs it"
        if os.environ.get("CI"):
            pytest.fail(message)
        pytest.skip(message)
    return path


def baseline_stream(directory: Path, names: list[str]) -> bytes:
    """The tar of the baseline, built independently of the compare stage: the files in the order given, named
    `<directory name>/<file>`, with modification time, owner, and group zeroed."""

    def normalise(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
        return info

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in names:
            tar.add(directory / name, arcname=f"{directory.name}/{name}", filter=normalise)
    return buf.getvalue()


def only_builtin_codecs(m: pytest.MonkeyPatch) -> None:
    """Only Jabara's own codecs in the registry: tests/jabara registers broken test codecs in the same process, and
    the compare stage runs every registered codec."""
    from jabara.codecs import registry

    builtin = {i: c for i, c in registry._CODECS.items() if c.__module__.startswith("jabara.codecs.")}
    m.setattr(registry, "_CODECS", builtin)


@pytest.fixture
def builtin_codecs(monkeypatch: pytest.MonkeyPatch) -> None:
    only_builtin_codecs(monkeypatch)


class Restores:
    """Every archive the Jabara loaders restored, in call order: what each resume actually read."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import jabara.hf
        import jabara.lightning

        self.paths: list[Path] = []
        # Read where the adapters look them up, as module globals, which monkeypatch then replaces.
        hf_restore: Callable[..., Path] = vars(jabara.hf)["decompress_file"]
        lightning_load: Callable[..., object] = vars(jabara.lightning)["load_state"]

        def restore(path: Path, **kwargs: object) -> Path:
            self.paths.append(Path(path))
            return hf_restore(path, **kwargs)

        def load(path: str | os.PathLike[str], **kwargs: object) -> object:
            self.paths.append(Path(path))
            return lightning_load(path, **kwargs)

        monkeypatch.setattr(jabara.hf, "decompress_file", restore)
        monkeypatch.setattr(jabara.lightning, "load_state", load)
