from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from jabara.bench import BenchReport, candidates_for
from jabara.bench import compare as bench_compare
from jabara.files import load_records
from jabara.types import TensorRecord
from jabara_experiments.common.checkpoints import MODEL_FILE, OPTIMIZER_FILE, checkpoint_dir
from jabara_experiments.common.config import load_cli_config
from jabara_experiments.common.results import StaleResultError, read_result, sha256_file
from jabara_experiments.llm import compare as compare_stage
from jabara_experiments.llm.compare import (
    QUANTIZERS,
    CompareConfig,
    CompareResult,
    Section,
    checkpoint_records,
    failures,
    run_compare,
)
from jabara_experiments.vision import train as vision
from jabara_experiments.vision.train import (
    Cifar10,
    VisionTrainConfig,
    VisionTrainResult,
    build_model,
    run_vision_train,
)

from .conftest import REPO, baseline_stream

CONFIG = REPO / "config" / "vision"
DELTAS = ["xor-delta/1", "sub-delta/1"]
LOSSLESS = ["bytegroup-zstd/1", "raw/1", "zipnn/1", "zstd/1"]
# resnet18 with a 10-way head: 62 parameter tensors (20 BatchNorm layers with weight and bias, 20 convolutions, the
# head's weight and bias), and the BatchNorm buffers running_mean, running_var, and num_batches_tracked.
PARAMETER_TENSORS = 62
BN_LAYERS = 20
PAPER_LR = 0.01
STATE_TENSORS = PARAMETER_TENSORS + 3 * BN_LAYERS
TENSORS = STATE_TENSORS + PARAMETER_TENSORS  # the model's state_dict and one momentum buffer per parameter


def smoke_config(out_dir: Path, **overrides: Any) -> VisionTrainConfig:
    """The committed smoke config, with the output directory moved into the test's temporary directory."""
    return load_cli_config(
        VisionTrainConfig, CONFIG / "train/run_vision_train/smoke_cpu.json", out_dir=out_dir, **overrides
    )


def smoke_compare_config(trained: VisionTrainResult, out_dir: Path, zstd: str, **overrides: Any) -> CompareConfig:
    return load_cli_config(
        CompareConfig,
        CONFIG / "compare/run_compare/smoke_cpu.json",
        train_result=trained.config.out_dir / "train.json",
        out_dir=out_dir,
        zstd=zstd,
        **{"repeats": 1, **overrides},
    )


@pytest.fixture(scope="session")
def vision_chain(tmp_path_factory: pytest.TempPathFactory, zstd_cli: str) -> tuple[VisionTrainResult, CompareResult]:
    """The smoke training and the shared compare stage on it, run once per test session: under pytest-xdist the first
    worker to take the file lock runs both, and the others find the finished `train.json` and `compare.json` and read
    them back (both stages skip a finished run). Only Jabara's own codecs are registered, as in `builtin_codecs`:
    tests/jabara registers broken test codecs in the same process."""
    from filelock import FileLock

    from jabara.codecs import registry

    base = tmp_path_factory.getbasetemp()
    # Without xdist the parent of the base directory outlives the session, and a finished result would be reused.
    shared = (base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base) / "vision-chain"
    shared.mkdir(exist_ok=True)
    builtin = {i: c for i, c in registry._CODECS.items() if c.__module__.startswith("jabara.codecs.")}
    with FileLock(shared / ".lock"), pytest.MonkeyPatch.context() as mp:
        mp.setattr(registry, "_CODECS", builtin)
        # zstd -19 on an 89 MB tar takes ten seconds per checkpoint; the language-model tests run the same code at both
        # levels.
        mp.setattr(compare_stage, "ZSTD_LEVELS", (3,))
        trained = run_vision_train(smoke_config(shared / "train"))
        return trained, run_compare(smoke_compare_config(trained, shared / "compare", zstd_cli))


@pytest.fixture
def trained(vision_chain: tuple[VisionTrainResult, CompareResult]) -> VisionTrainResult:
    return vision_chain[0]


@pytest.fixture
def compared(vision_chain: tuple[VisionTrainResult, CompareResult]) -> CompareResult:
    return vision_chain[1]


def stored_by_candidate(report: BenchReport) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in report.rows:
        out[row.candidate] = out.get(row.candidate, 0) + row.stored_bytes
    return out


@pytest.mark.parametrize("path", sorted(CONFIG.glob("train/*/*.json")), ids=lambda p: p.stem)
def test_every_train_config_validates(path: Path) -> None:
    cfg = load_cli_config(VisionTrainConfig, path)
    assert cfg.optimizer == "sgd"
    assert cfg.steps % cfg.saves == 0
    assert path.stem == cfg.out_dir.name
    compare = load_cli_config(CompareConfig, CONFIG / "compare/run_compare" / path.name)
    assert compare.train_result == cfg.out_dir / "train.json"
    assert compare.out_dir.name == path.stem


def test_the_paper_config_pins_cifar10_and_the_gpu_switches() -> None:
    cfg = load_cli_config(VisionTrainConfig, CONFIG / "train/run_vision_train/resnet18_cifar10_sgd.json")
    assert isinstance(cfg.data, Cifar10)
    assert cfg.device == "cuda"
    assert cfg.data.url == "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    assert cfg.data.sha256 == "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
    assert (cfg.steps, cfg.saves, cfg.save_steps) == (300, 3, [100, 200, 300])
    assert (cfg.momentum, cfg.lr) == (0.9, PAPER_LR)


def test_the_config_refuses_a_run_that_cannot_save_evenly_or_draw_its_batch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="multiple of saves"):
        smoke_config(tmp_path, steps=7)
    with pytest.raises(ValueError, match="exceeds the 16 synthetic images"):
        smoke_config(tmp_path, batch_size=17)


def test_train_writes_a_complete_result(trained: VisionTrainResult) -> None:
    cfg = trained.config
    assert read_result(cfg.out_dir / "train.json", VisionTrainResult) == trained
    assert len(trained.loss) == 3
    assert all(math.isfinite(x) for x in trained.loss)
    assert trained.learning_rate == [trained.config.lr] * trained.config.steps == [0.05] * 3
    assert [c.step for c in trained.checkpoints] == [1, 2, 3]
    assert trained.environment.device == "cpu"
    assert trained.expected_bit_reproducible
    assert trained.cudnn_conv_fp32_precision is None
    assert trained.parameters == sum(p.numel() for p in build_model().parameters()) == 11_181_642
    assert (trained.data.kind, trained.data.images, trained.data.archive_sha256) == ("synthetic", 16, None)
    assert trained.torchvision_version == __import__("torchvision").__version__
    for c in trained.checkpoints:
        assert [f.name for f in c.files] == [MODEL_FILE, OPTIMIZER_FILE]
        for f in c.files:
            assert sha256_file(checkpoint_dir(cfg.out_dir, c.step) / f.name) == f.sha256


def test_the_model_is_resnet18_and_only_its_identity_pool_differs() -> None:
    from torchvision.models import resnet18

    torch.manual_seed(0)
    ours = build_model().eval()
    torch.manual_seed(0)
    stock = resnet18(weights=None, num_classes=10).eval()
    assert not any(isinstance(m, torch.nn.AdaptiveAvgPool2d) for m in ours.modules())
    assert list(ours.state_dict()) == list(stock.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(ours.state_dict().values(), stock.state_dict().values(), strict=True))
    x = torch.randn(4, 3, 32, 32)
    assert torch.equal(ours(x), stock(x))
    ours.train()
    stock.train()
    assert torch.equal(ours(x), stock(x))
    assert all(torch.equal(a, b) for a, b in zip(ours.state_dict().values(), stock.state_dict().values(), strict=True))


def test_checkpoint_tensors_have_the_documented_roles(trained: VisionTrainResult) -> None:
    """Every tensor of `model.safetensors` is `weight` (parameters, BatchNorm running statistics, and the integer
    `num_batches_tracked`), every momentum buffer is `momentum`, and nothing is `other`."""
    state = build_model().state_dict()
    params = [p.shape for p in build_model().parameters()]
    assert len(state) == STATE_TENSORS == 122
    assert len(params) == PARAMETER_TENSORS
    for c in trained.checkpoints:
        src = checkpoint_dir(trained.config.out_dir, c.step)
        for records in (load_records(src), checkpoint_records(src, trained.config.optimizer)):
            by_role: dict[str, list[TensorRecord]] = {}
            for r in records:
                by_role.setdefault(r.meta.role, []).append(r)
            assert {k: len(v) for k, v in by_role.items()} == {"weight": STATE_TENSORS, "momentum": PARAMETER_TENSORS}
            weights = {r.meta.name.removeprefix(f"{MODEL_FILE}/"): r for r in by_role["weight"]}
            assert set(weights) == set(state)
            for name, r in weights.items():
                kind = name.rsplit(".", 1)[-1]
                assert r.meta.shape == tuple(state[name].shape)
                assert r.meta.dtype == ("int64" if kind == "num_batches_tracked" else "float32")
            counts = [np.frombuffer(r.data, dtype="<i8") for n, r in weights.items() if n.endswith("batches_tracked")]
            assert len(counts) == BN_LAYERS
            assert all(a.tolist() == [c.step] for a in counts)
            momentum = sorted(by_role["momentum"], key=lambda r: int(r.meta.name.split("/")[-2]))
            assert [r.meta.name for r in momentum] == [
                f"{OPTIMIZER_FILE}/sgd/state/{i}/momentum_buffer" for i in range(62)
            ]
            assert [r.meta.shape for r in momentum] == [tuple(s) for s in params]
            assert all(r.meta.dtype == "float32" for r in momentum)


def test_the_optimizer_file_holds_sgd_momentum_buffers_and_the_constant_learning_rate(
    trained: VisionTrainResult,
) -> None:
    cfg = trained.config
    for c in trained.checkpoints:
        saved = torch.load(checkpoint_dir(cfg.out_dir, c.step) / OPTIMIZER_FILE, weights_only=True)
        assert list(saved) == ["sgd"]
        assert set(saved["sgd"]["state"]) == set(range(PARAMETER_TENSORS))
        assert all(set(s) == {"momentum_buffer"} for s in saved["sgd"]["state"].values())
        (group,) = saved["sgd"]["param_groups"]
        assert (group["momentum"], group["weight_decay"], group["params"]) == (
            0.9,
            1e-4,
            list(range(PARAMETER_TENSORS)),
        )
        assert group["lr"] == cfg.lr


def test_checkpoints_reload_into_the_model_and_the_optimizer(trained: VisionTrainResult) -> None:
    from safetensors.torch import load_file, load_model

    for c in trained.checkpoints:
        src = checkpoint_dir(trained.config.out_dir, c.step)
        model = build_model()
        missing, unexpected = load_model(model, src / MODEL_FILE)
        assert not missing
        assert not unexpected
        saved = load_file(src / MODEL_FILE)
        assert all(torch.equal(model.state_dict()[n], t) for n, t in saved.items())
        opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        file_state = torch.load(src / OPTIMIZER_FILE, weights_only=True)["sgd"]
        opt.load_state_dict(file_state)
        for i, per_param in opt.state_dict()["state"].items():
            assert torch.equal(per_param["momentum_buffer"], file_state["state"][i]["momentum_buffer"])


def test_batches_are_a_function_of_the_data_the_seed_and_the_step(tmp_path: Path) -> None:
    cfg = smoke_config(tmp_path)
    images, labels, data = vision._load_data(cfg)
    assert images.shape == (16, 32, 32, 3)
    assert images.dtype == np.uint8
    assert labels.dtype == np.dtype("<i8")
    assert vision._load_data(cfg)[2] == data
    x, y = vision._batch(images, labels, cfg, 3)
    chosen = np.random.default_rng([0, 3]).choice(16, size=4, replace=False)
    mean, std = (
        np.array(vision.MEAN, dtype="f4").reshape(1, 3, 1, 1),
        np.array(vision.STD, dtype="f4").reshape(1, 3, 1, 1),
    )
    expected = (images[chosen].transpose(0, 3, 1, 2).astype("f4") / 255 - mean) / std
    assert np.allclose(x.numpy(), expected, atol=1e-6)
    assert y.tolist() == labels[chosen].tolist()
    assert len(set(chosen.tolist())) == 4
    for other in (
        vision._batch(images, labels, cfg, 4)[0],
        vision._batch(images, labels, cfg.model_copy(update={"seed": 1}), 3)[0],
    ):
        assert not torch.equal(x, other)
    assert torch.equal(vision._batch(images, labels, cfg, 3)[0], x)


def test_training_on_cpu_is_reproducible(trained: VisionTrainResult, tmp_path: Path) -> None:
    again = run_vision_train(trained.config.model_copy(update={"out_dir": tmp_path}))
    assert again.loss == trained.loss
    assert again.data == trained.data
    assert [f.sha256 for c in again.checkpoints for f in c.files] == [
        f.sha256 for c in trained.checkpoints for f in c.files
    ]


def test_train_skips_the_same_run_and_reruns_a_changed_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = smoke_config(tmp_path)
    first = run_vision_train(cfg)
    result_file = cfg.out_dir / "train.json"
    stamp = result_file.stat().st_mtime_ns
    assert run_vision_train(cfg) == first
    assert result_file.stat().st_mtime_ns == stamp
    changed = run_vision_train(cfg.model_copy(update={"lr": 0.01}))
    assert changed.run_key != first.run_key
    assert changed.loss != first.loss
    assert read_result(result_file, VisionTrainResult) == changed
    monkeypatch.setattr("torchvision.__version__", "0.0.0")
    other_torchvision = run_vision_train(cfg.model_copy(update={"lr": 0.01}))
    assert other_torchvision.run_key != changed.run_key
    assert other_torchvision.torchvision_version == "0.0.0"
    monkeypatch.setattr("jabara_experiments.common.environment.code_fingerprint", lambda: "edited code")
    assert run_vision_train(cfg.model_copy(update={"lr": 0.01})).run_key != other_torchvision.run_key


def test_train_reruns_when_a_checkpoint_changed(tmp_path: Path) -> None:
    cfg = smoke_config(tmp_path)
    run_vision_train(cfg)
    target = checkpoint_dir(cfg.out_dir, 2) / OPTIMIZER_FILE
    original = target.read_bytes()
    target.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    run_vision_train(cfg)
    assert target.read_bytes() == original


def test_an_interrupted_training_leaves_no_older_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = smoke_config(tmp_path)
    run_vision_train(cfg)

    def interrupted(*args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("jabara_experiments.common.checkpoints.save_checkpoint", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_vision_train(cfg.model_copy(update={"lr": 0.01}))
    assert not (cfg.out_dir / "train.json").exists()


def test_cifar10_is_checked_against_its_pinned_hash_before_torchvision_opens_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(*args: object, **kwargs: object) -> None:
        raise AssertionError("torchvision opened an archive that did not match the pinned SHA-256")

    monkeypatch.setattr("torchvision.datasets.CIFAR10", never)
    downloads: list[str] = []

    def fetch(url: str, path: Path) -> None:
        downloads.append(url)
        Path(path).write_bytes(b"not the archive")

    monkeypatch.setattr("urllib.request.urlretrieve", fetch)
    source = Cifar10(kind="cifar10", url="https://example.invalid/c.tar.gz", sha256="0" * 64, root=tmp_path / "raw")
    with pytest.raises(ValueError, match="differs from the pinned"):
        vision._load_cifar10(source)
    assert downloads == [source.url]
    assert not (source.root / vision.CIFAR10_FILE).exists()
    assert not list(source.root.glob("*.download"))
    (source.root / vision.CIFAR10_FILE).write_bytes(b"another file")
    with pytest.raises(ValueError, match="differs from the pinned"):
        vision._load_cifar10(source)
    assert downloads == [source.url]


def test_the_shared_compare_stage_runs_on_the_vision_run(trained: VisionTrainResult, compared: CompareResult) -> None:
    assert compared.train == trained
    assert read_result(compared.config.out_dir / "compare.json", CompareResult) == compared
    assert [json.loads(compared.train.model_dump_json())["config"]["optimizer"]] == ["sgd"]
    assert all(not failures(c) for c in compared.checkpoints)
    assert [[s.name for s in c.sections] for c in compared.checkpoints] == [
        ["lossless", "quant8"],
        ["lossless", "quant8", "delta_prev"],
        ["lossless", "quant8", "delta_prev", "delta_first"],
    ]
    assert [s.base_step for s in compared.checkpoints[2].sections] == [None, None, 2, 1]
    expected = {
        "lossless": LOSSLESS,
        "quant8": list(QUANTIZERS),
        "delta_prev": DELTAS,
        "delta_first": DELTAS,
    }
    for ckpt in compared.checkpoints:
        assert ckpt.dtypes == {"momentum": ["float32"], "weight": ["float32", "int64"]}
        for section in ckpt.sections:
            rows = section.report.rows
            assert ({r.role for r in rows}, [t.candidate for t in section.totals]) == (
                {"weight", "momentum"},
                expected[section.name],
            )
            assert all(r.bit_exact for r in rows if r.lossless)
            assert all(r.fallback_tensors == 0 for r in rows)
        assert all((a.tensors, a.identical, a.errors) == (TENSORS, TENSORS, []) for a in ckpt.archive_checks)
        assert [t.level for t in ckpt.tar_zstd] == [3]
        assert all(t.bit_exact for t in ckpt.tar_zstd)


def test_the_bfloat16_cast_covers_the_float32_weights_and_not_the_counters(
    trained: VisionTrainResult, compared: CompareResult
) -> None:
    from safetensors.torch import load_file

    for c, ckpt in zip(trained.checkpoints, compared.checkpoints, strict=True):
        weights = load_file(checkpoint_dir(trained.config.out_dir, c.step) / MODEL_FILE)
        floats = {n: w for n, w in weights.items() if w.dtype == torch.float32}
        assert len(floats) == STATE_TENSORS - BN_LAYERS
        error = max(float((w.to(torch.bfloat16).float() - w).abs().max()) for w in floats.values())
        assert error > 0
        for total in ckpt.bf16_cast.totals:
            assert total.max_abs_err == error
            assert total.coding_bit_exact
            assert not total.lossless
            assert total.raw_bytes == sum(w.numel() * 4 for w in floats.values())


def test_the_lossy_weight_errors_are_also_recorded_over_the_trained_parameters_alone(
    trained: VisionTrainResult, compared: CompareResult
) -> None:
    """`weight_parameters` is what the `weight` rows of `quant8` and `bf16_cast` would say without the BatchNorm running
    statistics and counters, recomputed here from the files with `jabara.bench.compare` and torch."""
    names = {f"{MODEL_FILE}/{n}" for n, _ in build_model().named_parameters()}
    raw = json.loads((compared.config.out_dir / "compare.json").read_text())["checkpoints"]
    for c, ckpt, in_json in zip(trained.checkpoints, compared.checkpoints, raw, strict=True):
        records = load_records(checkpoint_dir(trained.config.out_dir, c.step))
        params = [r for r in records if r.meta.name in names]
        assert len(params) == PARAMETER_TENSORS
        again = bench_compare(params, candidates_for(QUANTIZERS), threads=compared.config.threads)
        parameter_error = {r.candidate: r.max_abs_err for r in again.rows if r.max_abs_err is not None}
        assert len(parameter_error) == len(QUANTIZERS)
        assert ckpt.weight_parameters is not None
        assert in_json["weight_parameters"]["tensors"] == PARAMETER_TENSORS
        assert ckpt.weight_parameters.elements == trained.parameters
        assert ckpt.weight_parameters.quant8 == parameter_error
        quant8 = next(s for s in ckpt.sections if s.name == "quant8")
        for row in quant8.report.rows:
            if row.role == "weight":
                assert row.max_abs_err is not None
                assert parameter_error[row.candidate] <= row.max_abs_err
        weights = [torch.from_numpy(np.frombuffer(r.data, dtype="<f4").copy()) for r in params]
        cast_error = max(float((w.to(torch.bfloat16).float() - w).abs().max()) for w in weights)
        assert ckpt.weight_parameters.bf16_cast == cast_error <= ckpt.bf16_cast.totals[0].max_abs_err
    # With running statistics in the row, the last checkpoint's row error is larger than the parameters' alone.
    last = compared.checkpoints[-1]
    assert last.weight_parameters is not None
    assert last.weight_parameters.bf16_cast < last.bf16_cast.totals[0].max_abs_err
    assert all(
        last.weight_parameters.quant8[t.candidate] < t.max_abs_err
        for t in next(s for s in last.sections if s.name == "quant8").totals
        if t.max_abs_err is not None
    )


def test_compare_numbers_match_a_recomputation_from_the_files(
    trained: VisionTrainResult, compared: CompareResult, zstd_cli: str, tmp_path: Path
) -> None:
    """Sizes per role, delta rows, and the tar | zstd baseline recomputed from the checkpoint files with the library's
    own loader, `tarfile`, and the zstd command line tool, not with the compare stage's helpers."""
    dirs = [checkpoint_dir(trained.config.out_dir, c.step) for c in trained.checkpoints]
    threads = compared.config.threads
    last = len(compared.checkpoints) - 1
    expected_bases = [(None, None), (0, None), (1, 0)]
    for i, ckpt in enumerate(compared.checkpoints):
        by_name: dict[str, Section] = {s.name: s for s in ckpt.sections}
        # Raw bytes per role from the files: model.safetensors is 8 bytes, its JSON header, then the tensor data, and
        # every momentum buffer is one FP32 value per parameter element.
        data = (
            (dirs[i] / MODEL_FILE).stat().st_size
            - 8
            - int.from_bytes((dirs[i] / MODEL_FILE).read_bytes()[:8], "little")
        )
        raw = {"weight": data, "momentum": 4 * trained.parameters}
        assert {role: {r.raw_bytes for r in by_name["lossless"].report.rows if r.role == role} for role in raw} == {
            role: {n} for role, n in raw.items()
        }
        # The codec sizes are recomputed for the last checkpoint, whose sections cover both delta bases; every
        # checkpoint's raw bytes, base steps, and tar | zstd baseline are checked.
        records = load_records(dirs[i]) if i == last else []
        if i == last:
            again = bench_compare(records, candidates_for(["zstd/1", "bytegroup-zstd/1"]), threads=threads)
            sizes = {(r.candidate, r.role): r.stored_bytes for r in by_name["lossless"].report.rows}
            assert {(r.candidate, r.role): r.stored_bytes for r in again.rows} == {
                k: sizes[k] for k in sizes if k[0] in {"zstd/1", "bytegroup-zstd/1"}
            }
        for name, base_index in zip(("delta_prev", "delta_first"), expected_bases[i], strict=True):
            if base_index is None:
                assert name not in by_name
                continue
            section = by_name[name]
            assert section.base_step == trained.checkpoints[base_index].step
            if i == last:
                deltas = bench_compare(
                    records, candidates_for(DELTAS), base=load_records(dirs[base_index]), threads=threads
                )
                assert stored_by_candidate(section.report) == stored_by_candidate(deltas)

        files = trained.checkpoints[i].files
        on_disk = sum((dirs[i] / f.name).stat().st_size for f in files)
        tar_path = tmp_path / f"{i}.tar"
        tar_path.write_bytes(baseline_stream(dirs[i], [f.name for f in files]))
        for row in ckpt.tar_zstd:
            assert row.files_bytes == sum(f.bytes for f in files) == on_disk
            assert row.tar_bytes == tar_path.stat().st_size
            cmd = [zstd_cli, f"-{row.level}", f"-T{threads}", "-q", "-c"]
            with tar_path.open("rb") as stdin:
                assert row.stored_bytes == len(
                    subprocess.run(cmd, stdin=stdin, capture_output=True, check=True).stdout
                )


def test_compare_refuses_a_checkpoint_changed_after_training_and_a_stale_result(zstd_cli: str, tmp_path: Path) -> None:
    trained = run_vision_train(smoke_config(tmp_path / "train"))
    target = checkpoint_dir(trained.config.out_dir, 2) / MODEL_FILE
    data = bytearray(target.read_bytes())
    data[-1] ^= 1
    target.write_bytes(bytes(data))
    with pytest.raises(RuntimeError, match="SHA-256 differs"):
        run_compare(smoke_compare_config(trained, tmp_path / "compare", zstd_cli))
    assert not (tmp_path / "compare" / "compare.json").exists()


def test_the_train_result_is_read_as_a_vision_run_and_refused_when_a_checkpoint_changed(tmp_path: Path) -> None:
    from jabara_experiments.llm.compare import TRAIN_RUN

    trained = run_vision_train(smoke_config(tmp_path))
    path = trained.config.out_dir / "train.json"
    read = read_result(path, TRAIN_RUN)
    assert isinstance(read, VisionTrainResult)
    assert read == trained
    changed = checkpoint_dir(trained.config.out_dir, 2) / OPTIMIZER_FILE
    original = changed.read_bytes()
    changed.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(StaleResultError, match="SHA-256 differs"):
        read_result(path, TRAIN_RUN)
