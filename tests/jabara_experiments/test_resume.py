from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import pytest
import torch

from jabara.files import decompress_file
from jabara.torch import tensor_records
from jabara_experiments.common.checkpoints import expected_bit_reproducible
from jabara_experiments.common.results import StaleResultError, read_result, sha256_file
from jabara_experiments.llm import resume
from jabara_experiments.llm.resume import ResumeConfig, ResumeResult, failures, run_resume
from jabara_experiments.llm.train import TrainConfig, TrainResult, run_train

from .conftest import REPO, Restores, make_train_config

if TYPE_CHECKING:

    class _LossOutput(Protocol):
        """The part of a transformers model output that `multiply` scales."""

        loss: torch.Tensor


LOSSY = ["quant8-linear/1", "quant8-log/1"]
ROLES = {"adamw": ["adam_m", "adam_v"], "muon": ["adam_m", "adam_v", "momentum"]}
RESUME_STEPS = 4


def resume_config(trained: TrainResult, out_dir: Path, **overrides: object) -> ResumeConfig:
    fields: dict[str, Any] = {
        "train_result": trained.config.out_dir / "train.json",
        "out_dir": out_dir,
        "from_step": 2,
        "resume_steps": RESUME_STEPS,
        "threads": 2,
        "lossy_codecs": LOSSY,
        "lossy_roles": ROLES[trained.config.optimizer],
    }
    return ResumeConfig.model_validate({**fields, **overrides})


@pytest.fixture(scope="module", params=["adamw", "muon"])
def resumed(
    request: pytest.FixtureRequest, tiny_model: Path, text_file: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[ResumeResult, list[Path]]:
    out = tmp_path_factory.mktemp(f"resume-{request.param}")
    trained = run_train(make_train_config(tiny_model, text_file, out / "train", optimizer=request.param))
    with pytest.MonkeyPatch.context() as m:
        restores = Restores(m)
        return run_resume(resume_config(trained, out / "resume")), restores.paths


def test_a_lossless_resume_reproduces_the_original_bit_for_bit_on_cpu(
    resumed: tuple[ResumeResult, list[Path]],
) -> None:
    result, _ = resumed
    assert read_result(result.config.out_dir / "resume.json", ResumeResult) == result
    assert failures(result) == []
    for fw in (result.hf, result.lightning):
        assert [r.name for r in fw.runs] == ["original_a", "original_b", "jabara"] + (
            LOSSY if fw.framework == "hf" else []
        )
        diffs = {d.run: d for d in fw.diffs}
        # NUMBERS-NEEDED.md: resume-maxdiff-hf, resume-maxdiff-lightning, resume-maxdiff-baseline.
        for name in ("jabara", "original_b"):
            assert (diffs[name].max_abs, diffs[name].final_abs, diffs[name].identical_steps) == (0.0, 0.0, 4)
            assert fw.run(name).loss == fw.run("original_a").loss
        # The frameworks train the training stage's steps on its batches: the same losses, bit for bit.
        assert diffs["original_a"].against == "train_stage"
        assert diffs["original_a"].max_abs == 0.0
        assert fw.loss_before + fw.run("original_a").loss == result.train.loss[:6]
        for run in fw.runs:
            assert run.batch_sha256 == result.pinned_batch_sha256[2:6]
            exact = run.name in ("original_a", "original_b", "jabara")
            assert (run.loaded_state_sha256 == fw.saved_state_sha256) == exact
            assert all(e == 0.0 for e in run.optimizer_max_abs_err.values()) == exact


def test_each_jabara_run_resumed_from_its_own_archives(resumed: tuple[ResumeResult, list[Path]]) -> None:
    result, restored = resumed
    hf = {c.arm: c for c in result.hf.checkpoints}
    for arm in ["jabara", *LOSSY]:
        assert {f.name for f in hf[arm].files} >= {"model.safetensors.jbr", "optimizer.pt.jbr", "trainer_state.json"}
        assert not {"model.safetensors", "optimizer.pt"} & {f.name for f in hf[arm].files}
    assert {"model.safetensors", "optimizer.pt"} <= {f.name for f in hf["original"].files}
    expected = [
        hf[arm].path / name for arm in ["jabara", *LOSSY] for name in ("model.safetensors.jbr", "optimizer.pt.jbr")
    ]
    lightning = {c.arm: c.path for c in result.lightning.checkpoints}
    assert restored == [*expected, lightning["jabara"]]
    # Each run's own record of what it read agrees with the spy.
    assert [p for fw in (result.hf, result.lightning) for r in fw.runs for p in r.read_archives] == restored
    assert lightning["original"].read_bytes()[:2] == b"PK"  # torch.save's zip file
    assert "weight" in {a.role for a in result.lightning.checkpoints[1].archives}


def test_a_lossy_resume_records_the_tensor_error_and_its_losses(resumed: tuple[ResumeResult, list[Path]]) -> None:
    result, _ = resumed
    roles = result.config.lossy_roles
    hf = {c.arm: c for c in result.hf.checkpoints}
    for codec in LOSSY:
        archives = {a.role: a for a in hf[codec].archives}
        assert set(roles) < set(archives)
        for role, a in archives.items():
            if role in roles:
                assert a.codecs == [codec]
                assert a.max_abs_err is not None
                assert a.max_abs_err > 0
            else:
                assert a.max_abs_err is None
                assert codec not in a.codecs
        run = result.hf.run(codec)
        assert len(run.loss) == RESUME_STEPS
        assert all(math.isfinite(x) for x in run.loss)
        assert all(run.optimizer_max_abs_err[r] > 0 for r in roles)
        assert run.optimizer_max_abs_err["step"] == 0.0
        diff = next(d for d in result.hf.diffs if d.run == codec)
        assert diff.against == "original_a"
        assert diff.max_abs is not None
        assert diff.max_abs > 0


def _max_abs_by_role(state: object, other: object) -> dict[str, float]:
    ref = {r.meta.name: r for r in tensor_records(other)}
    out: dict[str, float] = {}
    for r in tensor_records(state):
        a = torch.frombuffer(bytearray(r.data), dtype=torch.float32)
        b = torch.frombuffer(bytearray(ref[r.meta.name].data), dtype=torch.float32)
        out[r.meta.role] = max(out.get(r.meta.role, 0.0), float((a.double() - b.double()).abs().max()))
    return out


def test_resume_numbers_match_a_recomputation_from_the_files(
    resumed: tuple[ResumeResult, list[Path]], tmp_path: Path
) -> None:
    """The loss differences from the logged losses with plain Python, the tensor error of each lossy checkpoint from
    its files with `decompress_file` and `torch.load`, and the file sizes from the files."""
    result, _ = resumed
    for fw in (result.hf, result.lightning):
        reference = fw.run("original_a").loss
        for d in fw.diffs:
            if d.against == "original_a":
                pairs = list(zip(fw.run(d.run).loss, reference, strict=True))
                assert d.max_abs == max(abs(a - b) for a, b in pairs)
                assert d.final_abs == abs(pairs[-1][0] - pairs[-1][1])
        for ckpt in fw.checkpoints:
            for f in ckpt.files:
                path = ckpt.path / f.name if ckpt.path.is_dir() else ckpt.path
                assert (f.bytes, f.sha256) == (path.stat().st_size, sha256_file(path))
    hf = {c.arm: c for c in result.hf.checkpoints}
    original = torch.load(hf["original"].path / "optimizer.pt", weights_only=True)
    for codec in LOSSY:
        out = tmp_path / codec.replace("/", "_")
        out.mkdir()
        (out / "optimizer.pt.jbr").write_bytes((hf[codec].path / "optimizer.pt.jbr").read_bytes())
        restored = torch.load(decompress_file(out / "optimizer.pt.jbr"), weights_only=True)
        errors = _max_abs_by_role(restored, original)
        assert errors == result.hf.run(codec).optimizer_max_abs_err
        archived = {a.role: a.max_abs_err for a in hf[codec].archives}
        assert all(archived[r] == errors[r] for r in result.config.lossy_roles)


def test_failures_finds_a_wrong_batch_an_original_file_and_a_swapped_codec(
    resumed: tuple[ResumeResult, list[Path]],
) -> None:
    result, _ = resumed
    hf = result.hf
    run = hf.runs[2].model_copy(update={"batch_sha256": hf.runs[2].batch_sha256[::-1]})
    assert failures(
        result.model_copy(update={"hf": hf.model_copy(update={"runs": [*hf.runs[:2], run, *hf.runs[3:]]})})
    )
    jabara = hf.checkpoints[1]
    files = [*jabara.files, jabara.files[0].model_copy(update={"name": "optimizer.pt"})]
    broken = [hf.checkpoints[0], jabara.model_copy(update={"files": files}), *hf.checkpoints[2:]]
    assert (
        "hf jabara: originals ['optimizer.pt'], "
        in failures(result.model_copy(update={"hf": hf.model_copy(update={"checkpoints": broken})}))[0]
    )
    # A lossy run whose measured optimizer error is not the error its archive recorded: here the two lossy runs'
    # errors swapped.
    linear, log = hf.run(LOSSY[0]), hf.run(LOSSY[1])
    runs = [
        *hf.runs[:3],
        linear.model_copy(update={"optimizer_max_abs_err": log.optimizer_max_abs_err}),
        log.model_copy(update={"optimizer_max_abs_err": linear.optimizer_max_abs_err}),
    ]
    found = failures(result.model_copy(update={"hf": hf.model_copy(update={"runs": runs})}))
    for codec in LOSSY:
        for role in result.config.lossy_roles:
            assert any(b.startswith(f"hf {codec} {role}: error after the load ") for b in found)
    swapped = [*hf.checkpoints[:2], hf.checkpoints[3].model_copy(update={"arm": LOSSY[0]})]
    assert any(
        "codecs ['quant8-log/1']" in b
        for b in failures(result.model_copy(update={"hf": hf.model_copy(update={"checkpoints": swapped})}))
    )


def test_each_run_name_matches_what_its_resume_read(
    train_config: TrainConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the `original_b` and `jabara` resumes swapped, each run's name no longer matches the files it read, and
    the stage fails for both frameworks."""
    plan = resume._resume_plan

    def swapped(arms: list[str]) -> list[tuple[str, str]]:
        named = {name: arm for name, arm in plan(arms)}
        named["original_b"], named["jabara"] = named["jabara"], named["original_b"]
        return list(named.items())

    monkeypatch.setattr(resume, "_resume_plan", swapped)
    with pytest.raises(RuntimeError, match="resume failed") as raised:
        run_resume(resume_config(run_train(train_config), tmp_path, resume_steps=2))
    message = str(raised.value)
    for fw in ("hf", "lightning"):
        assert f"{fw} original_b: resumed from checkpoint jabara" in message
        assert f"{fw} jabara: resumed from checkpoint original" in message
    failed = read_result(tmp_path / "resume.failed.json", ResumeResult)
    assert failed.hf.run("jabara").read_archives == []
    assert failed.lightning.run("jabara").read_archives == []
    assert [p.name for p in failed.hf.run("original_b").read_archives] == ["model.safetensors.jbr", "optimizer.pt.jbr"]


def flip_top_mantissa_bit(t: torch.Tensor) -> None:
    t.view(-1)[:1].view(torch.int32).bitwise_xor_(1 << 22)


def test_the_restored_state_is_compared_tensor_by_tensor(
    train_config: TrainConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One flipped bit in one weight of each framework's jabara run, after the restore: the losses need not show it,
    and `restored_state` names the tensor."""
    from safetensors.torch import load_file, save_file

    import jabara.hf
    import jabara.lightning

    weight = "model.layers.0.self_attn.q_proj.weight"
    hf_restore: Callable[..., Path] = vars(jabara.hf)["decompress_file"]
    lightning_load: Callable[..., object] = vars(jabara.lightning)["load_state"]

    def restore(path: Path, **kwargs: object) -> Path:
        out = hf_restore(path, **kwargs)
        if path.name == "model.safetensors.jbr" and path.parent.parent.name == "jabara":
            restored = path.with_suffix("")
            tensors = load_file(restored)
            flip_top_mantissa_bit(tensors[weight])
            save_file(tensors, restored, metadata={"format": "pt"})
        return out

    def load(path: str | os.PathLike[str], **kwargs: object) -> object:
        state: Any = lightning_load(path, **kwargs)
        flip_top_mantissa_bit(state["state_dict"][f"net.{weight}"])
        return state

    monkeypatch.setattr(jabara.hf, "decompress_file", restore)
    monkeypatch.setattr(jabara.lightning, "load_state", load)
    with pytest.raises(RuntimeError, match="resume failed") as raised:
        run_resume(resume_config(run_train(train_config), tmp_path, lossy_codecs=LOSSY[:1]))
    failed = read_result(tmp_path / "resume.failed.json", ResumeResult)
    for fw in (failed.hf, failed.lightning):
        assert f"{fw.framework} jabara: restored tensors differ from the saved state: ['model/{weight}']" in str(
            raised.value
        )
        flipped = fw.run("jabara").restored_state
        assert (flipped.identical, flipped.differing) == (False, [f"model/{weight}"])
        for name in ("original_a", "original_b"):
            state = fw.run(name).restored_state
            assert (state.identical, state.differing) == (True, [])
            assert state.tensors == flipped.tensors > len(fw.run(name).optimizer_max_abs_err)
    lossy = failed.hf.run(LOSSY[0]).restored_state
    assert not lossy.identical
    assert all(n.startswith("optimizer/") for n in lossy.differing)


def inject_losses(
    monkeypatch: pytest.MonkeyPatch, hf: dict[str, dict[int, float]], lightning: dict[str, dict[int, float]]
) -> None:
    """Multiplies the model's loss by `factor` at training step `step` of a resumed run, inside the framework, before
    the framework logs it: `hf` maps a run name to `{step: factor}`, `lightning` a checkpoint arm (`original` covers
    `original_a` and `original_b`)."""
    from jabara_experiments.llm import frameworks

    def multiply(model: torch.nn.Module, factors: dict[int, float], step: Callable[[], int]) -> None:
        def hook(
            module: torch.nn.Module,
            args: tuple[object, ...],
            kwargs: dict[str, object],
            output: _LossOutput,
        ) -> _LossOutput:
            if module.training and step() in factors:
                output.loss = output.loss * factors[step()]
            return output

        model.register_forward_hook(hook, with_kwargs=True)

    hf_init, lightning_start = frameworks.HFRun.__init__, frameworks.LightningRun.on_train_start

    def init(self: frameworks.HFRun, cfg: TrainConfig, tokens: torch.Tensor, steps: int, out_dir: Path) -> None:
        hf_init(self, cfg, tokens, steps, out_dir)
        trainer = self.trainer
        assert trainer.model is not None
        multiply(trainer.model, hf.get(out_dir.name, {}), lambda: trainer.state.global_step + 1)

    def start(self: frameworks.LightningRun) -> None:
        lightning_start(self)
        arm = Path(self.trainer.ckpt_path).stem if self.trainer.ckpt_path else ""
        multiply(self.net, lightning.get(arm, {}), lambda: self.global_step + 1)

    monkeypatch.setattr(frameworks.HFRun, "__init__", init)
    monkeypatch.setattr(frameworks.LightningRun, "on_train_start", start)


def test_a_diverged_lossy_run_records_where_it_diverged(
    train_config: TrainConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lossy run whose loss turns NaN or infinite keeps that loss at that step, in resume.json too, and its
    difference says where it diverged instead of giving a number."""
    cfg = resume_config(run_train(train_config), tmp_path)
    inject_losses(monkeypatch, {"quant8-linear_1": {4: math.nan}, "quant8-log_1": {5: math.inf}}, {})
    run_resume(cfg)
    text = (tmp_path / "resume.json").read_text(encoding="utf-8")
    assert "NaN" in text
    assert "Infinity" in text
    on_disk = read_result(tmp_path / "resume.json", ResumeResult)
    reference = on_disk.hf.run("original_a").loss
    diffs = {d.run: d for d in on_disk.hf.diffs}
    for codec, step, check in (("quant8-linear/1", 4, math.isnan), ("quant8-log/1", 5, math.isinf)):
        loss = on_disk.hf.run(codec).loss
        assert all(math.isfinite(x) for x in loss[: step - 3])
        assert check(loss[step - 3])
        d = diffs[codec]
        assert (d.diverged_at_step, d.max_abs, d.final_abs) == (step, None, None)
        assert d.max_abs_before_divergence == max(
            abs(a - b) for a, b in zip(loss[: step - 3], reference, strict=False)
        )
    assert failures(on_disk) == []
    assert all(diffs[n].diverged_at_step is None and diffs[n].max_abs == 0.0 for n in ("jabara", "original_b"))
    # A loss replaced by a finite number no longer gives the recorded differences.
    tampered = (tmp_path / "resume.json").read_text(encoding="utf-8").replace("NaN", "0.0", 1)
    with pytest.raises(ValueError, match="diffs differ"):
        ResumeResult.model_validate_json(tampered)


def test_a_non_finite_loss_without_a_lossy_codec_fails_the_stage(
    train_config: TrainConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = resume_config(run_train(train_config), tmp_path)
    inject_losses(
        monkeypatch,
        {"jabara": {3: math.nan}, "original_b": {5: math.inf}},
        {"jabara": {4: math.nan}, "original": {6: math.inf}},
    )
    with pytest.raises(RuntimeError, match="resume failed") as raised:
        run_resume(cfg)
    message = str(raised.value)
    for fw, run, step in (
        ("hf", "jabara", 3),
        ("hf", "original_b", 5),
        ("lightning", "jabara", 4),
        ("lightning", "original_a", 6),
        ("lightning", "original_b", 6),
    ):
        assert f"{fw} {run}: loss not finite at step {step}" in message
    assert not (tmp_path / "resume.json").exists()
    failed = read_result(tmp_path / "resume.failed.json", ResumeResult)
    assert math.isnan(failed.hf.run("jabara").loss[0])
    assert math.isinf(failed.hf.run("original_b").loss[2])
    assert math.isnan(failed.lightning.run("jabara").loss[1])
    assert math.isinf(failed.lightning.run("original_a").loss[3])
    lightning = {d.run: d.diverged_at_step for d in failed.lightning.diffs}
    assert lightning == {"original_b": 6, "jabara": 4, "original_a": 6}


def test_resume_skips_the_same_run_and_reruns_a_changed_one(train_config: TrainConfig, tmp_path: Path) -> None:
    trained = run_train(train_config)
    cfg = resume_config(trained, tmp_path / "resume", resume_steps=2)
    result_file = cfg.out_dir / "resume.json"
    first = run_resume(cfg)
    stamp = result_file.stat().st_mtime_ns
    assert run_resume(cfg) == first
    assert result_file.stat().st_mtime_ns == stamp
    retrained = run_train(train_config.model_copy(update={"lr": 2e-3}))
    with pytest.raises(StaleResultError, match="SHA-256 differs"):
        read_result(result_file, ResumeResult)
    again = run_resume(cfg)
    assert again.run_key != first.run_key
    assert again.train == retrained
    assert again.hf.run("original_a").loss != first.hf.run("original_a").loss


def test_an_interrupted_resume_leaves_no_older_result(
    train_config: TrainConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trained = run_train(train_config)
    cfg = resume_config(trained, tmp_path, resume_steps=2)
    run_resume(cfg)

    def interrupted(*args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(resume, "run_lightning", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_resume(cfg.model_copy(update={"threads": 1}))
    assert not (tmp_path / "resume.json").exists()


def test_resume_records_whether_its_own_run_is_expected_to_repeat(train_config: TrainConfig, tmp_path: Path) -> None:
    """From the resume stage's own environment, not from the training run it reads."""
    trained = run_train(train_config)
    train_file = trained.config.out_dir / "train.json"
    train_file.write_text(trained.model_copy(update={"expected_bit_reproducible": False}).model_dump_json())
    result = run_resume(resume_config(trained, tmp_path, resume_steps=2))
    assert result.train.expected_bit_reproducible is False
    assert result.expected_bit_reproducible is True
    assert expected_bit_reproducible(result.environment) is True
    assert read_result(tmp_path / "resume.json", ResumeResult).expected_bit_reproducible is True


def test_resume_refuses_steps_past_the_training_run(train_config: TrainConfig, tmp_path: Path) -> None:
    trained = run_train(train_config)
    with pytest.raises(ValueError, match="passes step 6"):
        run_resume(resume_config(trained, tmp_path, from_step=3, resume_steps=4))


def smoke_config(name: str, tmp_path: Path, **fields: object) -> Path:
    data = json.loads((REPO / f"config/llm/{name}/run_{name}/smoke_cpu.json").read_text(encoding="utf-8"))
    data.update(fields)
    path = tmp_path / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def run_script(name: str, config: Path) -> None:
    subprocess.run([sys.executable, "-I", f"scripts/llm/{name}/run_{name}.py", str(config)], cwd=REPO, check=True)


def test_the_smoke_configs_run_both_stages_twice_with_identical_results(
    tiny_model: Path, text_file: Path, tmp_path: Path
) -> None:
    """The committed CPU smoke configs through the commands of scripts/llm/README.md, in fresh processes, twice: the
    Hub model and the downloaded text are replaced by local files; every other field is the committed one. Everything
    but the seconds repeats exactly on the CPU."""
    from jabara_experiments.llm.overhead import OverheadResult
    from jabara_experiments.llm.overhead import failures as overhead_failures

    local = {"model": str(tiny_model), "revision": None, "dataset_path": str(text_file)}
    local["dataset_sha256"] = sha256_file(text_file)
    resumed, measured = [], []
    for i in range(2):
        out = tmp_path / str(i)
        run_script("train", smoke_config("train", out, **local, out_dir=str(out / "train")))
        train_result = str(out / "train" / "train.json")
        run_script("resume", smoke_config("resume", out, train_result=train_result, out_dir=str(out / "resume")))
        work_dir = str(out / "overhead-work")
        overhead = smoke_config(
            "overhead", out, train_result=train_result, out_dir=str(out / "overhead"), work_dir=work_dir
        )
        run_script("overhead", overhead)
        resumed.append(read_result(out / "resume" / "resume.json", ResumeResult))
        measured.append(read_result(out / "overhead" / "overhead.json", OverheadResult))
    for r in resumed:
        assert failures(r) == []
        assert all(
            d.max_abs == 0.0 for fw in (r.hf, r.lightning) for d in fw.diffs if d.run in ("jabara", "original_b")
        )
    first, second = resumed
    for a, b in ((first.hf, second.hf), (first.lightning, second.lightning)):
        assert [(r.loss, r.loaded_state_sha256) for r in a.runs] == [(r.loss, r.loaded_state_sha256) for r in b.runs]
        assert [[f.sha256 for f in c.files if f.name.endswith(".jbr")] for c in a.checkpoints] == [
            [f.sha256 for f in c.files if f.name.endswith(".jbr")] for c in b.checkpoints
        ]
    for m in measured:
        assert overhead_failures(m) == []
    assert len({(m.saved_state_sha256, m.raw_tensor_bytes) for m in measured}) == 1
    # trainer_state.json holds the Trainer's own timing metrics, so only its size may differ.
    sizes = [[{k: v for k, v in s.files.items() if k != "trainer_state.json"} for s in m.saves] for m in measured]
    assert sizes[0] == sizes[1]
