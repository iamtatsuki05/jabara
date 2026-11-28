"""Resume training from Jabara archives and from the original checkpoint, in the Hugging Face `Trainer` and in
PyTorch Lightning, and compare the losses of the resumed steps.

The run of `train_result`'s config is trained, in each framework (see `frameworks.py`), to step `from_step`. The
state reached there is saved several times, one checkpoint per arm, each from the same in-memory state:

- `Trainer`: `original` is the `Trainer`'s own save. `jabara` is the same save with `jabara.hf.attach` (the default,
  lossless assigner). One more per codec in `lossy_codecs`: `attach(..., allow_lossy=True, assign=...)` with that
  codec on the roles in `lossy_roles` and the default assigner on every other tensor, weights included. Each save is
  a call of `Trainer._save_checkpoint`, the method the `Trainer` calls for a checkpoint and `attach` wraps.
- Lightning: `original` is `Trainer.save_checkpoint` with the default checkpoint IO, `jabara` the same call with
  `JabaraCheckpointIO`, which takes no lossy codec.

Then fresh trainers resume to step `from_step + resume_steps`: `original_a` and `original_b` from `original`
without Jabara (their difference is the run-to-run floor of the device), `jabara` and each lossy arm from their
checkpoint with Jabara. Every resumed run records the loss of each resumed step, the SHA-256 of each step's batch,
and the SHA-256 of the model and optimizer state it loaded. `diffs` compares every run with `original_a`.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import Field, PositiveInt, model_validator

from jabara.container import Archive
from jabara.files import SUFFIX
from jabara.schemas import OptimizerSchema
from jabara_experiments.common.config import Frozen
from jabara_experiments.common.environment import run_environment
from jabara_experiments.common.results import (
    RunResult,
    StaleResultError,
    finished,
    read_result,
    run_key,
    sha256_file,
    write_result,
)
from jabara_experiments.llm.train import (
    CheckpointFile,
    TrainResult,
    _deterministic_cuda,
    _tokens,
    expected_bit_reproducible,
)

if TYPE_CHECKING:
    import torch

    from jabara_experiments.llm.frameworks import Loaded

logger = logging.getLogger(__name__)

RESULT_FILE = "resume.json"
FAILED_FILE = "resume.failed.json"
EXACT = ("original_a", "original_b", "jabara")
FRAMEWORKS = ("hf", "lightning")


class ResumeConfig(Frozen):
    train_result: Path = Field(description="train.json of the training run whose config, data, and losses are used.")
    out_dir: Path = Field(description="Directory of resume.json and of the checkpoints the stage saves.")
    from_step: PositiveInt = Field(description="Step at which the checkpoints are saved and the runs resume.")
    resume_steps: PositiveInt = Field(description="Steps trained after each resume; the losses compared.")
    threads: PositiveInt = Field(description="threads of jabara.hf.attach and of JabaraCheckpointIO.")
    lossy_codecs: list[str] = Field(min_length=1, description="Lossy codec ids, one Trainer arm each.")
    lossy_roles: list[str] = Field(
        min_length=1,
        description="Roles the lossy codec codes in the Trainer's optimizer.pt, named by jabara.schemas."
        "OptimizerSchema as jabara.files does (Muon's momentum_buffer is `momentum`); every other tensor is lossless.",
    )


class RoleArchive(Frozen):
    """The tensors of one role in a checkpoint's archives, from `Archive.stats()`. `max_abs_err` is the largest
    error the archive recorded, `None` when every tensor of the role is lossless."""

    role: str
    codecs: list[str]
    tensors: int
    raw_bytes: int
    stored_bytes: int
    max_abs_err: float | None


class SavedCheckpoint(Frozen):
    """One arm's checkpoint: a `Trainer` checkpoint directory or a Lightning checkpoint file. `files` lists what the
    save wrote, every file of a directory included; `archives` describes its Jabara archives, empty for `original`."""

    arm: str
    path: Path
    files: list[CheckpointFile]
    archives: list[RoleArchive]


class RestoredState(Frozen):
    """A run's model and optimizer tensors when training began, after its load, compared one by one with the
    tensors of the state the checkpoints were saved from (the state `saved_state_sha256` hashes, which `original_a`,
    the run of the original checkpoint, must load): `tensors` counts the saved tensors, `differing` names those whose
    dtype, shape, or bytes differ or that are missing on one side, and `identical` is true when none does."""

    tensors: int
    differing: list[str]
    identical: bool

    @model_validator(mode="after")
    def _identical_when_none_differs(self) -> RestoredState:
        if self.identical == bool(self.differing):
            raise ValueError(f"identical is {self.identical} with {len(self.differing)} differing tensors")
        return self

    @classmethod
    def of(cls, loaded: dict[str, str], saved: dict[str, str]) -> RestoredState:
        differing = sorted(n for n in loaded.keys() | saved.keys() if loaded.get(n) != saved.get(n))
        return cls(tensors=len(saved), differing=differing, identical=not differing)


class ResumedRun(Frozen):
    """`loss[i]` is the loss of step `from_step + 1 + i`, as the framework logged it, and `batch_sha256[i]` the
    SHA-256 of that step's `input_ids`. A NaN or infinite loss is kept, written as the JSON constants `NaN`,
    `Infinity`, or `-Infinity` (as Python's `json` writes them) and read back as the same value. `loaded_state_sha256` is `frameworks.state_sha256` of the model and
    optimizer when training began, after the checkpoint was loaded. `optimizer_max_abs_err` is, per role, the largest
    absolute difference between the optimizer state this run loaded and the one `original_a` loaded. `read_archives`
    lists, in call order, every archive the Jabara loaders read during this run's resume (`frameworks.archive_reads`),
    and is empty for a resume that read the original files. `restored_state` compares the loaded state with the saved
    one tensor by tensor, apart from the losses: a changed weight need not change a loss."""

    name: str
    checkpoint: str
    jabara: bool
    read_archives: list[Path]
    loaded_state_sha256: str
    restored_state: RestoredState
    optimizer_max_abs_err: dict[str, float]
    batch_sha256: list[str]
    loss: list[float]


class LossDiff(Frozen):
    """`run`'s per-step losses against `against`'s, over the steps from `first_step` on. When every loss of both is
    finite, `max_abs` is the largest absolute difference, `final_abs` the one at the last step, and
    `diverged_at_step` is `None`. Otherwise the run diverged: `diverged_at_step` is the first step at which either
    loss is NaN or infinite, `max_abs` and `final_abs` are `None`, and `max_abs_before_divergence` is the largest
    absolute difference over the steps before it (`None` when there are none). `identical_steps` counts the steps
    whose losses are equal; NaN equals nothing, an infinity equals the same infinity."""

    run: str
    against: str
    first_step: int
    diverged_at_step: int | None
    max_abs: float | None
    final_abs: float | None
    max_abs_before_divergence: float | None
    identical_steps: int

    @model_validator(mode="after")
    def _diverged_or_finite(self) -> LossDiff:
        diverged = self.diverged_at_step is not None
        if diverged != (self.max_abs is None) or diverged != (self.final_abs is None):
            raise ValueError(f"{self.run}: max_abs and final_abs are given exactly when the run did not diverge")
        if not diverged and self.max_abs_before_divergence is not None:
            raise ValueError(f"{self.run}: max_abs_before_divergence is given only for a diverged run")
        return self

    @classmethod
    def of(cls, run: str, loss: list[float], against: str, reference: list[float], first_step: int) -> LossDiff:
        if len(loss) != len(reference):
            raise ValueError(f"{run}: {len(loss)} losses, {against}: {len(reference)}")
        a, b = np.array(loss), np.array(reference)
        identical = int((a == b).sum())
        bad = np.flatnonzero(~(np.isfinite(a) & np.isfinite(b)))
        if bad.size == 0:
            d = np.abs(a - b)
            return cls(
                run=run,
                against=against,
                first_step=first_step,
                diverged_at_step=None,
                max_abs=float(d.max()),
                final_abs=float(d[-1]),
                max_abs_before_divergence=None,
                identical_steps=identical,
            )
        first = int(bad[0])
        return cls(
            run=run,
            against=against,
            first_step=first_step,
            diverged_at_step=first_step + first,
            max_abs=None,
            final_abs=None,
            max_abs_before_divergence=float(np.abs(a[:first] - b[:first]).max()) if first else None,
            identical_steps=identical,
        )


class FrameworkResume(Frozen):
    """One framework's checkpoints and resumed runs. `loss_before` and `batch_sha256_before` are the steps 1 to
    `from_step` of the run that saved the checkpoints, and `saved_state_sha256` the state it saved. `diffs` holds
    every run but `original_a` against `original_a`, then `train_stage`: `loss_before` followed by `original_a`'s
    losses against the training stage's losses of the same steps."""

    framework: Literal["hf", "lightning"]
    framework_version: str
    loss_before: list[float]
    batch_sha256_before: list[str]
    saved_state_sha256: str
    checkpoints: list[SavedCheckpoint]
    runs: list[ResumedRun]
    diffs: list[LossDiff]

    def run(self, name: str) -> ResumedRun:
        return next(r for r in self.runs if r.name == name)


class ResumeResult(RunResult):
    """`train` is the `train.json` whose config was run, with SHA-256 `train_sha256`. `pinned_batch_sha256[s - 1]`
    is the SHA-256 of the batch the training stage draws for step `s`. `expected_bit_reproducible` is
    `train.expected_bit_reproducible(environment)`: whether this stage's own run is expected to repeat its numbers,
    from its device and the determinism switches in effect when it started, which can differ from `train`'s."""

    config: ResumeConfig
    expected_bit_reproducible: bool
    train: TrainResult
    train_sha256: str
    pinned_batch_sha256: list[str]
    hf: FrameworkResume
    lightning: FrameworkResume

    def covered_files(self) -> dict[Path, str]:
        return {self.config.train_result: self.train_sha256}

    @model_validator(mode="after")
    def _diffs_follow_from_the_losses(self) -> ResumeResult:
        end = self.config.from_step + self.config.resume_steps
        for fw in (self.hf, self.lightning):
            if fw.diffs != loss_diffs(fw.runs, fw.loss_before, self.train.loss[:end]):
                raise ValueError(f"{fw.framework}: diffs differ from the ones the losses give")
        return self


def loss_diffs(runs: list[ResumedRun], loss_before: list[float], train_loss: list[float]) -> list[LossDiff]:
    by_name = {r.name: r for r in runs}
    reference = by_name["original_a"].loss
    first = len(loss_before) + 1
    out = [LossDiff.of(r.name, r.loss, "original_a", reference, first) for r in runs if r.name != "original_a"]
    return [*out, LossDiff.of("original_a", loss_before + reference, "train_stage", train_loss, 1)]


def _not_finite(name: str, loss: list[float], first_step: int) -> list[str]:
    """One message for the first step of `loss` whose loss is NaN or infinite, if any."""
    bad = [(first_step + i, x) for i, x in enumerate(loss) if not np.isfinite(x)]
    if not bad:
        return []
    step, x = bad[0]
    return [f"{name}: loss not finite at step {step} ({x}), the first of {len(bad)} such steps"]


def _files(path: Path) -> list[CheckpointFile]:
    paths = sorted(p for p in path.iterdir() if p.is_file()) if path.is_dir() else [path]
    return [CheckpointFile(name=p.name, bytes=p.stat().st_size, sha256=sha256_file(p)) for p in paths]


def _archives(path: Path) -> list[RoleArchive]:
    paths = sorted(path.glob(f"*{SUFFIX}")) if path.is_dir() else [path]
    stats = []
    for p in paths:
        with Archive.open(p) as archive:
            stats += archive.stats()
    out = []
    for role in sorted({s.meta.role for s in stats}):
        mine = [s for s in stats if s.meta.role == role]
        errors = [s.max_abs_err for s in mine if s.max_abs_err is not None]
        out.append(
            RoleArchive(
                role=role,
                codecs=sorted({s.codec for s in mine}),
                tensors=len(mine),
                raw_bytes=sum(s.raw_bytes for s in mine),
                stored_bytes=sum(s.stored_bytes for s in mine),
                max_abs_err=max(errors) if errors else None,
            )
        )
    return out


def _archive_paths(checkpoint: SavedCheckpoint) -> list[Path]:
    """The archives of a Jabara checkpoint: the `.jbr` files of a `Trainer` checkpoint directory, or the Lightning
    checkpoint file itself."""
    if checkpoint.path.name in {f.name for f in checkpoint.files}:
        return [checkpoint.path]
    return sorted(checkpoint.path / f.name for f in checkpoint.files if f.name.endswith(SUFFIX))


def _saved(arm: str, path: Path) -> SavedCheckpoint:
    archives = [] if arm == "original" else _archives(path)
    return SavedCheckpoint(arm=arm, path=path, files=_files(path), archives=archives)


def optimizer_errors(state: object, reference: object) -> dict[str, float]:
    """Per role (`OptimizerSchema`), the largest absolute difference between two optimizer `state_dict()`s with the
    same tensor names: 0.0 for a role whose tensors are equal."""
    import torch

    from jabara.torch import tensor_records

    ref = {r.meta.name: r for r in tensor_records(reference, OptimizerSchema())}
    out: dict[str, float] = {}
    for r in tensor_records(state, OptimizerSchema()):
        other = ref[r.meta.name]
        a = torch.frombuffer(bytearray(r.data), dtype=getattr(torch, r.meta.dtype)).double()
        b = torch.frombuffer(bytearray(other.data), dtype=getattr(torch, other.meta.dtype)).double()
        err = float((a - b).abs().max()) if a.numel() else 0.0
        out[r.meta.role] = max(out.get(r.meta.role, 0.0), err)
    return dict(sorted(out.items()))


def _resumed(
    name: str,
    arm: str,
    read: list[Path],
    loaded: Loaded,
    saved: dict[str, str],
    reference: Loaded | None,
    batches: list[str],
    loss: list[float],
) -> ResumedRun:
    if loaded.sha256 is None or loaded.tensors is None:
        raise RuntimeError(f"{name}: training never began")
    return ResumedRun(
        name=name,
        checkpoint=arm,
        jabara=arm != "original",
        read_archives=read,
        loaded_state_sha256=loaded.sha256,
        restored_state=RestoredState.of(loaded.tensors, saved),
        optimizer_max_abs_err=optimizer_errors(loaded.optimizer, (reference or loaded).optimizer),
        batch_sha256=batches,
        loss=loss,
    )


def _resume_plan(arms: list[str]) -> list[tuple[str, str]]:
    """(run, checkpoint arm): `original` twice, then every other arm once."""
    return [("original_a", "original"), ("original_b", "original")] + [(a, a) for a in arms if a != "original"]


def checkpoint_of(run: str) -> str:
    """The checkpoint arm a run's name says it resumes from."""
    return "original" if run in ("original_a", "original_b") else run


def run_hf(cfg: ResumeConfig, train: TrainResult, tokens: torch.Tensor) -> FrameworkResume:
    import transformers

    from jabara.assign import CodecChoice, RoleAssigner
    from jabara.hf import attach, detach
    from jabara_experiments.llm.frameworks import HFRun, archive_reads, free_memory

    t, root = train.config, cfg.out_dir / "hf"
    end = cfg.from_step + cfg.resume_steps
    first = HFRun(t, tokens, cfg.from_step, root / "trainer")
    first.trainer.train()
    saved_state, saved_tensors = first.state_sha256(), first.tensor_sha256()
    lossy = {
        codec: RoleAssigner({role: CodecChoice(codec_id=codec) for role in cfg.lossy_roles})
        for codec in cfg.lossy_codecs
    }
    checkpoints = []
    for arm in ["original", "jabara", *cfg.lossy_codecs]:
        if arm == "original":
            detach(first.trainer)
        elif arm == "jabara":
            attach(first.trainer, threads=cfg.threads)
        else:
            attach(first.trainer, threads=cfg.threads, assign=lossy[arm], allow_lossy=True)
        first.trainer._save_checkpoint(first.trainer.model, None)
        path = root / "checkpoints" / arm.replace("/", "_") / f"checkpoint-{cfg.from_step}"
        path.parent.mkdir(parents=True)
        (root / "trainer" / f"checkpoint-{cfg.from_step}").rename(path)
        checkpoints.append(_saved(arm, path))
        logger.info("hf: saved %s", arm)
    if first.state_sha256() != saved_state:
        raise RuntimeError("hf: the Trainer's state changed while it saved the checkpoints")
    loss_before, batches_before = first.loss(), first.batches.sha256
    del first
    paths = {c.arm: c.path for c in checkpoints}
    runs: list[ResumedRun] = []
    reference: Loaded | None = None
    for name, arm in _resume_plan(list(paths)):
        free_memory()
        run = HFRun(t, tokens, end, root / "runs" / name.replace("/", "_"))
        if arm != "original":
            attach(run.trainer, threads=cfg.threads)
        with archive_reads() as read:
            run.trainer.train(resume_from_checkpoint=str(paths[arm]))
        loss = run.loss(after=cfg.from_step)
        runs.append(_resumed(name, arm, read, run.loaded, saved_tensors, reference, run.batches.sha256, loss))
        reference = reference or run.loaded
        logger.info("hf: resumed %s", name)
        del run
    free_memory()
    return FrameworkResume(
        framework="hf",
        framework_version=transformers.__version__,
        loss_before=loss_before,
        batch_sha256_before=batches_before,
        saved_state_sha256=saved_state,
        checkpoints=checkpoints,
        runs=runs,
        diffs=loss_diffs(runs, loss_before, train.loss[:end]),
    )


def run_lightning(cfg: ResumeConfig, train: TrainResult, tokens: torch.Tensor) -> FrameworkResume:
    import lightning as L

    from jabara.lightning import JabaraCheckpointIO
    from jabara_experiments.llm.frameworks import (
        LightningRun,
        archive_reads,
        free_memory,
        lightning_batches,
        lightning_trainer,
    )

    t, root = train.config, cfg.out_dir / "lightning"
    end = cfg.from_step + cfg.resume_steps
    first = LightningRun(t, tokens)
    trainer = lightning_trainer(t, cfg.from_step)
    trainer.fit(first, lightning_batches(end))
    saved_state, saved_tensors = first.state_sha256(), first.tensor_sha256()
    paths = {"original": root / "checkpoints" / "original.ckpt", "jabara": root / "checkpoints" / "jabara.ckpt"}
    trainer.save_checkpoint(paths["original"])
    trainer.strategy.checkpoint_io = JabaraCheckpointIO(threads=cfg.threads)
    trainer.save_checkpoint(paths["jabara"])
    if first.state_sha256() != saved_state:
        raise RuntimeError("lightning: the module's state changed while it saved the checkpoints")
    loss_before, batches_before = first.loss, first.batches.sha256
    del first, trainer
    checkpoints = [_saved(arm, path) for arm, path in paths.items()]
    runs: list[ResumedRun] = []
    reference: Loaded | None = None
    for name, arm in _resume_plan(list(paths)):
        free_memory()
        module = LightningRun(t, tokens)
        plugins = [JabaraCheckpointIO(threads=cfg.threads)] if arm != "original" else None
        with archive_reads() as read:
            lightning_trainer(t, end, plugins).fit(module, lightning_batches(end), ckpt_path=str(paths[arm]))
        runs.append(
            _resumed(name, arm, read, module.loaded, saved_tensors, reference, module.batches.sha256, module.loss)
        )
        reference = reference or module.loaded
        logger.info("lightning: resumed %s", name)
        del module
    free_memory()
    return FrameworkResume(
        framework="lightning",
        framework_version=L.__version__,
        loss_before=loss_before,
        batch_sha256_before=batches_before,
        saved_state_sha256=saved_state,
        checkpoints=checkpoints,
        runs=runs,
        diffs=loss_diffs(runs, loss_before, train.loss[:end]),
    )


def failures(result: ResumeResult) -> list[str]:
    """What makes a resume comparison wrong rather than a measurement: a NaN or infinite loss in the training stage,
    before the checkpoint, or in a run without a lossy codec; a step trained on a batch other than the training
    stage's batch of that step, or a run with the wrong number of steps; a run whose name names another checkpoint
    than the one it resumed from, or whose loaders read other archives than that checkpoint's (none for
    `original`); a lossless run that loaded a state other than the one saved, or a lossy run that loaded exactly the
    saved state; a Jabara checkpoint that holds an original file or a codec other than the one configured, or no
    tensor of a configured role; a lossy run whose optimizer error after the load differs from the error its archive
    recorded; or a checkpoint file that changed after it was saved. A lossy run may diverge: its `diffs` entry
    records where."""
    cfg = result.config
    end = cfg.from_step + cfg.resume_steps
    pinned = result.pinned_batch_sha256
    bad = _not_finite("train_stage", result.train.loss[:end], 1)
    for fw in (result.hf, result.lightning):
        name = fw.framework
        checkpoints = {c.arm: c for c in fw.checkpoints}
        bad += _not_finite(f"{name} before the checkpoint", fw.loss_before, 1)
        if fw.batch_sha256_before != pinned[: cfg.from_step]:
            bad.append(f"{name}: the steps before the checkpoint trained on other batches")
        for run in fw.runs:
            if run.batch_sha256 != pinned[cfg.from_step : end] or len(run.loss) != cfg.resume_steps:
                bad.append(f"{name} {run.name}: steps or batches differ from steps {cfg.from_step + 1} to {end}")
            exact = run.name in EXACT
            if exact:
                bad += _not_finite(f"{name} {run.name}", run.loss, cfg.from_step + 1)
            arm = checkpoint_of(run.name)
            archives = _archive_paths(checkpoints[arm]) if arm in checkpoints and arm != "original" else []
            if (run.checkpoint, run.jabara, sorted(run.read_archives)) != (arm, arm != "original", archives):
                bad.append(
                    f"{name} {run.name}: resumed from checkpoint {run.checkpoint} and read the archives "
                    f"{[str(p) for p in run.read_archives]}; its name says checkpoint {arm}, archives {archives}"
                )
            if exact != (run.loaded_state_sha256 == fw.saved_state_sha256):
                bad.append(f"{name} {run.name}: loaded state {'differs from' if exact else 'equals'} the saved one")
            if exact and not run.restored_state.identical:
                differing = run.restored_state.differing
                bad.append(f"{name} {run.name}: restored tensors differ from the saved state: {differing[:5]}")
        for ckpt in fw.checkpoints:
            if ckpt.arm == "original":
                continue
            originals = {"model.safetensors", "optimizer.pt"} & {f.name for f in ckpt.files}
            if originals or not ckpt.archives:
                bad.append(f"{name} {ckpt.arm}: originals {sorted(originals)}, {len(ckpt.archives)} archived roles")
            roles = {a.role: a for a in ckpt.archives}
            for role, archived in roles.items():
                lossy = ckpt.arm in cfg.lossy_codecs and role in cfg.lossy_roles
                expected = [ckpt.arm] if lossy else None
                if (expected is not None and archived.codecs != expected) or (
                    lossy != (archived.max_abs_err is not None)
                ):
                    bad.append(f"{name} {ckpt.arm} {role}: codecs {archived.codecs}")
            if ckpt.arm in cfg.lossy_codecs:
                bad += [f"{name} {ckpt.arm}: no tensor has role {r}" for r in cfg.lossy_roles if r not in roles]
                measured = fw.run(ckpt.arm).optimizer_max_abs_err
                for role in cfg.lossy_roles:
                    recorded = roles[role].max_abs_err if role in roles else None
                    if measured.get(role) != recorded:
                        bad.append(
                            f"{name} {ckpt.arm} {role}: error after the load {measured.get(role)}, "
                            f"the archive recorded {recorded}"
                        )
            if _files(ckpt.path) != ckpt.files:
                bad.append(f"{name} {ckpt.arm}: checkpoint files changed after the save")
    return bad


def run_resume(cfg: ResumeConfig) -> ResumeResult:
    """Run both frameworks as the module docstring says and write `resume.json` in `cfg.out_dir`. Skipped when that
    file records the same run key (config, environment identity, and the SHA-256 of `train.json`) and `train.json` is
    unchanged; otherwise `resume.json`, `resume.failed.json`, and the `hf` and `lightning` directories are deleted
    before the run. When `failures` finds anything, it writes `resume.failed.json` instead and raises
    `RuntimeError`."""
    train_sha256 = sha256_file(cfg.train_result)
    train = read_result(cfg.train_result, TrainResult)
    t = train.config
    if cfg.from_step + cfg.resume_steps > t.steps:
        raise ValueError(f"from_step + resume_steps passes step {t.steps}, the last step of {cfg.train_result}")
    if t.device == "cuda":
        _deterministic_cuda()
    path, failed = cfg.out_dir / RESULT_FILE, cfg.out_dir / FAILED_FILE
    environment = run_environment(t.device, t.seed)
    key = run_key(cfg, environment, train_sha256)
    done = finished(path, ResumeResult, key)
    if done is not None:
        return done
    failed.unlink(missing_ok=True)
    for framework in FRAMEWORKS:
        shutil.rmtree(cfg.out_dir / framework, ignore_errors=True)
    tokens, _ = _tokens(t)
    from jabara_experiments.llm.frameworks import pinned_batch_sha256

    result = ResumeResult(
        run_key=key,
        environment=environment,
        config=cfg,
        expected_bit_reproducible=expected_bit_reproducible(environment),
        train=train,
        train_sha256=train_sha256,
        pinned_batch_sha256=pinned_batch_sha256(tokens, t, cfg.from_step + cfg.resume_steps),
        hf=run_hf(cfg, train, tokens),
        lightning=run_lightning(cfg, train, tokens),
    )
    if run_environment(t.device, t.seed).identity() != environment.identity():
        raise RuntimeError("the environment changed during the run, a determinism switch or the thread count included")
    if stale := result.stale_files():
        raise StaleResultError("inputs changed during the run:\n" + "\n".join(stale))
    bad = failures(result)
    if bad:
        write_result(failed, result)
        raise RuntimeError("resume failed:\n" + "\n".join(bad))
    write_result(path, result)
    return result
