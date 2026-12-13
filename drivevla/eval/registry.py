"""Evaluator registry. `evaluator.name` is one registered benchmark or a list of them; `evaluator.<name>` holds
settings of one benchmark over the shared ones. Subprocess evaluators score a saved checkpoint in child processes,
so the training loop never blocks on them and every benchmark keeps its own official scoring code; in-process ones
(`in_process = True`) score the live model, also at the end of training before it is released.

An evaluator provides every_n_epochs, on_end, during_training(trainer, ckpt, tag) (every rank), poll() and
finish(final_ckpt) (main rank, (tag, metrics) pairs), and release()."""

import csv
from dataclasses import dataclass
import logging
import math
import os
import signal
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from omegaconf import DictConfig, OmegaConf
except ImportError:  # pragma: no cover - allow pure-Python helper tests without Hydra/OmegaConf
    DictConfig = Any  # type: ignore[misc,assignment]
    OmegaConf = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


@dataclass
class EvalRuntime:
    """Minimal runtime contract shared by Trainer and standalone evaluation."""

    cfg: DictConfig
    agent: Any
    model: Any
    ctx: Any

EVALUATORS: Dict[str, type] = {}

# Launcher variables of the training job; a child that inherits them would join the training rendezvous.
LAUNCH_ENV = (
    "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK", "GROUP_WORLD_SIZE",
    "ROLE_RANK", "ROLE_NAME", "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
)


def register(name: str):
    def deco(cls):
        EVALUATORS[name] = cls
        return cls
    return deco


def build_evaluators(cfg: DictConfig, output_dir: Path) -> list:
    section = OmegaConf.select(cfg, "evaluator")
    names = OmegaConf.select(cfg, "evaluator.name") if section is not None else None
    if not names:
        return []
    evaluators = []
    for name in [names] if isinstance(names, str) else list(names):
        cls = EVALUATORS.get(str(name))
        if cls is None:
            raise KeyError(f"Unknown evaluator {name!r}. Registered: {sorted(EVALUATORS)}")
        own = OmegaConf.select(section, str(name))
        # a fresh root: Hydra's struct flag on `section` would reject the benchmark's own keys
        merged = OmegaConf.merge(OmegaConf.create(), section, own) if isinstance(own, DictConfig) else section
        evaluator = cls(cfg, merged, Path(output_dir))
        evaluator.benchmark = str(name)
        evaluator.root = Path(output_dir) / "eval" / str(name)
        evaluators.append(evaluator)
    return evaluators


class SubprocessEvaluator:
    """Built on every rank; only the main rank launches jobs.

    During training, a job that needs GPUs runs at once only on GPUs training does not use
    (`evaluator.gpus`); otherwise it waits until training has released its GPUs.
    """

    def __init__(self, cfg: DictConfig, section: DictConfig, output_dir: Path):
        self.cfg = cfg
        self.section = section
        self.root = output_dir / "eval"
        self.every_n_epochs = int(OmegaConf.select(section, "every_n_epochs") or 0)
        self.on_end = bool(OmegaConf.select(section, "on_end", default=True))
        self.jobs: List[Tuple[str, subprocess.Popen, Path]] = []
        self.deferred: List[Tuple[Path, str]] = []

    def command(self, ckpt: Path, out_dir: Path, tag: str) -> List[str]:
        raise NotImplementedError

    def read_result(self, out_dir: Path) -> Dict[str, float]:
        raise NotImplementedError

    def child_env(self) -> Dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in LAUNCH_ENV and not k.startswith("TORCHELASTIC")}
        gpus = OmegaConf.select(self.section, "gpus")
        if gpus is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpus)
        return env

    def launch(self, cmd: List[str], out_dir: Path, tag: str, env: Dict[str, str]) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        logger.info("eval %s started: %s", tag, " ".join(cmd))
        with open(out_dir / "eval.log", "w") as log:
            proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=os.name == "posix")
        self.jobs.append((tag, proc, out_dir))

    def cancel(self) -> None:
        """Stop only this evaluator's subprocess groups; runners clean up their owned services on TERM."""
        for _, proc, _ in self.jobs:
            if proc.returncode is None:
                if os.name == "posix":
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                else:
                    proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    proc.kill()
                proc.wait()
        self.jobs.clear()
        self.deferred.clear()

    def submit(self, ckpt: Path, tag: str) -> None:
        out_dir = self.root / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        self.launch(self.command(Path(ckpt), out_dir, tag), out_dir, tag, self.child_env())

    def release(self) -> None:
        """Drops references into the training process (model, data) before training frees its GPUs."""

    def during_training(self, trainer, ckpt: Path, tag: str) -> None:
        """Called on every rank at an evaluation epoch, with the model holding the weights `ckpt` holds."""
        if not trainer.ctx.is_main:
            return
        # Later epochs may prune the original while the child loads/exports its VLM.
        ckpt = snapshot(Path(ckpt), self.root / tag)
        if OmegaConf.select(self.section, "gpus") is not None:
            self.submit(ckpt, tag)
            return
        logger.info("eval %s waits for the end of training; set evaluator.gpus to GPUs training does not use "
                    "to run it now", tag)
        self.deferred.append((ckpt, tag))

    def collect(self, block: bool) -> List[Tuple[str, Dict]]:
        done, running = [], []
        for tag, proc, out_dir in self.jobs:
            if block:
                proc.wait()
            if proc.poll() is None:
                running.append((tag, proc, out_dir))
                continue
            if proc.returncode != 0:
                done.append((tag, self.failure_result(out_dir, proc.returncode)))
                continue
            try:
                result = self.read_result(out_dir)
                if not isinstance(result, dict) or not result:
                    raise ValueError("evaluator returned no metrics")
                numeric = [value for value in result.values() if isinstance(value, (int, float)) and not isinstance(value, bool)]
                if not numeric or not all(math.isfinite(value) for value in numeric):
                    raise ValueError("evaluator must return finite numeric metrics")
                done.append((tag, result))
            except (OSError, ValueError, KeyError) as exc:
                done.append((tag, {"error": f"{exc}, see {out_dir}"}))
        self.jobs = running
        return done

    def failure_result(self, out_dir: Path, returncode: int) -> Dict:
        return {"error": f"exit {returncode}, see {out_dir / 'eval.log'}"}

    def poll(self) -> List[Tuple[str, Dict]]:
        return self.collect(block=False)

    def finish(self, final_ckpt: Optional[Path]) -> List[Tuple[str, Dict]]:
        """Runs the deferred and the final evaluation one at a time, once training has freed its GPUs."""
        results = self.collect(block=True)
        queue = list(self.deferred)
        if self.on_end and final_ckpt is not None and Path(final_ckpt).is_file():
            queue.append((Path(final_ckpt), "final"))
        for ckpt, tag in queue:
            self.submit(ckpt, tag)
            results += self.collect(block=True)
        self.deferred = []
        return results


def _link_or_copy(src, dst) -> None:
    import shutil

    dst_path = Path(dst)
    dst_path.unlink(missing_ok=True)
    try:
        os.link(src, dst_path)
    except OSError:
        shutil.copyfile(src, dst_path)


def snapshot(ckpt: Path, out_dir: Path) -> Path:
    """Zero-copy hardlink (with copy fallback) of a checkpoint and its `_vlm` export that survives pruning."""
    import shutil

    out_dir.mkdir(parents=True, exist_ok=True)
    copy = out_dir / ckpt.name
    _link_or_copy(ckpt, copy)
    vlm = ckpt.with_name(ckpt.stem + "_vlm")
    if vlm.is_dir():
        shutil.copytree(vlm, copy.with_name(copy.stem + "_vlm"), copy_function=_link_or_copy, dirs_exist_ok=True)
    return copy


def fresh_eval_dir(root: Path, tag: str) -> Path:
    """Allocate an immutable output directory, retaining earlier runs with the same tag."""
    if not tag or Path(tag).name != tag or tag in {".", ".."}:
        raise ValueError(f"invalid evaluation tag {tag!r}")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    index = 0
    while True:
        name = tag if index == 0 else f"{tag}_run_{index:03d}"
        out_dir = root / name
        try:
            out_dir.mkdir()
            return out_dir
        except FileExistsError:
            index += 1


_NAVSIM_AGGREGATE_TOKENS = frozenset({
    "average",
    "average_all_frames",
    "average_expert_frames",
    "pseudo_closed_loop",
    "extended_pdm_score_stage_one",
    "extended_pdm_score_stage_two",
    "extended_pdm_score_combined",
})


def average_row(
    csv_path: Path,
    expected_tokens: Optional[Sequence[str]] = None,
    expected_scenes: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Read the NAVSIM aggregate row after verifying validity and (when provided) exact scene coverage."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if expected_scenes is not None:
        if (
            not isinstance(expected_scenes, (list, tuple))
            or not expected_scenes
            or any(
                not isinstance(token, str) or not token or token in _NAVSIM_AGGREGATE_TOKENS
                for token in expected_scenes
            )
            or len(set(expected_scenes)) != len(expected_scenes)
        ):
            raise ValueError("NAVSIM coverage requires a nonempty, unique scene token list")
        scenes = [
            (str(row.get("token", "")).strip(), row)
            for row in rows
            if str(row.get("token", "")).strip() not in _NAVSIM_AGGREGATE_TOKENS
        ]
        actual = {token for token, _ in scenes}
        wanted = set(expected_scenes)
        invalid = [
            token
            for token, row in scenes
            if "valid" in row and str(row.get("valid", "")).strip().lower() not in ("true", "1")
        ]
        if actual != wanted or len(scenes) != len(actual) or invalid:
            raise ValueError(
                f"NAVSIM scene coverage mismatch in {csv_path}: {len(wanted - actual)} missing, "
                f"{len(actual - wanted)} extra, {len(scenes) - len(actual)} duplicate, "
                f"{len(invalid)} invalid"
            )

    if expected_tokens is not None:
        expected = tuple(str(token) for token in expected_tokens)
        if not expected or len(set(expected)) != len(expected):
            raise ValueError("NAVSIM aggregate row tokens must be a nonempty, unique sequence")
        selected_rows = [row for row in rows if str(row.get("token", "")).strip() in expected]
        if len(selected_rows) != 1:
            found = [str(row.get("token", "")).strip() for row in selected_rows]
            raise ValueError(
                f"expected exactly one NAVSIM aggregate row from {expected}, found {found} in {csv_path}"
            )
        selected = selected_rows[0]
    else:
        selected = None
        for row in reversed(rows):
            tok = str(row.get("token", "")).strip()
            if tok.startswith(("average", "extended_pdm_score_combined", "pseudo_closed_loop")):
                selected = row
                break
        if selected is None:
            raise ValueError(f"no average row in {csv_path}")

    if "valid" in selected and str(selected.get("valid", "")).strip().lower() in ("false", "0"):
        raise ValueError(f"NAVSIM scorer marked aggregate row {selected.get('token')!r} invalid in {csv_path}")

    out: Dict[str, float] = {}
    for key, value in selected.items():
        if not key or key == "token":  # the csv's unnamed index column or row token
            continue
        try:
            out[key] = float(value)
        except (TypeError, ValueError):
            continue
    score = next((out[k] for k in ("score", "pdm_score", "extended_pdm_score_combined") if k in out), None)
    if score is not None and not math.isfinite(score):
        raise ValueError(f"NAVSIM aggregate row has non-finite overall score in {csv_path}")
    if expected_scenes is not None and (score is None or not math.isfinite(score)):
        raise ValueError(f"NAVSIM aggregate row has no finite overall score in {csv_path}")
    return out
