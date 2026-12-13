"""NAVSIM PDMS (1.1) / EPDMS (2.0) through each tree's own scoring entry: navtest-style splits with the one-stage
entry, the 2.0 two-stage splits (navhard_two_stage, navsafe_two_stage, ...) with the official two-stage one.

During training the trainer's model generates the trajectories on the training GPUs (like validation), second-stage
synthetic scenes included, and the official scoring runs on CPU in the background with a replay agent, so evaluation
never loads a second model onto the GPUs training uses. The final evaluation runs the trained agent once training
has ended. The agent's eval forward returns `pred_traj`, (batch, poses, 3) in the ego frame at 0.5 s spacing.
"""

import json
import logging
import os
import pickle
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch
from omegaconf import OmegaConf

from drivevla.config.replay import _rewrite_legacy_targets
from drivevla.eval.registry import SubprocessEvaluator, average_row, fresh_eval_dir, register
from drivevla.infer import vlm_export_path
from drivevla.navsim_devkit import (
    DEVKITS,
    default_devkit_root,
    devkit_root,
    ensure_navsim_on_path,
)

logger = logging.getLogger(__name__)

# (script, torch.distributed across GPUs) of the final evaluation with the trained agent
ENTRIES = {"navsim1.1": ("run_pdm_score_recogdrive.py", True), "navsim2.0": ("run_pdm_score_one_stage.py", False)}
TWO_STAGE_ENTRY = "run_pdm_score.py"  # NAVSIM 2.0 two-stage EPDMS
SCORE_ENTRIES = {"navsim1.1": "run_pdm_score.py", "navsim2.0": "run_pdm_score_one_stage.py"}
POSE_INTERVAL_S = 0.5


def _python_argv() -> List[str]:
    raw = os.environ.get("DRIVEVLA_PYTHON", "").strip()
    return shlex.split(raw) if raw else [sys.executable]


def verify_scene_coverage(
    loader: Any,
    scene_filter: Any,
    split: str,
    *,
    metric_cache_path: Optional[Any] = None,
    metric_cache_tokens: Optional[Iterable[str]] = None,
    narrowed_filter: bool = False,
    narrowed_synthetic_logs: bool = False,
) -> Dict[str, Any]:
    """Validate original/synthetic scene coverage (and optional metric cache completeness) before scoring."""
    tokens = list(loader.tokens)
    if not tokens or len(tokens) != len(set(tokens)):
        raise ValueError(f"NAVSIM split {split} requires a nonempty, unique scene token list")
    two_stage = bool(getattr(scene_filter, "include_synthetic_scenes", False))
    if "_two_stage" in split and not two_stage:
        raise ValueError(f"NAVSIM split {split} does not enable synthetic scenes in the resolved devkit config")
    synthetic = set(getattr(loader, "synthetic_scenes_tokens", ()) or ()) if two_stage else set()
    originals = set(tokens) - synthetic
    if not originals:
        raise ValueError(f"NAVSIM split {split} loaded no original scenes")
    requested = getattr(scene_filter, "tokens", None)
    cap = getattr(scene_filter, "max_scenes", None)
    if requested is not None:
        expected = set(requested)
        required = min(len(expected), cap) if cap is not None else len(expected)
        if originals - expected or (not narrowed_filter and len(originals) < required):
            raise ValueError(
                f"NAVSIM split {split} loaded {len(originals)}/{required} requested original scenes "
                f"(missing examples: {sorted(expected - originals)[:5]})"
            )
    if two_stage:
        requested_synth = set(getattr(scene_filter, "synthetic_scene_tokens", None) or ())
        missing_synthetic = requested_synth - synthetic
        if not synthetic or (missing_synthetic and not narrowed_synthetic_logs):
            raise ValueError(
                f"NAVSIM split {split} loaded {len(synthetic)} synthetic scenes and is missing "
                f"{len(missing_synthetic)} requested synthetic scenes"
            )
    if metric_cache_tokens is None and metric_cache_path is not None:
        from navsim.common.dataloader import MetricCacheLoader

        metric_cache_tokens = MetricCacheLoader(Path(metric_cache_path)).tokens
    if metric_cache_tokens is not None:
        missing = set(tokens) - set(metric_cache_tokens)
        if missing:
            raise ValueError(
                f"NAVSIM split {split}: missing metric cache for {len(missing)}/{len(tokens)} scenes "
                f"(examples: {sorted(missing)[:5]})"
            )
    return {
        "split": split,
        "two_stage": two_stage,
        "total_scenes": len(tokens),
        "original_scenes": len(originals),
        "synthetic_scenes": len(synthetic),
    }


@register("navsim")
class NavsimEvaluator(SubprocessEvaluator):
    def __init__(self, cfg, section, output_dir: Path):
        super().__init__(cfg, section, output_dir)
        self.loader = None
        self._coverage_info: Optional[Dict[str, Any]] = None
        self.in_process = not bool(OmegaConf.select(cfg, "agent.cache_hidden_state"))

    def split(self) -> str:
        return str(OmegaConf.select(self.section, "split") or "navtest")

    def split_overrides(self) -> List[str]:
        return [f"train_test_split={self.split()}"] + [str(o) for o in (OmegaConf.select(self.section, "split_overrides") or [])]

    def data_overrides(self) -> List[str]:
        """Shared split, data-path, and scene-filter overrides seen identically by eval_loader and the official scorer."""
        shared_prefixes = ("navsim_log_path=", "sensor_blobs_path=", "original_sensor_path=",
                           "synthetic_scenes_path=", "synthetic_sensor_path=", "train_test_split.")
        extra = [
            str(o) for o in (OmegaConf.select(self.section, "overrides") or [])
            if str(o).lstrip("+~").startswith(shared_prefixes)
        ]
        merged: List[str] = []
        seen_keys: Dict[str, int] = {}
        for item in [*self.split_overrides(), *extra]:
            key = item.split("=", 1)[0].lstrip("+~")
            if key in seen_keys:
                merged[seen_keys[key]] = item
            else:
                seen_keys[key] = len(merged)
                merged.append(item)
        return merged

    def two_stage(self, root: Path) -> bool:
        split = self.split()
        is_two_stage = "_two_stage" in split
        if is_two_stage and root.name != "navsim2.0":
            raise ValueError(f"split {split} needs the NAVSIM 2.0 devkit, found {root}")
        return is_two_stage

    def aggregate_tokens(self, root: Path, two_stage: bool, entry: Optional[str] = None) -> tuple:
        """Official aggregate row names for the selected NAVSIM devkit and split protocol."""
        if root.name == "navsim1.1" and not two_stage:
            return ("average",)
        if root.name == "navsim2.0":
            if two_stage:
                return ("pseudo_closed_loop", "extended_pdm_score_combined")
            if entry == TWO_STAGE_ENTRY:
                return ("average_all_frames",)
            return ("average_all_frames", "average")
        raise ValueError(f"cannot pick a NAVSIM aggregate row for devkit {root}")

    def overrides(self, config_dir: Path, out_dir: Path, tag: str, agent: str) -> List[str]:
        out = [
            f"hydra.searchpath=[pkg://navsim.planning.script.config.common,file://{config_dir.resolve().as_posix()}]",
            f"agent={agent}",
            *self.split_overrides(),
            f"experiment_name={OmegaConf.select(self.cfg, 'experiment_name') or 'recogdrive'}_{tag}",
            f"output_dir={out_dir.resolve().as_posix()}",
        ]
        metric_cache = OmegaConf.select(self.section, "metric_cache_path")
        if metric_cache:
            out.append(f"metric_cache_path={metric_cache}")
        return out + [str(o) for o in (OmegaConf.select(self.section, "overrides") or [])]

    def agent_config(self, ckpt: Path, config_dir: Path) -> None:
        agent = _rewrite_legacy_targets(OmegaConf.to_container(self.cfg.agent, resolve=True))
        agent["checkpoint_path"] = str(ckpt)
        agent["grpo"] = False
        agent["cache_mode"] = False
        agent["cache_hidden_state"] = False
        vlm = vlm_export_path(ckpt)
        if vlm is not None:
            agent["vlm_path"] = str(vlm)
        agent["train_backbone"] = False
        (config_dir / "agent").mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create(agent), config_dir / "agent" / "trained_agent.yaml")

    def hash_seed(self) -> int:
        raw = os.environ.get("PYTHONHASHSEED")
        if raw and raw.isdigit():
            return int(raw)
        seed = OmegaConf.select(self.cfg, "seed", default=0)
        return int(seed or 0)

    def child_env(self) -> Dict[str, str]:
        env = super().child_env()
        # Evaluation is forward-only; keep VLM on native SDPA and fix PYTHONHASHSEED so
        # Python set-ordered scene enumeration produces deterministic diffusion/flow sampling.
        env.setdefault("TORCH_COMPILE_DISABLE", "1")
        env.setdefault("PYTHONHASHSEED", str(self.hash_seed()))
        root = devkit_root()
        repo_dir = Path(__file__).resolve().parents[2]
        paths = (str(root), str(repo_dir), env.get("PYTHONPATH"))
        env["PYTHONPATH"] = os.pathsep.join(p for p in paths if p)
        return env

    def command(self, ckpt: Path, out_dir: Path, tag: str) -> List[str]:
        root = devkit_root()
        if root.name not in ENTRIES:
            raise ValueError(f"cannot pick a NAVSIM scoring entry for devkit {root}")
        script, distributed = (TWO_STAGE_ENTRY, False) if self.two_stage(root) else ENTRIES[root.name]
        if distributed and not torch.cuda.is_available():
            script, distributed = SCORE_ENTRIES[root.name], False
        config_dir = out_dir / "config"
        self.agent_config(ckpt, config_dir)
        overrides = self.overrides(config_dir, out_dir, tag, "trained_agent")
        entry = str(root / "navsim" / "planning" / "script" / script)
        if not distributed:
            # NAVSIM 2.0 defaults to CPU-only Ray workers; keep GPU neural-agent evaluation single-process unless overridden.
            if not any(o.lstrip("+~").split("=", 1)[0] == "worker" for o in overrides):
                overrides = ["worker=sequential", *overrides]
            return [*_python_argv(), entry, *overrides]
        nproc = OmegaConf.select(self.section, "nproc") or self.visible_gpus()
        return [*_python_argv(), "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}", entry, *overrides]

    def replay_command(self, trajectories: Path, out_dir: Path, tag: str) -> List[str]:
        root = devkit_root()
        config_dir = out_dir / "config"
        (config_dir / "agent").mkdir(parents=True, exist_ok=True)
        OmegaConf.save(
            OmegaConf.create({"_target_": "drivevla.eval.navsim_replay.ReplayAgent",
                              "trajectories_path": str(trajectories.resolve())}),
            config_dir / "agent" / "replay_agent.yaml",
        )
        script = TWO_STAGE_ENTRY if self.two_stage(root) else SCORE_ENTRIES[root.name]
        entry = str(root / "navsim" / "planning" / "script" / script)
        return [*_python_argv(), entry, *self.overrides(config_dir, out_dir, tag, "replay_agent")]

    def release(self) -> None:
        self.loader = None  # its worker transform holds the agent, VLM included

    def during_training(self, trainer, ckpt: Path, tag: str) -> None:
        if getattr(trainer.agent, "cache_hidden_state", False):
            # The cached training policy has no VLM for fresh evaluation scenes.
            return super().during_training(trainer, ckpt, tag)
        out_dir = fresh_eval_dir(self.root, tag) if trainer.ctx.is_main else (self.root / tag)
        trajectories = self.generate(trainer, out_dir)
        if trainer.ctx.is_main:
            env = {**self.child_env(), "CUDA_VISIBLE_DEVICES": ""}
            self.launch(self.replay_command(trajectories, out_dir, tag), out_dir, tag, env)

    def finish(self, final_ckpt):
        # Online policies already generated their final replay before GPU release.
        return super().finish(None if self.in_process else final_ckpt)

    def eval_loader(self, runtime):
        if self.loader is None:
            from hydra import compose, initialize_config_dir
            from hydra.core.global_hydra import GlobalHydra
            from hydra.core.hydra_config import HydraConfig

            from drivevla.config.replay import resolve_hydra_config_dir
            from drivevla.data import make_loader
            from drivevla.data.navsim import navsim_loader
            from drivevla.data.registry import with_worker_transform

            shared_overrides = self.data_overrides()
            split_cfg = None
            if GlobalHydra.instance().is_initialized():
                try:
                    config_name = HydraConfig.get().job.config_name
                    split_cfg = compose(config_name=config_name, overrides=shared_overrides)
                except ValueError:
                    GlobalHydra.instance().clear()
            if split_cfg is None:
                with initialize_config_dir(
                    config_dir=str(resolve_hydra_config_dir(kind="training")),
                    version_base=None,
                ):
                    split_cfg = compose(config_name="default_training", overrides=shared_overrides)
            raw_dataset = navsim_loader(split_cfg, runtime.agent, "test")
            scene_loader_obj = getattr(raw_dataset, "loader", None)
            if scene_loader_obj is not None and hasattr(scene_loader_obj, "_scene_filter"):
                ov_keys = {str(o).split("=", 1)[0].lstrip("+~") for o in shared_overrides}
                prefix = "train_test_split.scene_filter."
                narrowed = any(
                    prefix + k in ov_keys
                    for k in ("log_names", "has_route", "num_history_frames", "num_future_frames", "frame_interval")
                )
                self._coverage_info = verify_scene_coverage(
                    scene_loader_obj,
                    scene_loader_obj._scene_filter,
                    self.split(),
                    metric_cache_path=OmegaConf.select(self.section, "metric_cache_path"),
                    narrowed_filter=narrowed and prefix + "tokens" not in ov_keys,
                    narrowed_synthetic_logs=prefix + "log_names" in ov_keys and prefix + "synthetic_scene_tokens" not in ov_keys,
                )
            dataset = with_worker_transform(raw_dataset, runtime.agent)
            pad_eval = getattr(getattr(runtime, "args", None), "strategy", None) == "fsdp"
            self.loader = make_loader(dataset, runtime.cfg.dataloader.params, False, runtime.ctx.rank,
                                      runtime.ctx.world_size, pad_eval=pad_eval)
        return self.loader

    def write_trajectories(self, merged: Dict, out_dir: Path) -> Path:
        """Persist {token: poses} in NAVSIM Trajectory pickle format for replay scoring."""
        from navsim.common.dataclasses import Trajectory
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

        if self._coverage_info is not None and len(merged) != self._coverage_info["total_scenes"]:
            raise ValueError(
                f"NAVSIM split {self.split()} generated {len(merged)} trajectories "
                f"but scene coverage expects {self._coverage_info['total_scenes']}"
            )
        path = out_dir / "trajectories.pkl"
        trajectories = {
            token: Trajectory(poses, TrajectorySampling(num_poses=len(poses), interval_length=POSE_INTERVAL_S))
            for token, poses in merged.items()
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(trajectories, f)
        two_stage = bool(self._coverage_info["two_stage"]) if self._coverage_info else ("_two_stage" in self.split())
        entry_name = None
        try:
            root = devkit_root()
            entry_name = TWO_STAGE_ENTRY if two_stage else SCORE_ENTRIES.get(root.name)
        except Exception:
            entry_name = TWO_STAGE_ENTRY if two_stage else None
        coverage_payload = {
            "split": self.split(),
            "two_stage": two_stage,
            "entry": entry_name,
            "tokens": list(trajectories.keys()),
            "num_trajectories": len(trajectories),
            "python_hash_seed": self.hash_seed(),
        }
        if self._coverage_info is not None:
            coverage_payload["original_scenes"] = self._coverage_info["original_scenes"]
            coverage_payload["synthetic_scenes"] = self._coverage_info["synthetic_scenes"]
        coverage_path = out_dir / "navsim_coverage.json"
        coverage_path.write_text(
            json.dumps(coverage_payload, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    def generate(self, runtime, out_dir: Path) -> Path:
        """Trajectories of every split scene from the live model, gathered into one pickle on rank 0."""
        from drivevla.adapters import predict

        merged = predict(runtime.model, self.eval_loader(runtime), runtime.ctx)
        path = out_dir / "trajectories.pkl"
        if runtime.ctx.is_main:
            self.write_trajectories(merged, out_dir)
            logger.info("eval %s: %d trajectories from the training model -> %s", out_dir.name, len(merged), path)
        return path

    def visible_gpus(self) -> int:
        gpus = OmegaConf.select(self.section, "gpus")
        if gpus is not None:
            return len([g for g in str(gpus).split(",") if g.strip()])
        return max(torch.cuda.device_count(), 1)

    def read_result(self, out_dir: Path) -> Dict[str, float]:
        csvs = sorted(out_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime)
        if not csvs:
            raise ValueError(f"no score csv in {out_dir}")
        coverage_path = out_dir / "navsim_coverage.json"
        if coverage_path.is_file():
            coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
            if coverage.get("scoring_error"):
                raise ValueError(f"NAVSIM scorer reported scoring_error: {coverage['scoring_error']}")
            if coverage.get("split") and coverage["split"] != self.split():
                raise ValueError(f"NAVSIM scorer ran split {coverage['split']!r}, expected {self.split()!r}")
            expected_scenes = coverage.get("tokens")
            expected_tokens = None
            try:
                root = devkit_root()
                is_two_stage = bool(coverage.get("two_stage", self.two_stage(root)))
                if self.two_stage(root) and not is_two_stage:
                    raise ValueError(f"NAVSIM split {self.split()} was not scored with synthetic scenes")
                expected_tokens = self.aggregate_tokens(root, is_two_stage, coverage.get("entry"))
            except ImportError:
                pass
            metrics = average_row(csvs[-1], expected_tokens=expected_tokens, expected_scenes=expected_scenes)
            if isinstance(expected_scenes, list):
                metrics["scored_scenes"] = len(expected_scenes)
            return {**metrics, "csv": str(csvs[-1])}
        return {**average_row(csvs[-1]), "csv": str(csvs[-1])}
