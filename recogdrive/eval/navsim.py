"""NAVSIM PDMS (1.1) / EPDMS (2.0) through each tree's own scoring entry: navtest-style splits with the one-stage
entry, the 2.0 two-stage splits (navhard_two_stage, navsafe_two_stage, ...) with the official two-stage one.

During training the trainer's model generates the trajectories on the training GPUs (like validation), second-stage
synthetic scenes included, and the official scoring runs on CPU in the background with a replay agent, so evaluation
never loads a second model onto the GPUs training uses. The final evaluation runs the trained agent once training
has ended. The agent's eval forward returns `pred_traj`, (batch, poses, 3) in the ego frame at 0.5 s spacing.
"""

import logging
import pickle
import sys
from pathlib import Path
from typing import Dict, List

import torch
from omegaconf import OmegaConf

from recogdrive.eval.registry import SubprocessEvaluator, average_row, register
from recogdrive.infer import vlm_export_path

logger = logging.getLogger(__name__)

# (script, torch.distributed across GPUs) of the final evaluation with the trained agent
ENTRIES = {"navsim1.1": ("run_pdm_score_recogdrive.py", True), "navsim2.0": ("run_pdm_score_one_stage.py", False)}
TWO_STAGE_ENTRY = "run_pdm_score.py"  # NAVSIM 2.0 two-stage EPDMS
SCORE_ENTRIES = {"navsim1.1": "run_pdm_score.py", "navsim2.0": "run_pdm_score_one_stage.py"}
POSE_INTERVAL_S = 0.5


def devkit_root() -> Path:
    import navsim

    return Path(navsim.__file__).resolve().parents[1]


@register("navsim")
class NavsimEvaluator(SubprocessEvaluator):
    def __init__(self, cfg, section, output_dir: Path):
        super().__init__(cfg, section, output_dir)
        self.loader = None
        self.in_process = not bool(OmegaConf.select(cfg, "agent.cache_hidden_state"))

    def split(self) -> str:
        return str(OmegaConf.select(self.section, "split") or "navtest")

    def split_overrides(self) -> List[str]:
        return [f"train_test_split={self.split()}"] + [str(o) for o in (OmegaConf.select(self.section, "split_overrides") or [])]

    def two_stage(self, root: Path) -> bool:
        if root.name == "navsim2.0" and self.split().endswith("two_stage"):
            return True
        if self.split().endswith("two_stage"):
            raise ValueError(f"split {self.split()} needs the NAVSIM 2.0 devkit, found {root}")
        return False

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
        agent = OmegaConf.to_container(self.cfg.agent, resolve=True)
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

    def child_env(self) -> Dict[str, str]:
        env = super().child_env()
        # Evaluation is forward-only; keep VLM on native SDPA instead of compiling flex_attention in subprocesses.
        env.setdefault("TORCH_COMPILE_DISABLE", "1")
        return env

    def command(self, ckpt: Path, out_dir: Path, tag: str) -> List[str]:
        root = devkit_root()
        if root.name not in ENTRIES:
            raise ValueError(f"cannot pick a NAVSIM scoring entry for devkit {root}")
        script, distributed = (TWO_STAGE_ENTRY, False) if self.two_stage(root) else ENTRIES[root.name]
        config_dir = out_dir / "config"
        self.agent_config(ckpt, config_dir)
        overrides = self.overrides(config_dir, out_dir, tag, "trained_agent")
        entry = str(root / "navsim" / "planning" / "script" / script)
        if not distributed:
            # NAVSIM 2.0 defaults to CPU-only Ray workers; keep GPU neural-agent evaluation single-process unless overridden.
            if not any(o.lstrip("+~").split("=", 1)[0] == "worker" for o in overrides):
                overrides = ["worker=sequential", *overrides]
            return [sys.executable, entry, *overrides]
        nproc = OmegaConf.select(self.section, "nproc") or self.visible_gpus()
        return [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}", entry, *overrides]

    def replay_command(self, trajectories: Path, out_dir: Path, tag: str) -> List[str]:
        root = devkit_root()
        config_dir = out_dir / "config"
        (config_dir / "agent").mkdir(parents=True, exist_ok=True)
        OmegaConf.save(
            OmegaConf.create({"_target_": "recogdrive.eval.navsim_replay.ReplayAgent",
                              "trajectories_path": str(trajectories.resolve())}),
            config_dir / "agent" / "replay_agent.yaml",
        )
        script = TWO_STAGE_ENTRY if self.two_stage(root) else SCORE_ENTRIES[root.name]
        entry = str(root / "navsim" / "planning" / "script" / script)
        return [sys.executable, entry, *self.overrides(config_dir, out_dir, tag, "replay_agent")]

    def release(self) -> None:
        self.loader = None  # its worker transform holds the agent, VLM included

    def during_training(self, trainer, ckpt: Path, tag: str) -> None:
        if getattr(trainer.agent, "cache_hidden_state", False):
            # The cached training policy has no VLM for fresh evaluation scenes.
            return super().during_training(trainer, ckpt, tag)
        out_dir = self.root / tag
        trajectories = self.generate(trainer, out_dir)
        if trainer.ctx.is_main:
            env = {**self.child_env(), "CUDA_VISIBLE_DEVICES": ""}
            self.launch(self.replay_command(trajectories, out_dir, tag), out_dir, tag, env)

    def finish(self, final_ckpt):
        # Online policies already generated their final replay before GPU release.
        return super().finish(None if self.in_process else final_ckpt)

    def eval_loader(self, trainer):
        if self.loader is None:
            from hydra import compose
            from hydra.core.hydra_config import HydraConfig

            from recogdrive.data import make_loader
            from recogdrive.data.navsim import navsim_loader
            from recogdrive.data.registry import with_worker_transform

            split_cfg = compose(config_name=HydraConfig.get().job.config_name, overrides=self.split_overrides())
            dataset = with_worker_transform(navsim_loader(split_cfg, trainer.agent, "test"), trainer.agent)
            self.loader = make_loader(dataset, trainer.cfg.dataloader.params, False, trainer.ctx.rank,
                                      trainer.ctx.world_size)
        return self.loader

    def generate(self, trainer, out_dir: Path) -> Path:
        """Trajectories of every split scene from the trainer's model, gathered into one pickle on rank 0."""
        from recogdrive.adapters import predict

        merged = predict(trainer.model, self.eval_loader(trainer), trainer.ctx)
        path = out_dir / "trajectories.pkl"
        if trainer.ctx.is_main:
            from navsim.common.dataclasses import Trajectory
            from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

            trajectories = {
                token: Trajectory(poses, TrajectorySampling(num_poses=len(poses), interval_length=POSE_INTERVAL_S))
                for token, poses in merged.items()
            }
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:
                pickle.dump(trajectories, f)
            logger.info("eval %s: %d trajectories from the training model -> %s", out_dir.name, len(trajectories), path)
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
        return {**average_row(csvs[-1]), "csv": str(csvs[-1])}
