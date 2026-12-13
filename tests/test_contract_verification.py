"""Tests for cross-dataset fail-fast training and evaluation contract verification."""

from pathlib import Path

from omegaconf import OmegaConf
import pytest

from drivevla.cache_io import seal_cache_manifest
from drivevla.config.replay import save_run_config
from drivevla.contract import ContractViolationError, verify_eval_contract, verify_training_contract


def _train_cfg(**updates):
    base = {
        "agent": {
            "vlm_type": "qwen",
            "vlm_size": "small",
            "vlm_hidden_size": None,
            "dit_type": "small",
            "cam_type": "multi",
            "cameras": None,
            "cache_hidden_state": False,
            "train_backbone": False,
            "lora_rank": 128,
            "training_target": "waypoint",
            "grpo": False,
            "grpo_reward": "navsim_pdm",
            "grpo_waymo_dev_rfs": False,
            "metric_cache_path": "",
            "checkpoint_path": "",
            "action_norm_min": None,
            "action_norm_max": None,
            "trajectory_sampling": {"time_horizon": 5, "interval_length": 0.5},
        },
        "data_loader": "physicalai",
        "waymoe2e": False,
        "waymoe2e_train_split": "training",
        "waymoe2e_val_split": "val",
        "cache_path": None,
        "physicalai": {"root": None},
        "nuscenes": {"root": None},
        "force_cache_computation": False,
    }
    cfg = OmegaConf.create(base)
    OmegaConf.set_struct(cfg, False)
    for dotted, value in updates.items():
        OmegaConf.update(cfg, dotted, value, merge=True)
    return cfg


def test_training_contract_catches_static_misconfigurations(tmp_path: Path):
    # 5 s dataset with 4 s IL horizon warns (targets are sliced) without blocking 4 s mixtures.
    rep_4s = verify_training_contract(_train_cfg(**{"agent.trajectory_sampling.time_horizon": 4}))
    assert rep_4s["errors"] == []
    assert any("time_horizon" in w for w in rep_4s["warnings"])

    # Waymo GRPO strictly requires >= 5 s horizon.
    with pytest.raises(ContractViolationError, match=">= 5 s"):
        verify_training_contract(_train_cfg(**{
            "data_loader": "waymoe2e",
            "waymoe2e": True,
            "agent.trajectory_sampling.time_horizon": 4,
            "agent.grpo": True,
            "agent.grpo_reward": "waymo_ade",
        }))

    # cache_hidden_state + multi-view fails fast.
    with pytest.raises(ContractViolationError, match="cache_hidden_state"):
        verify_training_contract(_train_cfg(**{"agent.cache_hidden_state": True, "agent.cam_type": "multi"}))

    # train_backbone + lora_rank > 0 fails fast.
    with pytest.raises(ContractViolationError, match="train_backbone"):
        verify_training_contract(_train_cfg(**{"agent.train_backbone": True, "agent.lora_rank": 16}))

    # Malformed action_norm bounds fail fast.
    with pytest.raises(ContractViolationError, match="strictly less"):
        verify_training_contract(_train_cfg(**{
            "agent.action_norm_min": [10.0, -5.0, -3.14],
            "agent.action_norm_max": [5.0, 5.0, 3.14],
        }))

    # 5 s default action_norm produces a warning (not an error).
    report = verify_training_contract(_train_cfg())
    assert report["errors"] == []
    assert any("action_norm" in w for w in report["warnings"])

    # RL on NAVSIM without metric_cache_path fails fast.
    with pytest.raises(ContractViolationError, match="metric_cache_path"):
        verify_training_contract(_train_cfg(**{
            "data_loader": "navsim",
            "agent.grpo": True,
            "agent.grpo_reward": "navsim_pdm",
            "agent.metric_cache_path": "",
        }))

    # Waymo RFS on val without dev opt-in fails fast.
    with pytest.raises(ContractViolationError, match="grpo_waymo_dev_rfs"):
        verify_training_contract(_train_cfg(**{
            "data_loader": "waymoe2e",
            "waymoe2e": True,
            "waymoe2e_train_split": "val",
            "agent.grpo": True,
            "agent.grpo_reward": "waymo_rfs",
        }))


def test_training_contract_checks_cache_manifest_and_continuation_checkpoint(tmp_path: Path):
    pai_root = tmp_path / "pai_cache"
    seal_cache_manifest(
        pai_root,
        signature={"dataset": "physicalai", "views": ["front"], "horizon_s": 5.0},
    )
    # Multi-view run requesting side cameras against a front-only cache fails fast.
    with pytest.raises(ContractViolationError, match="views"):
        verify_training_contract(_train_cfg(**{
            "physicalai.root": str(pai_root),
            "agent.cam_type": "multi",
            "agent.cameras": ["front", "front_left"],
        }))

    # Non-strict mode downgrades errors to warnings.
    report = verify_training_contract(
        _train_cfg(**{
            "physicalai.root": str(pai_root),
            "agent.cam_type": "multi",
            "agent.cameras": ["front", "front_left"],
        }),
        strict=False,
    )
    assert len(report["errors"]) >= 1

    # Continuation checkpoint mismatching vlm_type fails fast.
    prev_run = tmp_path / "prev_run"
    prev_run.mkdir()
    prev_ckpt = prev_run / "last.ckpt"
    prev_ckpt.write_bytes(b"weights")
    save_run_config(_train_cfg(**{"agent.vlm_type": "internvl"}), prev_run)
    with pytest.raises(ContractViolationError, match="agent.vlm_type"):
        verify_training_contract(_train_cfg(**{"agent.checkpoint_path": str(prev_ckpt)}))

    # Stage-1 (lora_rank=0, single) -> Stage-2 (lora_rank=16, multi) continuation is allowed with warning.
    stage1_run = tmp_path / "stage1_run"
    stage1_run.mkdir()
    stage1_ckpt = stage1_run / "last.ckpt"
    stage1_ckpt.write_bytes(b"weights")
    save_run_config(_train_cfg(**{"agent.lora_rank": 0, "agent.cam_type": "single"}), stage1_run)
    stage2_rep = verify_training_contract(_train_cfg(**{
        "agent.checkpoint_path": str(stage1_ckpt),
        "agent.lora_rank": 16,
        "agent.cam_type": "multi",
    }))
    assert stage2_rep["errors"] == []
    assert any("cam_type" in w for w in stage2_rep["warnings"])

    # Mixture uses each source entry's own overrides for manifest checks.
    nav_dir = tmp_path / "nav_cache"
    waymo_dir = tmp_path / "waymo_cache"
    seal_cache_manifest(nav_dir, signature={"dataset": "navsim", "cache_hidden_state": False, "views": ["front"], "horizon_s": 4.0})
    seal_cache_manifest(waymo_dir / "training", signature={"dataset": "waymoe2e", "views": ["front"], "horizon_s": 5.0})
    mix_cfg = _train_cfg(**{
        "data_loader": "mixture",
        "agent.cam_type": "single",
        "agent.trajectory_sampling.time_horizon": 4,
        "cache_path": str(nav_dir),
        "mixture": [
            {"loader": "navsim", "weight": 1.0},
            {"loader": "waymoe2e", "weight": 0.5, "overrides": {"cache_path": str(waymo_dir)}},
        ],
    })
    mix_rep = verify_training_contract(mix_cfg)
    assert mix_rep["errors"] == []


def test_eval_contract_checks_benchmarks_and_required_inputs(tmp_path: Path):
    ckpt = tmp_path / "best.ckpt"
    ckpt.write_bytes(b"weights")
    cfg = _train_cfg(evaluator={"vqa": {"data": None}, "alpasim": {"simulator_command": []},
                                "odyssey": {"simulator_command": []}, "navsafe": {"simulator_command": []}})

    with pytest.raises(ContractViolationError, match="Unknown benchmark"):
        verify_eval_contract(cfg, ["does_not_exist"], [ckpt])

    with pytest.raises(ContractViolationError, match="physicalai.root"):
        verify_eval_contract(cfg, ["physicalai"], [ckpt])

    with pytest.raises(ContractViolationError, match="evaluator.vqa.data"):
        verify_eval_contract(cfg, ["drivelm"], [ckpt])

    for closed_bench in ("alpasim", "odyssey", "navsafe"):
        with pytest.raises(ContractViolationError, match="simulator_command"):
            verify_eval_contract(cfg, [closed_bench], [ckpt])
