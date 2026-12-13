"""Tests for checkpoint-adjacent run config saving, discovery, locked replay, and multi-seed parity."""

from pathlib import Path

from omegaconf import OmegaConf
import pytest

from drivevla.config.replay import (
    META_KEY,
    RUN_CONFIG_NAME,
    config_digest,
    discover_run_config,
    load_replay_config,
    save_run_config,
)


def _sample_cfg(**agent_updates):
    agent = {
        "_target_": "drivevla.adapters.navsim.ReCogDriveAgent",
        "vlm_type": "qwen",
        "vlm_size": "small",
        "vlm_hidden_size": None,
        "vlm_path": "/weights/qwen",
        "dit_type": "small",
        "lora_rank": 128,
        "lora_alpha": 16,
        "lora_targets": None,
        "cam_type": "multi",
        "cameras": None,
        "training_target": "waypoint",
        "sampling_method": "flow",
        "trajectory_sampling": {"time_horizon": 5, "interval_length": 0.5},
        "action_norm_min": [-5.0, -30.0, -3.14],
        "action_norm_max": [110.0, 30.0, 3.14],
        "grpo": True,
        "cache_mode": True,
        "cache_hidden_state": True,
        "train_backbone": True,
    }
    agent.update(agent_updates)
    return OmegaConf.create({
        "agent": agent,
        "data_loader": "physicalai",
        "physicalai": {"root": "/data/pai"},
        "evaluator": {"name": None, "split": "navtest"},
    })


def test_save_and_discover_config_priority(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ckpt = run_dir / "best-EMA.ckpt"
    ckpt.write_bytes(b"ckpt")

    # Legacy Hydra layout works automatically.
    legacy = run_dir / "code" / "hydra" / "config.yaml"
    legacy.parent.mkdir(parents=True)
    OmegaConf.save(_sample_cfg(), legacy)
    assert discover_run_config(ckpt) == legacy.resolve()

    # Standard checkpoint-adjacent config.yaml takes precedence over legacy Hydra path.
    saved = save_run_config(_sample_cfg(), run_dir, navsim_tree="2.0")
    assert saved == run_dir / RUN_CONFIG_NAME
    assert discover_run_config(ckpt) == saved.resolve()

    # Explicit config always wins.
    explicit = tmp_path / "custom.yaml"
    OmegaConf.save(_sample_cfg(), explicit)
    assert discover_run_config(ckpt, explicit_config=explicit) == explicit.resolve()

    # Digest is deterministic.
    assert config_digest(_sample_cfg()) == config_digest(_sample_cfg())


def test_load_replay_config_normalizes_eval_flags_and_locks_architecture(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ckpt = run_dir / "last.ckpt"
    ckpt.write_bytes(b"ckpt")
    save_run_config(_sample_cfg(), run_dir)

    cfg, paths = load_replay_config(
        ckpt,
        overrides=["agent.vlm_path=/new/cluster/qwen", "evaluator.split=navhard_two_stage"],
    )
    assert paths == [(run_dir / RUN_CONFIG_NAME).resolve()]
    assert META_KEY not in cfg
    assert cfg.agent.grpo is False
    assert cfg.agent.cache_mode is False
    assert cfg.agent.cache_hidden_state is False
    assert cfg.agent.train_backbone is False
    assert cfg.agent.vlm_path == "/new/cluster/qwen"
    assert cfg.agent.action_norm_max == [110.0, 30.0, 3.14]
    assert cfg.evaluator.split == "navhard_two_stage"

    # Locked fields cannot be silently mutated at eval time.
    for locked_override in ("agent.lora_rank=0", "agent.cam_type=single", "agent.action_norm_max=[62,15,3.14]"):
        with pytest.raises(ValueError, match="locked"):
            load_replay_config(ckpt, overrides=[locked_override])

    # Explicit opt-in unlocks an override for ablations.
    cfg_ablation, _ = load_replay_config(
        ckpt,
        overrides=["agent.cam_type=single"],
        allow_agent_overrides=["cam_type"],
    )
    assert cfg_ablation.agent.cam_type == "single"


def test_load_replay_config_verifies_multi_seed_consistency(tmp_path: Path):
    run0 = tmp_path / "seed0"
    run1 = tmp_path / "seed1"
    run0.mkdir()
    run1.mkdir()
    ckpt0 = run0 / "best.ckpt"
    ckpt1 = run1 / "best.ckpt"
    ckpt0.write_bytes(b"0")
    ckpt1.write_bytes(b"1")

    save_run_config(_sample_cfg(), run0)
    save_run_config(_sample_cfg(), run1)
    cfg, paths = load_replay_config([ckpt0, ckpt1])
    assert len(paths) == 2
    assert cfg.agent.lora_rank == 128

    # Mutating a locked field on seed1 must fail fast.
    save_run_config(_sample_cfg(lora_rank=0), run1)
    with pytest.raises(ValueError, match="lora_rank"):
        load_replay_config([ckpt0, ckpt1])


def test_relocate_missing_assets_via_env_var(tmp_path: Path, monkeypatch):
    from drivevla.config.replay import relocate_missing_assets

    local_vlm = tmp_path / "relocated_qwen"
    local_vlm.mkdir()
    monkeypatch.setenv("DRIVEVLA_VLM_PATH", str(local_vlm))
    cfg = _sample_cfg(vlm_path="/nonexistent/machine_a/qwen")
    relocate_missing_assets(cfg.agent)
    assert cfg.agent.vlm_path == str(local_vlm.resolve())


def test_replay_rewrites_legacy_recogdrive_targets(tmp_path: Path):
    run_dir = tmp_path / "legacy_run"
    run_dir.mkdir()
    ckpt = run_dir / "last.ckpt"
    ckpt.write_bytes(b"ckpt")
    legacy_cfg = _sample_cfg(_target_="recogdrive.adapters.navsim.ReCogDriveAgent")
    OmegaConf.set_struct(legacy_cfg, False)
    legacy_cfg["_recogdrive_meta"] = {"schema_version": 1}
    OmegaConf.save(legacy_cfg, run_dir / RUN_CONFIG_NAME)
    replayed, _ = load_replay_config(ckpt)
    assert replayed.agent._target_ == "drivevla.adapters.navsim.ReCogDriveAgent"
    assert "_recogdrive_meta" not in replayed
