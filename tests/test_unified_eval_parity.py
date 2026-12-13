"""Bitwise numerical parity, multi-seed aggregation, ensemble, Odyssey, and NavSafe evaluation tests."""

import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from drivevla.adapters.navsim.agent import ReCogDriveAgent
from drivevla.cache_io import dump_feature_target_to_pickle, seal_cache_manifest
from drivevla.config.replay import save_run_config
from drivevla.distributed import DistributedContext
from drivevla.eval import EVALUATORS
from drivevla.eval.closedloop import NavSafeEvaluator
from drivevla.eval.odyssey import OdysseyEvaluator
from drivevla.eval.openloop import PhysicalAIEvaluator
from drivevla.eval.registry import EvalRuntime
from drivevla.eval.runner import aggregate_seed_metrics, average_trajectories, run_evaluation
from drivevla.train.trainer import Trainer


def _build_synthetic_pai_cache(root: Path, num_samples: int = 3, horizon: int = 8) -> None:
    for split in ("train", "val"):
        for idx in range(num_samples):
            token = f"{split}_sample_{idx:03d}"
            sample_dir = root / split / token
            sample_dir.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(100 + idx)
            traj = np.cumsum(np.stack([np.full(horizon, 2.0), np.full(horizon, 0.1 * idx), np.zeros(horizon)], axis=-1), axis=0)
            dump_feature_target_to_pickle(sample_dir / "features.gz", {
                "last_hidden_state": torch.tensor(rng.normal(size=(2, 1536)), dtype=torch.float32),
                "history_trajectory": torch.zeros(4, 3, dtype=torch.float32),
                "status_feature": torch.zeros(8, dtype=torch.float32),
                "high_command_one_hot": torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32),
            })
            dump_feature_target_to_pickle(sample_dir / "targets.gz", {
                "trajectory": torch.tensor(traj, dtype=torch.float32),
            })
            dump_feature_target_to_pickle(sample_dir / "eval.gz", {
                "trajectory": torch.tensor(traj, dtype=torch.float32),
            })
    seal_cache_manifest(root, signature={"dataset": "physicalai", "views": ["front"], "horizon_s": 4.0})


def _cached_agent_cfg(pai_root: Path):
    return OmegaConf.create({
        "agent": {
            "_target_": "drivevla.adapters.navsim.ReCogDriveAgent",
            "_convert_": "all",
            "trajectory_sampling": {
                "_target_": "nuplan.planning.simulation.trajectory.trajectory_sampling.TrajectorySampling",
                "_convert_": "all",
                "time_horizon": 4,
                "interval_length": 0.5,
            },
            "checkpoint_path": "",
            "vlm_path": "",
            "cam_type": "single",
            "vlm_type": "internvl",
            "dit_type": "small",
            "vlm_size": "small",
            "vlm_hidden_size": 1536,
            "sampling_method": "ddim",
            "cache_mode": False,
            "cache_hidden_state": True,
            "train_backbone": False,
            "training_target": "waypoint",
            "grpo": False,
            "lora_rank": 0,
            "action_norm_min": None,
            "action_norm_max": None,
        },
        "data_loader": "physicalai",
        "physicalai": {"root": str(pai_root)},
        "dataloader": {"params": {"batch_size": 2, "num_workers": 0, "pin_memory": False, "drop_last": False}},
        "evaluator": {"name": None, "physicalai": {"data_overrides": {}}},
    })


def _export_deterministic_run(run_dir: Path, cfg, seed: int) -> tuple[Path, ReCogDriveAgent]:
    from hydra.utils import instantiate

    torch.manual_seed(seed)
    agent = instantiate(cfg.agent).cpu().eval()
    run_dir.mkdir(parents=True, exist_ok=True)
    save_run_config(cfg, run_dir)
    ckpt = run_dir / "last.ckpt"
    trainer_stub = Trainer.__new__(Trainer)
    trainer_stub.agent = agent
    trainer_stub.cfg = cfg
    trainer_stub._config_sha256 = "test-digest"
    trainer_stub.write_ckpt(agent.state_dict(), ckpt)
    return ckpt, agent


def _seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def test_standalone_eval_matches_in_training_evaluator_bitwise(tmp_path: Path, monkeypatch):
    import drivevla.eval.runner as runner_mod

    pai_root = tmp_path / "pai"
    _build_synthetic_pai_cache(pai_root, num_samples=3, horizon=8)
    cfg = _cached_agent_cfg(pai_root)
    run_dir = tmp_path / "run_seed0"
    ckpt, live_agent = _export_deterministic_run(run_dir, cfg, seed=7)
    live_state = {k: v.detach().cpu().clone() for k, v in live_agent.state_dict().items()}

    # Path A: direct in-training OpenLoopEvaluator using live model (same code path as Trainer).
    ctx = DistributedContext()
    try:
        live_agent = live_agent.to(ctx.device).eval()
        runtime = EvalRuntime(cfg=cfg, agent=live_agent, model=live_agent, ctx=ctx)
        ev_live = PhysicalAIEvaluator(cfg, OmegaConf.create({}), tmp_path / "live_eval")
        _seed_all(1234)
        ev_live.during_training(runtime, ckpt, "live")
        live_metrics = ev_live.poll()[0][1]
    finally:
        ctx.close()

    # Path B: standalone unified runner with automatic config replay from ckpt.parent / config.yaml.
    # Reset RNG immediately after load_agent so model __init__ random weights don't shift sampling RNG;
    # also assert exact bitwise weight equality between live and replayed agents.
    real_load_agent = runner_mod.load_agent

    def _checking_load_agent(load_cfg, device):
        loaded = real_load_agent(load_cfg, device)
        for name, ref_tensor in live_state.items():
            assert torch.equal(loaded.state_dict()[name].detach().cpu(), ref_tensor), f"weight drift in {name}"
        _seed_all(1234)
        return loaded

    monkeypatch.setattr(runner_mod, "load_agent", _checking_load_agent)
    summary = run_evaluation(
        checkpoints=[ckpt],
        benchmarks=["physicalai"],
        output_dir=tmp_path / "standalone_eval",
        overrides=["agent.cache_hidden_state=true"],
        allow_agent_overrides=["cache_hidden_state"],
        require_cache_manifest=True,
    )
    assert summary["errors"] == []
    assert summary["mode"] == "single"
    standalone_metrics = summary["per_seed"]["standalone"]["physicalai"]
    for key, live_val in live_metrics.items():
        assert standalone_metrics[key] == pytest.approx(live_val, abs=0.0, rel=0.0), f"metric {key} drifted"
    assert (tmp_path / "standalone_eval" / "summary.json").is_file()
    assert (tmp_path / "standalone_eval" / "summary.md").is_file()


def test_multi_seed_mean_std_and_ensemble_circular_heading(tmp_path: Path):
    # Circular heading averaging across +pi / -pi wraparound.
    p0 = {"tok": np.array([[1.0, 0.0, np.pi - 0.1]], dtype=np.float32)}
    p1 = {"tok": np.array([[3.0, 2.0, -np.pi + 0.1]], dtype=np.float32)}
    avg = average_trajectories([p0, p1])["tok"]
    np.testing.assert_allclose(avg[0, :2], [2.0, 1.0], atol=1e-6)
    assert abs(abs(avg[0, 2]) - np.pi) < 1e-5

    agg = aggregate_seed_metrics({
        "seed_00": {"physicalai": {"ade": 1.0, "fde": 2.0}},
        "seed_01": {"physicalai": {"ade": 3.0, "fde": 4.0}},
    })
    assert agg["physicalai"]["ade"]["mean"] == pytest.approx(2.0)
    assert agg["physicalai"]["ade"]["std"] == pytest.approx(np.sqrt(2.0))
    assert agg["physicalai"]["ade"]["n"] == 2

    # Full end-to-end multi-seed and ensemble runs on two distinct checkpoints.
    pai_root = tmp_path / "pai"
    _build_synthetic_pai_cache(pai_root, num_samples=2, horizon=8)
    cfg = _cached_agent_cfg(pai_root)
    ckpt0, _ = _export_deterministic_run(tmp_path / "s0", cfg, seed=11)
    ckpt1, _ = _export_deterministic_run(tmp_path / "s1", cfg, seed=22)

    ms = run_evaluation(
        checkpoints=[ckpt0, ckpt1],
        benchmarks=["physicalai"],
        output_dir=tmp_path / "eval_multiseed",
        overrides=["agent.cache_hidden_state=true"],
        allow_agent_overrides=["cache_hidden_state"],
    )
    assert ms["mode"] == "multi_seed"
    assert ms["errors"] == []
    assert ms["aggregate_mean_std"]["physicalai"]["ade"]["n"] == 2
    assert "±" in (tmp_path / "eval_multiseed" / "summary.md").read_text(encoding="utf-8")

    ens = run_evaluation(
        checkpoints=[ckpt0, ckpt1],
        benchmarks=["physicalai"],
        output_dir=tmp_path / "eval_ensemble",
        overrides=["agent.cache_hidden_state=true"],
        allow_agent_overrides=["cache_hidden_state"],
        ensemble=True,
    )
    assert ens["mode"] == "ensemble"
    assert ens["errors"] == []
    assert "ade" in ens["per_seed"]["ensemble"]["physicalai"]


def test_odyssey_and_navsafe_evaluators_registered_and_parse_results(tmp_path: Path, monkeypatch):
    assert "odyssey" in EVALUATORS and "navsafe" in EVALUATORS

    ckpt = tmp_path / "best.ckpt"
    torch.save({"state_dict": {}, "vlm_export": False}, ckpt)
    cfg = OmegaConf.create({
        "agent": {
            "_target_": "drivevla.adapters.navsim.ReCogDriveAgent",
            "vlm_path": "/weights/vlm",
            "grpo": True,
            "cache_hidden_state": True,
        }
    })

    # Odyssey evaluator generates replayed NAVSIM agent YAML and parses JSON/CSV metrics.
    odyssey = OdysseyEvaluator(
        cfg,
        OmegaConf.create({
            "simulator_command": ["python", "run_odyssey.py", "{agent_yaml}", "{output_dir}"],
            "result_file": "odyssey_scores.json",
        }),
        tmp_path / "odyssey_out",
    )
    out_dir = tmp_path / "odyssey_out" / "run"
    argv = odyssey.command(ckpt, out_dir, "run")
    assert argv[0] == "python" and argv[2].endswith("trained_agent.yaml")
    saved_agent = OmegaConf.load(out_dir / "config" / "agent" / "trained_agent.yaml")
    assert saved_agent.grpo is False and saved_agent.cache_hidden_state is False
    (out_dir / "odyssey_scores.json").write_text(
        json.dumps({"RouteDS": 43.3, "SDC": 87.0, "PLCA": 83.7, "PLCS": 67.5, "Eff": 78.0, "Comf": 67.0}),
        encoding="utf-8",
    )
    parsed = odyssey.read_result(out_dir)
    assert parsed["route_ds"] == pytest.approx(43.3)
    assert parsed["plca"] == pytest.approx(83.7)

    # NavSafe evaluator expands {agent_config_dir} and {agent_yaml} with policy_owned_by_simulator=True by default.
    monkeypatch.setattr(NavSafeEvaluator, "_devkit_root", staticmethod(lambda: tmp_path))
    navsafe = NavSafeEvaluator(
        cfg,
        OmegaConf.create({
            "simulator_command": ["python", "run_navsafe.py", "{agent_config_dir}", "{agent_yaml}", "{output_dir}"],
        }),
        tmp_path / "navsafe_out",
    )
    assert navsafe.policy_owned_by_simulator is True
    ns_dir = tmp_path / "navsafe_out" / "run"
    ns_argv = navsafe.command(ckpt, ns_dir, "run")
    runner_cfg = json.loads(Path(ns_argv[2]).read_text(encoding="utf-8"))
    assert runner_cfg["protocol"] == "navsafe"
    assert runner_cfg["simulator_command"][2].endswith("config")
    assert runner_cfg["simulator_command"][3].endswith("trained_agent.yaml")
