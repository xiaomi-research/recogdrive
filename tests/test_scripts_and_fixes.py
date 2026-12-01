"""Regression tests for launcher scripts, multi-GPU eval gather, LoRA/cache guards, and NAVSIM 2.0 workers."""

import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


def _capture_launcher(tmp_path: Path, script_rel: str, env_overrides=None, extra_args=()):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("shell launcher validation needs bash")
    capture = tmp_path / "argv"
    pypath_file = tmp_path / "pypath"
    stub = (
        "#!/usr/bin/env bash\n"
        'printf "%s\\0" "$@" > "$RECOGDRIVE_CAPTURE"\n'
        'printf "%s" "${PYTHONPATH:-}" > "$RECOGDRIVE_PYPATH"\n'
    ).encode("utf-8")
    for name in ("torchrun", "python"):
        bin_path = tmp_path / name
        bin_path.write_bytes(stub)
        bin_path.chmod(0o755)
    env = os.environ.copy()
    for key in (
        "NAVSIM_TREE", "NAVSIM_DEVKIT_ROOT", "PYTHONPATH", "NUPLAN_MAPS_ROOT",
        "NAVSIM_EXP_ROOT", "OPENSCENE_DATA_ROOT", "TRAIN_TEST_SPLIT", "CACHE_PATH",
        "METRIC_CACHE_PATH", "CHECKPOINT", "VLM_PATH", "CAM_TYPE", "SAMPLING_METHOD",
        "OPTIMIZER_TYPE", "RL_PRECISION", "GRPO_NUM_ITERATIONS", "GRPO_OBJECTIVE",
        "TRAINING_CONFIG", "OUTPUT_DIR", "MODEL_FAMILY", "PAI_VIEWS", "WORKER",
        "MLP_ROLE_INDEX", "MLP_WORKER_0_HOST", "MLP_WORKER_0_PORT", "IDP_MASTER_ADDR",
    ):
        env.pop(key, None)
    env.update(
        PATH=str(tmp_path) + os.pathsep + env["PATH"],
        RECOGDRIVE_CAPTURE=str(capture),
        RECOGDRIVE_PYPATH=str(pypath_file),
        NAVSIM_EXP_ROOT=str(tmp_path / "exp"),
        NUPLAN_MAPS_ROOT=str(tmp_path / "maps"),
        OPENSCENE_DATA_ROOT=str(tmp_path / "data"),
        LOG_FILE=str(tmp_path / "run.log"),
        GPUS="2",
        GPUS_PER_NODE="2",
    )
    if env_overrides:
        env.update(env_overrides)
    result = subprocess.run(
        [bash, str(ROOT / "scripts" / script_rel), *extra_args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"{script_rel} failed: {result.stderr}"
    argv = capture.read_bytes().decode().split("\0")[:-1]
    pypath = pypath_file.read_text(encoding="utf-8")
    return argv, pypath, env


def _compose(tree: str, config_group: str, config_name: str, overrides, env):
    devkit = str(ROOT / f"navsim{tree}")
    config_dir = ROOT / f"navsim{tree}" / "navsim/planning/script/config" / config_group
    saved_env = {k: os.environ.get(k) for k in ("NAVSIM_EXP_ROOT", "OPENSCENE_DATA_ROOT", "NUPLAN_MAPS_ROOT")}
    saved_path = list(sys.path)
    saved_mods = {k: v for k, v in sys.modules.items() if k == "navsim" or k.startswith("navsim.")}
    for k in saved_env:
        os.environ[k] = env[k]
    for k in list(saved_mods):
        sys.modules.pop(k, None)
    sys.path = [devkit] + [p for p in sys.path if Path(p).resolve() not in {ROOT / "navsim1.1", ROOT / "navsim2.0"}]
    try:
        with initialize_config_dir(config_dir=str(config_dir), version_base=None):
            return compose(config_name=config_name, overrides=overrides)
    finally:
        for k in list(sys.modules):
            if k == "navsim" or k.startswith("navsim."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_all_shell_scripts_use_lf_and_valid_bash_syntax():
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash syntax validation needs bash")
    scripts = sorted((ROOT / "scripts").rglob("*.sh"))
    assert scripts
    for script in scripts:
        raw = script.read_bytes()
        assert b"\r\n" not in raw, f"CRLF found in {script.relative_to(ROOT)}"
    res = subprocess.run(
        [bash, "-c", 'for f in "$@"; do bash -n "$f" || exit 1; done', "_", *[str(s) for s in scripts]],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, f"bash -n failed: {res.stderr}"


def test_navsim20_rl_launcher_is_compatible_with_main_grpo_objective(tmp_path):
    argv, pypath, env = _capture_launcher(
        tmp_path,
        "train/run_recogdrive_internvl3_navsim20_rl.sh",
        env_overrides={"CHECKPOINT": "/ckpt/il.ckpt", "METRIC_CACHE_PATH": "/cache/m", "TRAIN_TEST_SPLIT": "mini"},
    )
    assert str(ROOT) in pypath.replace("\\", "/") or ROOT.name in pypath
    idx = next(i for i, a in enumerate(argv) if a.endswith("run_recogdrive_train.py"))
    cfg = _compose("2.0", "training", "default_training", argv[idx + 1 :], env)
    assert cfg.agent.grpo is True
    assert cfg.agent.grpo_objective == "main"
    assert cfg.agent.grpo_num_iterations == 1
    assert cfg.train.precision == "fp32"


def test_muon_rl_launcher_defaults_to_bf16_while_adamw_keeps_fp32(tmp_path):
    argv_muon, _, env_muon = _capture_launcher(
        tmp_path,
        "train/run_recogdrive_internvl3_waypoint_rl.sh",
        env_overrides={"OPTIMIZER_TYPE": "muon", "CHECKPOINT": "/ckpt/il.ckpt", "METRIC_CACHE_PATH": "/cache/m", "TRAIN_TEST_SPLIT": "mini"},
    )
    idx = next(i for i, a in enumerate(argv_muon) if a.endswith("run_recogdrive_train.py"))
    cfg_muon = _compose("1.1", "training", "default_training", argv_muon[idx + 1 :], env_muon)
    assert cfg_muon.agent.optimizer_type == "muon"
    assert cfg_muon.train.strategy == "ddp"
    assert cfg_muon.train.precision == "bf16"

    argv_adam, _, env_adam = _capture_launcher(
        tmp_path,
        "train/run_recogdrive_internvl3_waypoint_rl.sh",
        env_overrides={"OPTIMIZER_TYPE": "adamw", "CHECKPOINT": "/ckpt/il.ckpt", "METRIC_CACHE_PATH": "/cache/m", "TRAIN_TEST_SPLIT": "mini"},
    )
    idx = next(i for i, a in enumerate(argv_adam) if a.endswith("run_recogdrive_train.py"))
    cfg_adam = _compose("1.1", "training", "default_training", argv_adam[idx + 1 :], env_adam)
    assert cfg_adam.agent.optimizer_type == "adamw"
    assert cfg_adam.train.precision == "fp32"


def test_physicalai_qwen_multiview_sets_qwen_image_options(tmp_path):
    argv, _, env = _capture_launcher(
        tmp_path,
        "train/run_recogdrive_physicalai_il.sh",
        env_overrides={"PHYSICALAI_ROOT": "/pai/cache", "MODEL_FAMILY": "qwenvl3", "PAI_VIEWS": "multi", "CACHE_HIDDEN_STATE": "False", "TRAIN_TEST_SPLIT": "mini"},
    )
    idx = next(i for i, a in enumerate(argv) if a.endswith("run_recogdrive_train.py"))
    cfg = _compose("1.1", "training", "default_training", argv[idx + 1 :], env)
    assert cfg.agent.vlm_type == "qwen"
    assert cfg.agent.cam_type == "multi"
    assert list(cfg.agent.qwen_image_short_sides) == [960, 480]
    assert cfg.agent.qwen_max_input_tokens == 8704


@pytest.mark.parametrize(
    "script,tree,expected_vlm_type,expected_vlm_size,expected_cam",
    [
        ("evaluation/run_recogdrive_agent_pdm_score_evaluation_2b.sh", "1.1", "internvl", "small", "single"),
        ("evaluation/run_recogdrive_agent_pdm_score_evaluation_8b.sh", "1.1", "internvl", "large", "single"),
        ("evaluation/run_recogdrive_agent_pdm_score_evaluation_qwen.sh", "1.1", "qwen", "small", "multi"),
        ("evaluation/run_recogdrive_agent_epdms_navsim20.sh", "2.0", "internvl", "small", "single"),
        ("evaluation/run_recogdrive_agent_epdms_navsim20_qwen.sh", "2.0", "qwen", "small", "multi"),
    ],
)
def test_recogdrive_eval_launchers_compose_cleanly_without_hardcoded_paths(
    tmp_path, script, tree, expected_vlm_type, expected_vlm_size, expected_cam
):
    argv, pypath, env = _capture_launcher(
        tmp_path,
        script,
        env_overrides={
            "CHECKPOINT": "/ckpt/model.ckpt",
            "VLM_PATH": "/weights/vlm",
            "METRIC_CACHE_PATH": "/cache/metric",
        },
    )
    assert "navsim-main" not in " ".join(argv)
    assert f"navsim{tree}" in pypath and ROOT.name in pypath
    idx = next(i for i, a in enumerate(argv) if a.endswith(".py"))
    if tree == "1.1":
        assert any(a.startswith("--master_port=") for a in argv[:idx])
    else:
        assert "worker=sequential" in argv[idx + 1 :]
    cfg = _compose(tree, "pdm_scoring", "default_run_pdm_score", argv[idx + 1 :], env)
    assert cfg.agent.vlm_type == expected_vlm_type
    assert cfg.agent.vlm_size == expected_vlm_size
    assert cfg.agent.dit_type == "small"
    assert cfg.agent.cam_type == expected_cam
    assert cfg.agent.checkpoint_path == "/ckpt/model.ckpt"
    assert cfg.agent.vlm_path == "/weights/vlm"
    assert cfg.metric_cache_path == "/cache/metric"
    if expected_vlm_type == "qwen":
        assert list(cfg.agent.qwen_image_short_sides) == [960, 480]
        assert cfg.agent.qwen_max_input_tokens == 8704


@pytest.mark.parametrize(
    "script,tree",
    [
        ("evaluation/run_recogdrive_agent_pdm_score_evaluation_2b.sh", "1.1"),
        ("evaluation/run_recogdrive_agent_epdms_navsim20.sh", "2.0"),
        ("evaluation/run_recogdrive_agent_epdms_navsim20_qwen.sh", "2.0"),
    ],
)
def test_eval_launchers_delegate_to_navsim_eval_when_training_config_set(tmp_path, script, tree):
    argv, _, _ = _capture_launcher(
        tmp_path,
        script,
        env_overrides={
            "TRAINING_CONFIG": "/run/code/hydra/config.yaml",
            "CHECKPOINT": "/run/last.ckpt",
            "METRIC_CACHE_PATH": "/cache/metric",
            "OUTPUT_DIR": str(tmp_path / "eval_out"),
        },
    )
    assert argv[0].endswith("scripts/verify/navsim_eval.py")
    assert "--training-config" in argv and "/run/code/hydra/config.yaml" in argv
    assert "--checkpoint" in argv and "/run/last.ckpt" in argv
    if tree == "1.1":
        assert "--nproc" in argv


@pytest.mark.parametrize("tree", ["1.1", "2.0"])
@pytest.mark.parametrize("script,expected_split", [
    ("cache_dataset/run_metric_caching.sh", "navtest"),
    ("cache_dataset/run_metric_caching_train.sh", "navtrain"),
])
def test_metric_caching_launchers_support_both_navsim_trees(tmp_path, tree, script, expected_split):
    argv, pypath, env = _capture_launcher(
        tmp_path,
        script,
        env_overrides={"NAVSIM_TREE": tree, "CACHE_PATH": "/cache/metrics_out"},
    )
    assert "navsim-main" not in " ".join(argv)
    assert f"navsim{tree}" in pypath and ROOT.name in pypath
    idx = next(i for i, a in enumerate(argv) if a.endswith("run_metric_caching.py"))
    overrides = argv[idx + 1 :]
    assert f"train_test_split={expected_split}" in overrides
    # Swap navtrain -> mini when composing to avoid pure-Python PyYAML parsing the 2.4 MB navtrain scene list.
    compose_overrides = ["train_test_split=mini" if o == "train_test_split=navtrain" else o for o in overrides]
    cfg = _compose(tree, "metric_caching", "default_metric_caching", compose_overrides, env)
    if tree == "2.0":
        assert cfg.metric_cache_path == "/cache/metrics_out"
    else:
        assert cfg.cache.cache_path == "/cache/metrics_out"


def test_stage1_vlm_eval_launchers_work_single_node_without_mlp_env(tmp_path):
    for script, expected_agent in (
        ("evaluation/run_internvl_agent_pdm_score_evaluation.sh", "internvl_agent"),
        ("evaluation/run_qwen_agent_pdm_score_evaluation.sh", "qwen_agent"),
    ):
        argv, pypath, env = _capture_launcher(
            tmp_path,
            script,
            env_overrides={"CHECKPOINT": "/weights/vlm", "METRIC_CACHE_PATH": "/cache/metric"},
        )
        assert "navsim-main" not in " ".join(argv)
        assert "--nnodes=1" in argv
        assert "--master_addr=127.0.0.1" in argv
        assert f"agent={expected_agent}" in argv
        assert "navsim1.1" in pypath and ROOT.name in pypath


def test_multigpu_eval_deserialize_handles_unequal_rank_sizes_and_empty_ranks():
    import importlib.util
    torch = pytest.importorskip("torch")

    script_path = ROOT / "navsim1.1/navsim/planning/script/run_pdm_score_recogdrive.py"
    spec = importlib.util.spec_from_file_location("_test_run_pdm_score_recogdrive", script_path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError as exc:
        pytest.skip(f"navsim1.1 dependencies unavailable: {exc}")

    rank0 = pickle.dumps([{"token": "a", "valid": True, "score": 0.8, "rank": 0}])
    rank1 = pickle.dumps([
        {"token": "b_longer_token_name", "valid": True, "score": 0.9123456, "rank": 1},
        {"token": "c_another_scene", "valid": True, "score": 0.7777777, "rank": 1},
    ])
    rank2 = pickle.dumps([])
    assert len(rank1) > len(rank0), "rank 1 payload must exceed rank 0 to reproduce the old truncation bug"

    max_len = max(len(rank0), len(rank1), len(rank2))
    padded = []
    sizes = []
    for raw in (rank0, rank1, rank2):
        t = torch.tensor(list(raw), dtype=torch.uint8)
        if len(t) < max_len:
            t = torch.cat([t, torch.zeros(max_len - len(t), dtype=torch.uint8)])
        padded.append(t)
        sizes.append(torch.tensor(len(raw), dtype=torch.long))

    rows = mod.deserialize_gathered_results(padded, sizes)
    assert [r["token"] for r in rows] == ["a", "b_longer_token_name", "c_another_scene"]
    assert mod.run_pdm_score([]) == pickle.dumps([])


def test_initialize_rejects_lora_checkpoint_mismatch_and_loads_matching_lora(tmp_path):
    torch = pytest.importorskip("torch")
    from recogdrive.adapters.navsim.agent import ReCogDriveAgent

    class FakeAgent(torch.nn.Module):
        def __init__(self, with_lora: bool, rank: int = 4):
            super().__init__()
            self.action_head = torch.nn.Linear(3, 2)
            self.backbone = torch.nn.Module()
            if with_lora:
                self.backbone.lora_A = torch.nn.Parameter(torch.zeros(rank, 3))
                self.backbone.lora_B = torch.nn.Parameter(torch.zeros(2, rank))
            self.checkpoint_path = None

    ckpt = tmp_path / "lora.ckpt"
    state = {
        "action_head.weight": torch.ones(2, 3),
        "action_head.bias": torch.zeros(2),
        "backbone.lora_A": torch.full((4, 3), 2.0),
        "backbone.lora_B": torch.full((2, 4), 3.0),
    }
    torch.save({"state_dict": state}, ckpt)

    # 1. Agent with lora_rank=0 must reject a LoRA checkpoint rather than silently dropping LoRA weights.
    no_lora = FakeAgent(with_lora=False)
    no_lora.checkpoint_path = str(ckpt)
    with pytest.raises(ValueError, match="LoRA weights that do not match"):
        ReCogDriveAgent.initialize(no_lora)

    # 2. Agent with wrong LoRA rank must reject shape mismatch.
    wrong_rank = FakeAgent(with_lora=True, rank=8)
    wrong_rank.checkpoint_path = str(ckpt)
    with pytest.raises(ValueError, match="LoRA weights that do not match"):
        ReCogDriveAgent.initialize(wrong_rank)

    # 3. Agent with extra/missing LoRA target (even when frozen) must reject mismatch.
    extra_lora = FakeAgent(with_lora=True, rank=4)
    extra_lora.backbone.lora_extra = torch.nn.Parameter(torch.zeros(4, 3), requires_grad=False)
    extra_lora.checkpoint_path = str(ckpt)
    with pytest.raises(ValueError, match="LoRA weights that do not match"):
        ReCogDriveAgent.initialize(extra_lora)

    # 4. Matching LoRA agent loads all tensors cleanly.
    good = FakeAgent(with_lora=True, rank=4)
    good.checkpoint_path = str(ckpt)
    ReCogDriveAgent.initialize(good)
    torch.testing.assert_close(good.backbone.lora_A, state["backbone.lora_A"])
    torch.testing.assert_close(good.backbone.lora_B, state["backbone.lora_B"])

    # 5. Non-LoRA planner checkpoint can still initialize a LoRA agent (e.g. starting LoRA from IL planner ckpt).
    planner_only = tmp_path / "planner_only.ckpt"
    torch.save({"state_dict": {"action_head.weight": state["action_head.weight"], "action_head.bias": state["action_head.bias"]}}, planner_only)
    fresh_lora = FakeAgent(with_lora=True, rank=4)
    fresh_lora.checkpoint_path = str(planner_only)
    ReCogDriveAgent.initialize(fresh_lora)
    torch.testing.assert_close(fresh_lora.action_head.weight, state["action_head.weight"])


def test_hidden_state_cache_rejects_multiview():
    pytest.importorskip("torch")
    pytest.importorskip("nuplan")
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from recogdrive.adapters.navsim.agent import ReCogDriveAgent
    from recogdrive.adapters.navsim.features import ReCogDriveFeatureBuilder

    with pytest.raises(ValueError, match="cam_type='single'"):
        ReCogDriveAgent(
            TrajectorySampling(time_horizon=4, interval_length=0.5),
            cam_type="multi",
            cache_hidden_state=True,
            vlm_hidden_size=1536,
        )
    with pytest.raises(ValueError, match="single-view"):
        ReCogDriveFeatureBuilder(cache_hidden_state=True, multi_view=True, cache_mode=False)


def test_navsim20_evaluator_command_defaults_worker_sequential_but_preserves_override(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from recogdrive.eval.navsim import NavsimEvaluator

    devkit = tmp_path / "navsim2.0"
    monkeypatch.setattr("recogdrive.eval.navsim.devkit_root", lambda: devkit)
    cfg = OmegaConf.create({"agent": {"vlm_type": "internvl", "cache_hidden_state": False}})
    ckpt = tmp_path / "last.ckpt"
    torch.save({"state_dict": {}, "vlm_export": False}, ckpt)

    ev_default = NavsimEvaluator(cfg, OmegaConf.create({"split": "navtest"}), tmp_path / "o1")
    cmd_default = ev_default.command(ckpt, tmp_path / "o1", "final")
    assert "worker=sequential" in cmd_default

    ev_override = NavsimEvaluator(
        cfg, OmegaConf.create({"split": "navtest", "overrides": ["worker=single_machine_thread_pool"]}), tmp_path / "o2"
    )
    cmd_override = ev_override.command(ckpt, tmp_path / "o2", "final")
    assert "worker=sequential" not in cmd_override
    assert "worker=single_machine_thread_pool" in cmd_override

    replay_cmd = ev_default.replay_command(tmp_path / "traj.pkl", tmp_path / "o1", "ep1")
    assert "worker=sequential" not in replay_cmd
    assert ev_default.child_env()["TORCH_COMPILE_DISABLE"] == "1"


def test_navsim11_torchrun_scripts_do_not_instantiate_unused_ray_workers():
    for name in (
        "run_dataset_caching_multi_node.py",
        "run_pdm_score_recogdrive.py",
        "run_pdm_score_internvl.py",
        "run_pdm_score_qwen.py",
    ):
        src = (ROOT / "navsim1.1/navsim/planning/script" / name).read_text(encoding="utf-8")
        assert "build_worker(cfg)" not in src, f"unused Ray worker found in {name}"
        assert "instantiate(cfg.worker)" not in src, f"unused Ray worker found in {name}"
        assert "dist.barrier()" in src and "dist.destroy_process_group()" in src


def test_navsim20_one_stage_aggregator_handles_empty_adjacent_mapping():
    pytest.importorskip("pandas")
    import importlib.util
    import pandas as pd

    script_path = ROOT / "navsim2.0/navsim/planning/script/run_pdm_score_one_stage.py"
    spec = importlib.util.spec_from_file_location("_test_run_pdm_score_one_stage", script_path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError as exc:
        pytest.skip(f"navsim2.0 dependencies unavailable: {exc}")

    df = pd.DataFrame([{"token": "t0", "score": 0.5, "ego_simulated_states": [None]}])
    out = mod.create_scene_aggregators({}, df, proposal_sampling=None)
    assert list(out["token"]) == ["t0"]
    assert "two_frame_extended_comfort" in out.columns
    assert "ego_simulated_states" not in out.columns
