import os
from pathlib import Path
import shutil
import subprocess

import pytest
from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parents[1]


def launch(tmp_path, tree, exp, **settings):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("experiment launcher checks require bash")
    capture = tmp_path / "argv"
    runner = tmp_path / "torchrun"
    runner.write_bytes(b'#!/usr/bin/env bash\nprintf "%s\\0" "$@" > "$RECOGDRIVE_CAPTURE"\n')
    runner.chmod(0o755)
    env = os.environ.copy()
    for key in ("SAMPLING_METHOD", "MODEL_FAMILY", "NAVSIM_DEVKIT_ROOT", "WAYMOE2E", "TRAIN_STAGE",
                "CACHE_HIDDEN_STATE", "DATASET", "EXPERIMENT_NAME", "MAX_EPOCHS", "EMA_DECAY"):
        env.pop(key, None)
    env.update(PATH=str(tmp_path) + os.pathsep + env["PATH"], RECOGDRIVE_CAPTURE=str(capture), EXP=str(exp),
               NAVSIM_TREE=tree, GPUS="1", GPUS_PER_NODE="1", TRAIN_TEST_SPLIT="mini", VLM_PATH="/weights/vlm",
               CACHE_PATH="/cache/images", NAVSIM_EXP_ROOT=str(tmp_path / "exp"), LOG_FILE=str(tmp_path / "train.log"),
               PHYSICALAI_ROOT="/cache/physicalai")
    env.update(settings)
    result = subprocess.run([bash, str(ROOT / "scripts/train/run_recogdrive_experiment.sh")],
                            cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)
    if result.returncode:
        return result, None
    args = capture.read_bytes().decode().split("\0")[:-1]
    index = next(i for i, value in enumerate(args) if value.endswith(".py"))
    previous = os.environ.get("NAVSIM_EXP_ROOT")
    os.environ["NAVSIM_EXP_ROOT"] = env["NAVSIM_EXP_ROOT"]
    try:
        with initialize_config_dir(config_dir=str(ROOT / f"navsim{tree}/navsim/planning/script/config/training"),
                                   version_base=None):
            cfg = compose(config_name="default_training", overrides=args[index + 1:])
    finally:
        if previous is None:
            os.environ.pop("NAVSIM_EXP_ROOT", None)
        else:
            os.environ["NAVSIM_EXP_ROOT"] = previous
    return result, cfg


@pytest.mark.parametrize("tree", ["1.1", "2.0"])
@pytest.mark.parametrize("exp", [1, 2, 3, 4, 5])
def test_experiment_recipes_compose_real_training_arguments(tmp_path, tree, exp):
    options = {"SAMPLING_METHOD": "flow"} if exp >= 3 else {}
    result, cfg = launch(tmp_path, tree, exp, **options)
    assert result.returncode == 0, result.stderr
    assert cfg.agent.cache_hidden_state is False
    assert cfg.agent.train_backbone is False
    assert cfg.agent.optimizer_type == "muon" and cfg.train.ema_decay == 0.999
    assert cfg.agent.training_target == "waypoint"
    assert cfg.agent.sampling_method == ("ddim" if exp == 1 else "flow")
    assert cfg.agent.lora_rank == (0 if exp <= 2 else 128)
    assert cfg.trainer.params.max_epochs == (100 if exp <= 2 else 30)
    assert cfg.agent.lr_schedule == ("main" if exp <= 2 else "step")
    assert cfg.agent.cam_type == ("single" if exp <= 3 else "multi")
    assert cfg.agent.vlm_type == ("qwen" if exp == 5 else "internvl")
    assert cfg.agent.front_num_patches == (3 if exp == 4 else None)
    assert cfg.agent.side_num_patches == (1 if exp == 4 else None)


@pytest.mark.parametrize("dataset", ["waymoe2e", "physicalai"])
def test_exp5_dataset_recipes_keep_five_second_horizon(tmp_path, dataset):
    result, cfg = launch(tmp_path, "1.1", 5, SAMPLING_METHOD="ddim", DATASET=dataset)
    assert result.returncode == 0, result.stderr
    assert cfg.agent.trajectory_sampling.time_horizon == 5
    assert cfg.agent.vlm_type == "qwen" and cfg.agent.cam_type == "multi"
    assert cfg.agent.cache_hidden_state is False and cfg.agent.grpo is False
    assert cfg.waymoe2e if dataset == "waymoe2e" else cfg.data_loader == "physicalai"


@pytest.mark.parametrize("exp,tree,family,front", [(4, "1.1", "internvl", 3), (5, "2.0", "qwen", None)])
def test_rl_recipe_retains_inputs_and_matching_checkpoint(tmp_path, exp, tree, family, front):
    checkpoint = f"/checkpoints/exp{exp}.ckpt"
    result, cfg = launch(tmp_path, tree, exp, SAMPLING_METHOD="ddim", TRAIN_STAGE="rl",
                         CHECKPOINT=checkpoint, METRIC_CACHE_PATH="/cache/pdm_train")
    assert result.returncode == 0, result.stderr
    assert cfg.agent.grpo and cfg.agent.grpo_objective == "main"
    assert cfg.agent.checkpoint_path == cfg.agent.reference_policy_checkpoint == checkpoint
    assert cfg.agent.vlm_type == family and cfg.agent.cam_type == "multi"
    assert cfg.agent.front_num_patches == front and cfg.agent.side_num_patches == (1 if exp == 4 else None)
    assert cfg.agent.lora_rank == 128
    assert cfg.agent.lr_schedule == "main"
    assert cfg.dataloader.params.batch_size == 1
    expected_ac = ["Qwen2DecoderLayer"] if exp == 4 else ["Qwen3VLTextDecoderLayer"]
    assert list(cfg.train.activation_checkpointing) == expected_ac
    assert cfg.train.compile is False
    assert cfg.train.ema_decay == 0.999 and cfg.trainer.params.max_epochs == 10


@pytest.mark.parametrize("exp,settings,message", [
    (3, {}, "require SAMPLING_METHOD"),
    (1, {"SAMPLING_METHOD": "flow"}, "requires SAMPLING_METHOD=ddim"),
    (2, {"DATASET": "waymoe2e"}, "use EXP=5"),
    (5, {"SAMPLING_METHOD": "ddim", "DATASET": "physicalai", "TRAIN_STAGE": "rl",
         "CHECKPOINT": "/checkpoint"}, "supports IL only"),
])
def test_invalid_or_unselected_recipes_fail_before_training(tmp_path, exp, settings, message):
    result, cfg = launch(tmp_path, "1.1", exp, **settings)
    assert result.returncode != 0 and cfg is None
    assert message in result.stderr
