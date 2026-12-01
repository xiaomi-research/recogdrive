import json
import pickle
from pathlib import Path

import navsim
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from recogdrive.cache_io import dump_feature_target_to_pickle
from recogdrive.infer import visualize
from recogdrive.navsim_preflight import check_navsim, run_preflight


@pytest.fixture
def run(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    sensors = tmp_path / "images"
    sensors.mkdir()
    Image.new("RGB", (32, 16)).save(sensors / "first.jpg")
    first = {"token": "first", "log_name": "kept", "cams": {"CAM_F0": {"data_path": "first.jpg"}}}
    second = {"token": "second", "log_name": "kept", "cams": {"CAM_F0": {"data_path": "second.jpg"}}}
    (logs / "kept.pkl").write_bytes(pickle.dumps([first, second]))
    (logs / "outside.pkl").write_bytes(pickle.dumps([]))
    checkpoint = tmp_path / "weights" / "last.ckpt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"path check fixture")
    cfg = OmegaConf.create({
        "agent": {"_target_": "recogdrive.adapters.navsim.ReCogDriveAgent", "cache_hidden_state": False,
                  "cam_type": "single", "vlm_type": "internvl", "vlm_size": "small", "dit_type": "small"},
        "navsim_log_path": str(logs), "sensor_blobs_path": str(sensors),
        "train_test_split": {"scene_filter": {"_target_": "navsim.common.dataclasses.SceneFilter",
                             "num_history_frames": 1, "num_future_frames": 0, "has_route": False,
                             "log_names": ["kept", "missing_log"], "tokens": ["first", "second"]}},
        "train_logs": ["kept", "missing_log"], "val_logs": ["outside"],
        "cache_path": str(tmp_path / "cache"), "use_cache_without_dataset": False, "force_cache_computation": False,
        "metric_cache_path": str(tmp_path / "metric"),
    })
    return cfg, checkpoint


def test_single_scene_selection_and_visualization(run, tmp_path, capsys):
    cfg, checkpoint = run
    cfg.train_test_split.scene_filter.tokens = ["first"]
    run_preflight(cfg, ["test"], checkpoint)
    summary = json.loads(capsys.readouterr().out)[0]
    assert summary["raw_scenes"] == 1
    assert summary["logs"] == {"selected": 1, "outside_filter": 1, "missing": ["missing_log"]}
    assert summary["unavailable_requested_tokens"] == []
    assert summary["missing_camera_files"] == {}

    latest = str(Path(cfg.sensor_blobs_path) / "first.jpg")
    dataset = [({"history_trajectory": [[-2, 0, 0], [0, 0, 0]], "camera_paths": [("front", latest)]}, {}, "first")]
    output = tmp_path / "vis"
    visualize(dataset, {"first": [[1, 0, 0], [2, 0, 0]]}, output, count=1)
    with Image.open(output / "first.png") as rendered:
        assert rendered.width > rendered.height  # photo and plot
    assert sorted(path.name for path in output.iterdir()) == ["first.png"]


def test_missing_raw_token_and_camera_fail_preflight(run, capsys):
    cfg, checkpoint = run
    cfg.train_test_split.scene_filter.tokens.append("absent")
    with pytest.raises(ValueError, match="preflight found"):
        run_preflight(cfg, ["test"], checkpoint)
    summary = json.loads(capsys.readouterr().out)[0]
    assert summary["unavailable_requested_tokens"] == ["absent"]
    assert summary["missing_camera_files"] == {"second": ["front"]}


def test_legacy_hidden_cache_reports_missing_pair_and_wrong_width(run):
    cfg, _ = run
    cfg.use_cache_without_dataset = True
    cfg.agent.cache_hidden_state = True
    sample = Path(cfg.cache_path) / "kept/first"
    sample.mkdir(parents=True)
    dump_feature_target_to_pickle(sample / "internvl_feature.gz", {"last_hidden_state": torch.zeros(2, 3584)})
    dump_feature_target_to_pickle(sample / "trajectory_target.gz", {"trajectory": torch.zeros(8, 3)})
    incomplete = sample.parent / "second"
    incomplete.mkdir()
    dump_feature_target_to_pickle(incomplete / "internvl_feature.gz", {})

    summary = check_navsim(cfg, "train")
    assert summary["cached_scenes"] == 1
    assert summary["missing_cached_tokens"] == ["second"]
    assert summary["cache_hidden_width"] == 3584
    assert any("cache hidden width" in error and "1536" in error for error in summary["errors"])
    assert any("cache recipe unavailable" in warning for warning in summary["warnings"])

    cfg.agent.vlm_size = "large"
    assert check_navsim(cfg, "train")["errors"] == []
    (sample / "internvl_feature.gz").write_bytes(b"truncated")
    assert any("Cannot read cache sample" in error for error in check_navsim(cfg, "train")["errors"])


def test_saved_feature_and_checkpoint_recipes_detect_model_and_camera_mismatch(run):
    cfg, checkpoint = run
    cfg.use_cache_without_dataset = True
    cfg.agent.cache_hidden_state = True
    cache = Path(cfg.cache_path) / "kept/first"
    cache.mkdir(parents=True)
    dump_feature_target_to_pickle(cache / "internvl_feature.gz", {"last_hidden_state": torch.zeros(2, 1536)})
    dump_feature_target_to_pickle(cache / "trajectory_target.gz", {"trajectory": torch.zeros(8, 3)})
    cache_recipe = cache.parents[1] / "metadata/hydra/config.yaml"
    cache_recipe.parent.mkdir(parents=True)
    OmegaConf.save(OmegaConf.merge(cfg, {"agent": {"vlm_type": "qwen"}}), cache_recipe)
    checkpoint_recipe = checkpoint.parent / "code/hydra/config.yaml"
    checkpoint_recipe.parent.mkdir(parents=True)
    OmegaConf.save(OmegaConf.merge(cfg, {"agent": {"vlm_size": "large", "cam_type": "multi"}}), checkpoint_recipe)

    summary = check_navsim(cfg, "train", checkpoint)
    assert summary["cache_recipe"] == str(cache_recipe)
    assert summary["checkpoint_recipe"] == str(checkpoint_recipe)
    assert any("cache vlm_type" in error for error in summary["errors"])
    assert any("checkpoint vlm_size" in error for error in summary["errors"])
    assert any("checkpoint cameras" in error for error in summary["errors"])


def test_image_path_cache_checks_requested_views_without_requiring_same_vlm(run):
    cfg, _ = run
    cfg.train_test_split.scene_filter.tokens = ["first"]
    sample = Path(cfg.cache_path) / "kept/first"
    sample.mkdir(parents=True)
    image = str(Path(cfg.sensor_blobs_path) / "first.jpg")
    dump_feature_target_to_pickle(sample / "internvl_feature.gz", {"camera_paths": [("front", image)]})
    dump_feature_target_to_pickle(sample / "trajectory_target.gz", {"trajectory": torch.zeros(8, 3)})
    recipe = sample.parents[1] / "metadata/hydra/config.yaml"
    recipe.parent.mkdir(parents=True)
    OmegaConf.save(OmegaConf.merge(cfg, {"agent": {"vlm_type": "qwen"}}), recipe)

    assert check_navsim(cfg, "train")["errors"] == []
    cfg.agent = OmegaConf.merge(cfg.agent, {"cam_type": "multi", "cameras": ["front", "front_left"]})
    errors = check_navsim(cfg, "train")["errors"]
    assert any("missing camera files" in error and "front_left" in error for error in errors)


def test_scoring_checks_missing_metric_cache_file_and_warns_against_feature_cache(run):
    cfg, checkpoint = run
    cfg.train_test_split.scene_filter.tokens = ["first"]
    metric = Path(cfg.metric_cache_path)
    metadata = metric / "metadata"
    metadata.mkdir(parents=True)
    entry = metric / "first/metric_cache.pkl"
    (metadata / "index.csv").write_text(f"file_name\n{entry.as_posix()}\n")

    summary = check_navsim(cfg, "test", checkpoint, scoring=True)
    assert summary["scorable_scenes"] == 0
    assert summary["missing_metric_cache_tokens"] == ["first"]
    assert summary["errors"]
    entry.parent.mkdir()
    entry.write_bytes(b"metric fixture")
    assert check_navsim(cfg, "test", checkpoint, scoring=True)["errors"] == []

    cfg.agent.cache_hidden_state = True
    cfg.use_cache_without_dataset = True
    errors = check_navsim(cfg, "test", checkpoint, scoring=True)["errors"]
    assert any("reads raw images" in error for error in errors)
    assert any("does not use a feature cache" in error for error in errors)


@pytest.mark.parametrize("group, recipe", [("training", "default_training"), ("pdm_scoring", "default_run_pdm_score")])
def test_hydra_preflight_mode_keeps_existing_run_metadata(group, recipe):
    config = Path(navsim.__file__).resolve().parent / "planning/script/config" / group
    args = ["agent=recogdrive_agent", "train_test_split=navtest"]
    with initialize_config_dir(config_dir=str(config), version_base=None):
        clean = compose(config_name=recipe, overrides=args)
        check = compose(config_name=recipe, overrides=[*args, "+preflight=check"], return_hydra_config=True)
    assert OmegaConf.select(clean, "preflight.enabled") is None
    assert check.preflight.enabled
    assert check.hydra.run.dir == "."
    assert check.hydra.output_subdir is None
    assert check.hydra.runtime.choices["hydra/job_logging"] == "stdout"
