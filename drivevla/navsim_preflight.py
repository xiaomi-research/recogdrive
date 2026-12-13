"""Read-only input checks for the built-in ReCogDrive NAVSIM recipes."""

import json
import os
import pickle
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from yaml import YAMLError


_MODEL_FIELDS = ("vlm_type", "vlm_size", "vlm_hidden_size")
_PLANNER_FIELDS = ("dit_type", "lora_rank", "training_target", "trajectory_sampling.time_horizon",
                   "trajectory_sampling.interval_length")


def _views(agent, default_views):
    if OmegaConf.select(agent, "cam_type", default="single") == "multi":
        return list(OmegaConf.select(agent, "cameras") or default_views)
    return ["front"]


def _saved(agent, field):
    return OmegaConf.select(agent, field, throw_on_resolution_failure=False)


def _read_recipe(path, label, report, *, explicit=False):
    if not path.is_file():
        report["errors" if explicit else "warnings"].append(
            f"{label} recipe unavailable at {path}; its model and camera settings are unknown")
        return None
    try:
        agent = OmegaConf.select(OmegaConf.load(path), "agent")
        if not OmegaConf.is_dict(agent):
            raise ValueError("expected an agent section")
    except (OSError, ValueError, OmegaConfBaseException, YAMLError) as exc:
        report["errors"].append(f"Invalid {label} recipe {path}: {exc}")
        return None
    report[f"{label}_recipe"] = str(path)
    return agent


def _compare_fields(agent, saved, fields, label, report):
    for field in fields:
        expected = OmegaConf.select(agent, field)
        actual = _saved(saved, field)
        if expected is not None and actual is not None and expected != actual:
            report["errors"].append(f"{label} {field}: saved {actual!r}, requested {expected!r}")


def _checkpoint_check(cfg, checkpoint, views, default_views, report):
    if not checkpoint:
        return
    path = Path(checkpoint)
    if not path.is_file() or path.stat().st_size == 0:
        report["errors"].append(f"Missing or empty checkpoint: {path}")
        return
    override = OmegaConf.select(cfg, "preflight.checkpoint_config")
    if override:
        recipe = Path(override)
    else:
        from drivevla.config.replay import discover_run_config

        try:
            recipe = discover_run_config(path)
        except FileNotFoundError:
            recipe = path.parent / "code/hydra/config.yaml"
    saved = _read_recipe(recipe, "checkpoint", report, explicit=bool(override))
    if saved is not None:
        _compare_fields(cfg.agent, saved, _MODEL_FIELDS + _PLANNER_FIELDS, "checkpoint", report)
        saved_mode = _saved(saved, "cam_type")
        if saved_mode is None:
            report["warnings"].append("checkpoint recipe does not record cam_type")
        else:
            saved_views = _views(saved, default_views)
            if saved_mode != cfg.agent.cam_type or saved_views != views:
                report["errors"].append(f"checkpoint cameras: saved {saved_mode} {saved_views}, "
                                        f"requested {cfg.agent.cam_type} {views}")


def _expected_cache_width(agent):
    width = agent.get("vlm_hidden_size")
    if width is None and agent.vlm_type.lower() == "internvl":
        # Match the built-in diffusion planner's default sizes when the recipe omits the width.
        return 3584 if agent.vlm_size == "large" else 1536
    if width is None and agent.get("vlm_path"):
        from drivevla.models.recogdrive.backbone import hidden_size_from_vlm_config

        config = Path(agent.vlm_path) / "config.json"
        if config.is_file():
            return hidden_size_from_vlm_config(OmegaConf.load(config))
    return width


def _cache_check(cfg, paths, views, default_views, report):
    from navsim.planning.training.dataset import load_feature_target_from_pickle
    from drivevla.adapters.navsim.agent import camera_views

    hidden = bool(cfg.agent.cache_hidden_state)
    override = OmegaConf.select(cfg, "preflight.cache_config")
    recipe = Path(override) if override else Path(cfg.cache_path) / "metadata/hydra/config.yaml"
    saved = _read_recipe(recipe, "cache", report, explicit=bool(override))
    if saved is not None:
        saved_hidden = _saved(saved, "cache_hidden_state")
        if saved_hidden is not None and saved_hidden != hidden:
            report["errors"].append(f"cache mode: saved cache_hidden_state={saved_hidden}, requested {hidden}")
        # The hidden-state cache builder encodes the front image even when cam_type=multi is set.
        if saved_hidden or _saved(saved, "cam_type") is not None:
            saved_views = ["front"] if saved_hidden else _views(saved, default_views)
            if set(views).difference(saved_views):
                report["errors"].append(f"cache cameras: saved {saved_views}, requested {views}")
        if hidden:
            _compare_fields(cfg.agent, saved, _MODEL_FIELDS, "cache", report)
            active = OmegaConf.select(cfg, "agent.vlm_path")
            original = _saved(saved, "vlm_path")
            if active and original and active != original:
                report["warnings"].append(f"cache VLM path differs: saved {original!r}, requested {active!r}")

    # shortcut: Inspect one payload for mode and shape, scan every payload when auditing mixed cache builds.
    if not paths:
        return
    token = min(paths)
    sample = paths[token] / "internvl_feature.gz"
    report["inspected_cache_token"] = token
    try:
        features = load_feature_target_from_pickle(sample)
        if not isinstance(features, dict):
            raise ValueError("expected a feature dictionary")
    except (OSError, EOFError, ValueError, TypeError, RuntimeError, pickle.UnpicklingError) as exc:
        report["errors"].append(f"Cannot read cache sample {sample}: {exc}")
        return
    is_hidden = "last_hidden_state" in features
    if is_hidden != hidden:
        report["errors"].append(f"cache sample {token} has cache_hidden_state={is_hidden}, requested {hidden}")
    elif hidden:
        shape = getattr(features["last_hidden_state"], "shape", ())
        if len(shape) != 2 or not all(shape):
            report["errors"].append(f"cache sample {token} has an invalid last_hidden_state shape {shape}")
            return
        width = int(shape[-1])
        report["cache_hidden_width"] = width
        try:
            expected = _expected_cache_width(cfg.agent)
            if expected is None:
                report["warnings"].append("Planner hidden width is unknown; set agent.vlm_hidden_size to compare it")
            elif width != int(expected):
                report["errors"].append(f"cache hidden width: sample {width}, requested {expected}")
        except (OSError, TypeError, ValueError, YAMLError, OmegaConfBaseException) as exc:
            report["errors"].append(f"Cannot determine the planner hidden width: {exc}")
        if cfg.agent.cam_type != "single":
            report["errors"].append("The NAVSIM hidden-state cache uses the single front camera prompt")
    else:
        try:
            images = dict(camera_views(features))
            missing = [view for view in views if not images.get(view) or not Path(images[view]).is_file()]
        except (TypeError, ValueError, RuntimeError) as exc:
            report["errors"].append(f"Invalid camera paths in cache sample {token}: {exc}")
            return
        if missing:
            report["errors"].append(f"cache sample {token} missing camera files for {missing}")


def _raw_camera_gaps(loader, scene_filter, sensor_root, views, camera_names):
    gaps = {}
    for token, frames in loader.scene_frames_dicts.items():
        raw = frames[scene_filter.num_history_frames - 1].get("cams", {})
        paths = {name.lower(): data.get("data_path") for name, data in raw.items()}
        missing = [view for view in views
                   if not paths.get(camera_names.get(view))
                   or not (sensor_root / paths[camera_names[view]]).is_file()]
        if missing:
            gaps[token] = missing
    return gaps


def _metric_cache_check(path, tokens, report):
    from navsim.common.dataloader import MetricCacheLoader
    from navsim.planning.training.dataset import is_nonzero_file

    if not path:
        report["errors"].append("Set metric_cache_path for NAVSIM scoring")
        return
    try:
        paths = MetricCacheLoader(Path(path)).metric_cache_paths
    except (OSError, IndexError, ValueError) as exc:
        report["errors"].append(f"Cannot read NAVSIM metric cache {path}: {exc}")
        return
    missing = sorted(token for token in tokens if token not in paths or not is_nonzero_file(Path(paths[token])))
    report["scorable_scenes"] = len(tokens) - len(missing)
    report["missing_metric_cache_tokens"] = missing
    if missing:
        report["errors"].append("Some selected scenes are missing metric-cache files")


def check_navsim(cfg, split, checkpoint=None, *, scoring=False):
    """Inventory the selected inputs and compare the available saved recipes without loading model weights."""
    from navsim.common.dataclasses import SensorConfig
    from drivevla.adapters.navsim.features import NAVSIM_VIEWS
    from drivevla.data.navsim import scene_filter_for_split, scene_loader

    report = {"split": split, "errors": [], "warnings": []}
    cache_only = split != "test" and bool(cfg.get("use_cache_without_dataset", False))
    reuse_cache = split != "test" and cfg.get("cache_path") and not cfg.force_cache_computation
    views = _views(cfg.agent, NAVSIM_VIEWS)
    report["requested_views"] = views
    if split == "test" and cfg.agent.cache_hidden_state:
        report["errors"].append("This entry reads raw images. Set agent.cache_hidden_state=false")
    if scoring and cfg.get("use_cache_without_dataset"):
        report["errors"].append("This scorer does not use a feature cache. Set use_cache_without_dataset=false")
    if (scoring or split == "test") and not checkpoint:
        report["errors"].append("Set the checkpoint path for inference or scoring")
    if cache_only and cfg.force_cache_computation:
        report["errors"].append("Set force_cache_computation=false to use an existing cache")

    scene_filter = scene_filter_for_split(cfg, split)
    log_path = Path(cfg.navsim_log_path)
    present_logs = {p.stem for p in log_path.glob("*.pkl") if p.is_file()}
    requested_logs = present_logs if scene_filter.log_names is None else set(scene_filter.log_names)
    report["logs"] = {"selected": len(present_logs & requested_logs), "outside_filter": len(present_logs - requested_logs),
                      "missing": sorted(requested_logs - present_logs)}
    if report["logs"]["missing"]:
        report["warnings"].append("Some logs named in the scene filter are absent")

    sensor_root = Path(cfg.get("sensor_blobs_path") or cfg.original_sensor_path)
    selected_tokens = None
    if log_path.is_dir():
        no_sensors = SimpleNamespace(get_sensor_config=SensorConfig.build_no_sensors)
        loader = scene_loader(cfg, no_sensors, scene_filter)
        selected_tokens = set(loader.tokens)
        report["raw_scenes"] = len(selected_tokens)
        if split == "test" and scene_filter.tokens is not None and scene_filter.max_scenes is None:
            missing = sorted(set(scene_filter.tokens) - selected_tokens)
            report["unavailable_requested_tokens"] = missing
            if missing:
                report["errors"].append("Some requested scene tokens did not match the installed logs and filter")
        if not (cache_only or reuse_cache):
            report["missing_camera_files"] = _raw_camera_gaps(loader, scene_filter, sensor_root, views, NAVSIM_VIEWS)
            if report["missing_camera_files"]:
                report["errors"].append("Selected raw scenes are missing requested camera files")
            if len(loader.scene_frames_dicts) < len(selected_tokens):
                report["warnings"].append("Camera checks cover original scenes only")
    else:
        report["warnings" if cache_only else "errors"].append(
            f"NAVSIM log path not available: {log_path}; scene coverage is unknown")

    if cache_only or reuse_cache:
        from navsim.planning.training.dataset import load_valid_cache_paths

        if not cfg.cache_path or not Path(cfg.cache_path).is_dir():
            report["errors"].append(f"Missing cache directory: {cfg.cache_path}")
        else:
            feature = SimpleNamespace(get_unique_name=lambda: "internvl_feature")
            target = SimpleNamespace(get_unique_name=lambda: "trajectory_target")
            log_names = (cfg.train_logs if split == "train" else cfg.val_logs) if cache_only else None
            paths = load_valid_cache_paths(Path(cfg.cache_path), [feature], [target], log_names)
            if cache_only and log_names is not None:
                report["missing_cache_logs"] = sorted(set(log_names) - {path.parent.name for path in paths.values()})
                if report["missing_cache_logs"] and selected_tokens is None:
                    report["warnings"].append("Some split logs have no complete cached scenes")
            if not cache_only and selected_tokens is not None:
                paths = {token: path for token, path in paths.items() if token in selected_tokens}
            report["cached_scenes"] = len(paths)
            if selected_tokens is not None:
                report["missing_cached_tokens"] = sorted(selected_tokens - paths.keys())
                if report["missing_cached_tokens"]:
                    report["warnings" if cache_only else "errors"].append("Some selected scenes are absent from the cache")
            if not paths:
                report["errors"].append(f"No complete feature/target pairs for the {split} cache")
            _cache_check(cfg, paths, views, NAVSIM_VIEWS, report)
    if not cache_only and not selected_tokens:
        report["errors"].append("No NAVSIM scenes matched the current split and scene filter")

    if scoring:
        _metric_cache_check(cfg.metric_cache_path, selected_tokens or set(), report)
    _checkpoint_check(cfg, checkpoint, views, NAVSIM_VIEWS, report)
    return report


def run_preflight(cfg, splits, checkpoint=None, *, loader=None, scoring=False):
    from drivevla.data import loader_name

    # Existing launchers may start several ranks. The check needs no process group or model allocation.
    if int(os.environ.get("RANK", "0")) != 0:
        return
    if (loader or loader_name(cfg)) != "navsim" or not str(cfg.agent._target_).endswith(".ReCogDriveAgent"):
        raise ValueError("This preflight checks the built-in NAVSIM ReCogDrive agent and loader")
    reports = [check_navsim(cfg, split, checkpoint, scoring=scoring) for split in splits]
    print(json.dumps(reports, indent=2, ensure_ascii=False), flush=True)
    if any(report["errors"] for report in reports):
        raise ValueError("NAVSIM preflight found incompatible or unavailable inputs. See the report above.")
