"""Fail-fast cross-dataset contract verification for ReCogDrive training and evaluation.

All checks inspect configuration, paths, saved manifests, and checkpoint-adjacent configs only—
never loading model weights—so misconfigurations fail in milliseconds rather than mid-run.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from omegaconf import DictConfig, OmegaConf

from drivevla.cache_io import verify_cache_signature
from drivevla.config.replay import discover_run_config

logger = logging.getLogger("drivevla.contract")

_CHECKPOINT_COMPARE_FIELDS = (
    "vlm_type",
    "vlm_size",
    "vlm_hidden_size",
    "dit_type",
    "training_target",
    "trajectory_sampling.time_horizon",
)

_EVAL_ONLY_SPLIT_NAMES = frozenset({"val", "valid", "validation", "test", "testing", "eval", "evaluation"})


class ContractViolationError(ValueError):
    """Raised when a training or evaluation run violates a static input/policy/benchmark contract."""


def _select(cfg: Any, path: str, default: Any = None) -> Any:
    return OmegaConf.select(cfg, path, default=default, throw_on_resolution_failure=False)


def _horizon_s(agent_cfg: Any) -> Optional[float]:
    horizon = _select(agent_cfg, "trajectory_sampling.time_horizon")
    if horizon is not None:
        return float(horizon)
    num_poses = _select(agent_cfg, "trajectory_sampling.num_poses")
    interval = _select(agent_cfg, "trajectory_sampling.interval_length")
    if num_poses is not None and interval is not None:
        return float(num_poses) * float(interval)
    return None


def _active_loaders(cfg: DictConfig) -> List[str]:
    loader = _select(cfg, "data_loader")
    if loader == "mixture":
        entries = _select(cfg, "mixture") or []
        names = [str(item.get("loader")) for item in entries if isinstance(item, (dict, DictConfig)) and item.get("loader")]
        return names or ["mixture"]
    if loader:
        return [str(loader)]
    if bool(_select(cfg, "waymoe2e", False)):
        return ["waymoe2e"]
    return ["navsim"]


def _requested_views(agent_cfg: Any) -> Optional[List[str]]:
    cam_type = str(_select(agent_cfg, "cam_type", "single") or "single")
    if cam_type != "multi":
        return ["front"]
    cameras = _select(agent_cfg, "cameras")
    if cameras:
        return [str(v) for v in cameras]
    return None


def _check_action_norm(agent_cfg: Any, horizon_s: Optional[float], errors: List[str], warnings: List[str]) -> None:
    lo = _select(agent_cfg, "action_norm_min")
    hi = _select(agent_cfg, "action_norm_max")
    if (lo is None) != (hi is None):
        errors.append("agent.action_norm_min and agent.action_norm_max must either both be null or both be 3-element lists")
        return
    if lo is not None and hi is not None:
        lo_list = list(lo)
        hi_list = list(hi)
        if len(lo_list) != 3 or len(hi_list) != 3:
            errors.append(f"action_norm_min/max must have length 3 (x, y, heading), got {len(lo_list)} and {len(hi_list)}")
            return
        for idx, (a, b) in enumerate(zip(lo_list, hi_list)):
            if float(a) >= float(b):
                errors.append(f"action_norm_min[{idx}]={a} must be strictly less than action_norm_max[{idx}]={b}")
    elif horizon_s is not None and horizon_s >= 5.0:
        warnings.append(
            f"Model uses a {horizon_s:g} s horizon with default NAVSIM 4 s action_norm (x in [-2, 62] m). "
            "For high-speed 5 s trajectories, compute bounds with `python -m drivevla.data.action_norm` "
            "and pass agent.action_norm_min / agent.action_norm_max."
        )


def _check_checkpoint_continuation(agent_cfg: Any, errors: List[str], warnings: List[str]) -> None:
    ckpt_str = _select(agent_cfg, "checkpoint_path")
    if not ckpt_str:
        return
    ckpt = Path(str(ckpt_str)).expanduser()
    if not ckpt.is_file():
        return  # Missing path is checked by the agent loader or preflight when actually needed.
    try:
        saved_path = discover_run_config(ckpt)
    except FileNotFoundError:
        return
    try:
        saved_cfg = OmegaConf.load(saved_path)
    except Exception as exc:
        warnings.append(f"Could not parse checkpoint config {saved_path}: {exc}")
        return
    saved_agent = _select(saved_cfg, "agent")
    if saved_agent is None:
        return
    for field in _CHECKPOINT_COMPARE_FIELDS:
        expected = _select(agent_cfg, field)
        actual = _select(saved_agent, field)
        if expected is not None and actual is not None and expected != actual:
            errors.append(
                f"checkpoint {ckpt.name} mismatches active config on agent.{field}: "
                f"checkpoint={actual!r}, requested={expected!r}"
            )
    saved_lora = int(_select(saved_agent, "lora_rank", 0) or 0)
    req_lora = int(_select(agent_cfg, "lora_rank", 0) or 0)
    if saved_lora > 0 and req_lora != saved_lora:
        errors.append(
            f"checkpoint {ckpt.name} contains LoRA weights with lora_rank={saved_lora}, "
            f"requested agent.lora_rank={req_lora}"
        )
    saved_cam = _select(saved_agent, "cam_type")
    req_cam = _select(agent_cfg, "cam_type")
    if saved_cam is not None and req_cam is not None and saved_cam != req_cam:
        warnings.append(
            f"checkpoint {ckpt.name} used agent.cam_type={saved_cam!r}, active run uses {req_cam!r}"
        )


def _finalize_report(report: Dict[str, Any], *, strict: bool, kind: str) -> Dict[str, Any]:
    for warn in report["warnings"]:
        logger.warning("[contract:%s] %s", kind, warn)
    if report["errors"]:
        summary = "\n  - ".join(report["errors"])
        if strict:
            raise ContractViolationError(f"{kind} contract check failed:\n  - {summary}")
        for err in report["errors"]:
            logger.warning("[contract:%s:non-strict] %s", kind, err)
    return report


def verify_training_contract(
    cfg: DictConfig,
    *,
    strict: bool = True,
    require_cache_manifest: bool = False,
) -> Dict[str, Any]:
    """Validate static invariants across agent, dataset, cache manifest, RL reward, and continuation checkpoint."""
    errors: List[str] = []
    warnings: List[str] = []

    agent_cfg = _select(cfg, "agent")
    loaders = _active_loaders(cfg)
    report: Dict[str, Any] = {"kind": "train", "loaders": loaders, "errors": errors, "warnings": warnings}
    if agent_cfg is None:
        errors.append("Training config is missing the 'agent' section")
        return _finalize_report(report, strict=strict, kind="train")

    horizon_s = _horizon_s(agent_cfg)
    cam_type = str(_select(agent_cfg, "cam_type", "single") or "single")
    cache_hidden = bool(_select(agent_cfg, "cache_hidden_state", False))
    lora_rank = int(_select(agent_cfg, "lora_rank", 0) or 0)
    train_backbone = bool(_select(agent_cfg, "train_backbone", False))
    grpo = bool(_select(agent_cfg, "grpo", False))

    if train_backbone and lora_rank > 0:
        errors.append("agent.lora_rank > 0 requires agent.train_backbone=false")
    if cache_hidden and cam_type == "multi":
        errors.append("agent.cache_hidden_state=true only supports single front-camera prompts (not cam_type=multi)")

    _check_action_norm(agent_cfg, horizon_s, errors, warnings)

    if any(name in ("waymoe2e", "physicalai") for name in loaders):
        if horizon_s is not None and horizon_s < 5.0:
            warnings.append(
                f"Datasets {loaders} contain 5 s trajectories, while agent.trajectory_sampling.time_horizon={horizon_s:g} s "
                "(targets will be sliced to the configured horizon; set time_horizon=5 for full 5 s training)"
            )

    if grpo:
        reward = str(_select(agent_cfg, "grpo_reward", "navsim_pdm") or "navsim_pdm")
        if reward == "navsim_pdm":
            if "navsim" not in loaders:
                errors.append(f"agent.grpo_reward='navsim_pdm' requires navsim data, got loaders={loaders}")
            metric_cache = _select(agent_cfg, "metric_cache_path") or _select(cfg, "metric_cache_path")
            if not metric_cache:
                errors.append("NAVSIM GRPO (grpo_reward=navsim_pdm) requires agent.metric_cache_path")
        elif reward in ("waymo_ade", "waymo_rfs"):
            if horizon_s is not None and horizon_s < 5.0:
                errors.append(f"Waymo GRPO reward {reward!r} requires a >= 5 s horizon, got {horizon_s:g} s")
            if reward == "waymo_rfs":
                train_split = str(_select(cfg, "waymoe2e_train_split", "training") or "training").lower()
                dev_rfs = bool(_select(agent_cfg, "grpo_waymo_dev_rfs", False))
                if train_split in _EVAL_ONLY_SPLIT_NAMES and not dev_rfs:
                    errors.append(
                        f"grpo_reward='waymo_rfs' cannot train on validation/test split {train_split!r} "
                        "without explicit agent.grpo_waymo_dev_rfs=true"
                    )

    # Verify cache manifests when existing cache directories are referenced for reading.
    force_cache = bool(_select(cfg, "force_cache_computation", False))
    views = _requested_views(agent_cfg)
    if not force_cache:
        source_cfgs: List[tuple[str, Any]] = []
        if _select(cfg, "data_loader") == "mixture":
            for item in (_select(cfg, "mixture") or []):
                if not isinstance(item, (dict, DictConfig)) or not item.get("loader"):
                    continue
                item_loader = str(item.get("loader"))
                overrides = item.get("overrides")
                if overrides:
                    merged_src = OmegaConf.merge(OmegaConf.create(), cfg, overrides)
                else:
                    merged_src = cfg
                source_cfgs.append((item_loader, merged_src))
        else:
            source_cfgs = [(name, cfg) for name in loaders]

        for src_name, src_cfg in source_cfgs:
            src_force = bool(_select(src_cfg, "force_cache_computation", False))
            if src_force:
                continue
            cache_path_val = _select(src_cfg, "cache_path")
            if src_name == "navsim" and cache_path_val:
                root = Path(str(cache_path_val)).expanduser()
                if root.is_dir():
                    expected = {
                        "dataset": "navsim",
                        "cache_hidden_state": cache_hidden,
                        "views": views,
                        "vlm_type": str(_select(agent_cfg, "vlm_type")) if cache_hidden else None,
                        "horizon_s": horizon_s,
                    }
                    c_err, c_warn = verify_cache_signature(root, expected, require_manifest=require_cache_manifest)
                    errors.extend(c_err)
                    warnings.extend(c_warn)
            elif src_name == "waymoe2e" and cache_path_val:
                split_name = str(_select(src_cfg, "waymoe2e_train_split", "training") or "training")
                split_root = Path(str(cache_path_val)).expanduser() / split_name
                if split_root.is_dir():
                    expected = {
                        "dataset": "waymoe2e",
                        "views": views,
                        "horizon_s": horizon_s,
                    }
                    c_err, c_warn = verify_cache_signature(split_root, expected, require_manifest=require_cache_manifest)
                    errors.extend(c_err)
                    warnings.extend(c_warn)
            elif src_name == "physicalai":
                pai_root_val = _select(src_cfg, "physicalai.root")
                if pai_root_val:
                    pai_root = Path(str(pai_root_val)).expanduser()
                    if pai_root.is_dir():
                        expected = {
                            "dataset": "physicalai",
                            "views": views,
                            "horizon_s": horizon_s,
                        }
                        c_err, c_warn = verify_cache_signature(pai_root, expected, require_manifest=require_cache_manifest)
                        errors.extend(c_err)
                        warnings.extend(c_warn)

    _check_checkpoint_continuation(agent_cfg, errors, warnings)
    return _finalize_report(report, strict=strict, kind="train")


def verify_eval_contract(
    cfg: DictConfig,
    benchmarks: Sequence[str],
    checkpoints: Sequence[Path],
    *,
    strict: bool = True,
    require_cache_manifest: bool = False,
) -> Dict[str, Any]:
    """Validate checkpoints, registered benchmark names, and per-benchmark input requirements before loading weights."""
    from drivevla.eval import EVALUATORS

    errors: List[str] = []
    warnings: List[str] = []
    report: Dict[str, Any] = {
        "kind": "eval",
        "benchmarks": list(benchmarks),
        "errors": errors,
        "warnings": warnings,
    }

    if not checkpoints:
        errors.append("Evaluation requires at least one checkpoint")
    for ckpt in checkpoints:
        p = Path(ckpt)
        if not p.is_file() or p.stat().st_size == 0:
            errors.append(f"Missing or empty checkpoint: {p}")

    agent_cfg = _select(cfg, "agent")
    if agent_cfg is None:
        errors.append("Replayed config is missing the 'agent' section")
        return _finalize_report(report, strict=strict, kind="eval")

    horizon_s = _horizon_s(agent_cfg)
    views = _requested_views(agent_cfg)
    eval_section = _select(cfg, "evaluator")

    for name in benchmarks:
        if name not in EVALUATORS:
            errors.append(f"Unknown benchmark {name!r}. Registered: {sorted(EVALUATORS)}")
            continue
        own = _select(eval_section, name) if eval_section is not None else None
        merged = OmegaConf.merge(OmegaConf.create(), eval_section or {}, own or {}) if isinstance(own, DictConfig) else (eval_section or OmegaConf.create())

        if name == "nuscenes":
            if horizon_s is not None and horizon_s < 3.0:
                errors.append(f"nuScenes open-loop evaluation requires horizon >= 3 s, got {horizon_s:g} s")
            nusc_root = _select(merged, "data_overrides.nuscenes.root") or _select(cfg, "nuscenes.root")
            if not nusc_root:
                errors.append("nuScenes evaluation requires nuscenes.root (or evaluator.nuscenes.data_overrides.nuscenes.root)")

        elif name == "waymoe2e":
            if horizon_s is not None and horizon_s < 5.0:
                warnings.append(f"WOD-E2E RFS and ADE@5s expect a 5 s horizon; checkpoint predicts {horizon_s:g} s")
            cache_root = _select(merged, "data_overrides.cache_path") or _select(cfg, "cache_path")
            if not cache_root:
                errors.append("waymoe2e evaluation requires cache_path")
            else:
                val_split = str(_select(merged, "data_overrides.waymoe2e_val_split") or _select(cfg, "waymoe2e_val_split", "val"))
                split_dir = Path(str(cache_root)).expanduser() / val_split
                if split_dir.is_dir():
                    c_err, c_warn = verify_cache_signature(
                        split_dir,
                        {"dataset": "waymoe2e", "views": views, "horizon_s": horizon_s},
                        require_manifest=require_cache_manifest,
                    )
                    errors.extend(c_err)
                    warnings.extend(c_warn)

        elif name == "physicalai":
            pai_root = _select(merged, "data_overrides.physicalai.root") or _select(cfg, "physicalai.root")
            if not pai_root:
                errors.append("physicalai evaluation requires physicalai.root")
            else:
                root_path = Path(str(pai_root)).expanduser()
                if root_path.is_dir():
                    c_err, c_warn = verify_cache_signature(
                        root_path,
                        {"dataset": "physicalai", "views": views, "horizon_s": horizon_s},
                        require_manifest=require_cache_manifest,
                    )
                    errors.extend(c_err)
                    warnings.extend(c_warn)

        elif name == "navsim":
            metric_cache = _select(merged, "metric_cache_path")
            if not metric_cache:
                warnings.append(
                    "evaluator.metric_cache_path is unset; NAVSIM scoring will fall back to the devkit default path"
                )

        elif name in ("drivelm", "lingoqa", "drivebench"):
            data_file = _select(merged, "vqa.data")
            if not data_file:
                errors.append(f"VQA benchmark {name!r} requires evaluator.vqa.data (or evaluator.{name}.vqa.data)")

        elif name in ("neuroncap", "hugsim", "alpasim", "navsafe", "odyssey"):
            sim_cmd = _select(merged, "simulator_command")
            sim_cmds = _select(merged, "simulator_commands")
            if not sim_cmd and not sim_cmds:
                errors.append(
                    f"Closed-loop benchmark {name!r} requires evaluator.{name}.simulator_command "
                    "(or simulator_commands) pointing to the official simulator runner"
                )

    return _finalize_report(report, strict=strict, kind="eval")


def _to_numpy_2d(value: Any) -> Optional[Any]:
    import numpy as np

    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value)
    if arr.ndim != 2:
        return None
    return arr


def validate_dataset_contract(
    dataset: Any,
    cfg: Optional[DictConfig] = None,
    agent: Any = None,
    *,
    strict: bool = True,
) -> Dict[str, Any]:
    """O(1) startup check on the first planning sample to catch bad shapes, short horizons, or NaNs before step 0."""
    import numpy as np

    errors: List[str] = []
    warnings: List[str] = []
    report: Dict[str, Any] = {"kind": "dataset", "errors": errors, "warnings": warnings}
    if dataset is None or len(dataset) == 0:
        errors.append("Dataset is empty")
        return _finalize_report(report, strict=strict, kind="dataset")

    # Unwrap TransformedDataset so we inspect raw source samples without running heavy VLM transforms.
    raw = getattr(dataset, "dataset", dataset)
    leaves = list(getattr(raw, "datasets", (raw,)))
    req_poses: Optional[int] = None
    sampling = getattr(agent, "trajectory_sampling", None)
    if sampling is not None and getattr(sampling, "num_poses", None) is not None:
        req_poses = int(sampling.num_poses)
    elif cfg is not None:
        cfg_poses = _select(cfg, "agent.trajectory_sampling.num_poses")
        if cfg_poses is not None:
            req_poses = int(cfg_poses)

    checked = 0
    for leaf in leaves:
        leaf_raw = getattr(leaf, "dataset", leaf)
        if len(leaf_raw) == 0 or getattr(leaf_raw, "task", "planning") != "planning":
            continue
        sample = leaf_raw[0]
        if not isinstance(sample, (tuple, list)) or len(sample) < 2:
            errors.append(f"Sample 0 of {type(leaf_raw).__name__} must be (features, targets[, token])")
            continue
        features, targets = sample[0], sample[1]
        if isinstance(features, dict) and features.get("task", "planning") != "planning":
            continue
        checked += 1
        if isinstance(features, dict) and "history_trajectory" in features:
            hist = _to_numpy_2d(features["history_trajectory"])
            if hist is None or hist.shape[0] == 0 or hist.shape[1] < 2:
                errors.append(
                    f"Dataset {type(leaf_raw).__name__} sample 0 history_trajectory has invalid shape "
                    f"{getattr(features['history_trajectory'], 'shape', type(features['history_trajectory']).__name__)}"
                )
            elif not np.all(np.isfinite(hist)):
                errors.append(f"Dataset {type(leaf_raw).__name__} sample 0 history_trajectory contains NaN/Inf")
        if isinstance(targets, dict) and "trajectory" in targets:
            traj = _to_numpy_2d(targets["trajectory"])
            if traj is None or traj.shape[0] == 0 or traj.shape[1] < 2:
                errors.append(
                    f"Dataset {type(leaf_raw).__name__} sample 0 targets['trajectory'] has invalid shape "
                    f"{getattr(targets['trajectory'], 'shape', type(targets['trajectory']).__name__)}"
                )
            else:
                if not np.all(np.isfinite(traj)):
                    errors.append(f"Dataset {type(leaf_raw).__name__} sample 0 targets['trajectory'] contains NaN/Inf")
                if req_poses is not None and traj.shape[0] < req_poses:
                    errors.append(
                        f"Dataset {type(leaf_raw).__name__} sample 0 provides {traj.shape[0]} trajectory poses, "
                        f"but model requires {req_poses}"
                    )
    report["checked_sources"] = checked
    return _finalize_report(report, strict=strict, kind="dataset")
