"""Save resolved run configs beside checkpoints and replay them safely at eval/inference time."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from typing import Any, Iterable, Mapping, Optional, Sequence

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException
import yaml

RUN_CONFIG_NAME = "config.yaml"
META_KEY = "_drivevla_meta"
LEGACY_META_KEYS = ("_recogdrive_meta", "_unidrivevla_meta")
logger = logging.getLogger(__name__)


def _rewrite_legacy_targets(obj: Any) -> Any:
    """Normalize legacy `recogdrive.*` and `unidrivevla.*` Hydra `_target_` strings to `drivevla.*`."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "_target_" and isinstance(v, str):
                if v.startswith("recogdrive."):
                    out[k] = "drivevla." + v[len("recogdrive."):]
                elif v.startswith("unidrivevla."):
                    out[k] = "drivevla." + v[len("unidrivevla."):]
                else:
                    out[k] = v
            else:
                out[k] = _rewrite_legacy_targets(v)
        return out
    if isinstance(obj, list):
        return [_rewrite_legacy_targets(v) for v in obj]
    return obj


def normalize_legacy_config(cfg: DictConfig) -> DictConfig:
    """Strip replay metadata keys and rewrite legacy `recogdrive.*`/`unidrivevla.*` targets to `drivevla.*`."""
    OmegaConf.set_struct(cfg, False)
    for meta_key in (META_KEY, *LEGACY_META_KEYS):
        if meta_key in cfg:
            del cfg[meta_key]
    raw_container = OmegaConf.to_container(cfg, resolve=False)
    normalized = OmegaConf.create(_rewrite_legacy_targets(raw_container))
    OmegaConf.set_struct(normalized, False)
    return normalized

# Architectural and normalization fields that define how a checkpoint maps inputs to trajectories.
LOCKED_AGENT_FIELDS = (
    "vlm_type",
    "vlm_size",
    "vlm_hidden_size",
    "dit_type",
    "lora_rank",
    "lora_alpha",
    "lora_targets",
    "cam_type",
    "cameras",
    "training_target",
    "sampling_method",
    "trajectory_sampling",
    "action_norm_min",
    "action_norm_max",
    "front_short_side",
    "side_short_side",
    "front_num_patches",
    "side_num_patches",
    "qwen_image_short_sides",
    "qwen_max_input_tokens",
    "vlm_max_length",
)

# Inference-only agent fields that may be safely overridden without changing model semantics.
ALLOWED_EVAL_AGENT_OVERRIDES = frozenset({
    "vlm_path",
    "flow_noise_level",
    "flow_sde_type",
    "flow_noise_temperature",
    "flow_fp32_ode",
    "eval_deterministic",
    "metric_cache_path",
})

EVAL_AGENT_DEFAULTS = {
    "grpo": False,
    "cache_mode": False,
    "cache_hidden_state": False,
    "train_backbone": False,
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_navsim_tree(navsim_tree: Optional[str] = None) -> str:
    from drivevla.navsim_devkit import resolve_navsim_tree as _resolve_navsim_tree

    return _resolve_navsim_tree(navsim_tree)


def ensure_devkit_on_path(navsim_tree: Optional[str] = None) -> Path:
    """Ensure the selected NAVSIM devkit tree is importable on sys.path (honoring NAVSIM_DEVKIT_ROOT)."""
    from drivevla.navsim_devkit import default_devkit_root, ensure_navsim_on_path

    resolved = ensure_navsim_on_path(navsim_tree)
    if resolved is None:
        raise FileNotFoundError(f"NAVSIM devkit directory not found: {default_devkit_root(navsim_tree)}")
    return resolved


def relocate_missing_assets(agent_cfg: DictConfig, *, explicit_vlm_path: Optional[str] = None) -> None:
    """Relocate missing saved `agent.vlm_path` via env vars when evaluating across machines."""
    vlm_path = OmegaConf.select(agent_cfg, "vlm_path", throw_on_resolution_failure=False)
    if explicit_vlm_path or not vlm_path:
        return
    if Path(str(vlm_path)).expanduser().exists():
        return
    env_vlm = (
        os.environ.get("DRIVEVLA_VLM_PATH")
        or os.environ.get("RECOGDRIVE_VLM_PATH")
        or os.environ.get("VLM_PATH")
        or os.environ.get("VLM_PRETRAINED_PATH")
    )
    if env_vlm and Path(env_vlm).expanduser().exists():
        logger.info("Relocating missing checkpoint agent.vlm_path %s -> %s", vlm_path, env_vlm)
        agent_cfg.vlm_path = str(Path(env_vlm).expanduser().resolve())


def resolve_hydra_config_dir(navsim_tree: Optional[str] = None, kind: str = "training") -> Path:
    """Locate the Hydra config directory using unified NAVSIM devkit resolution."""
    from drivevla.navsim_devkit import resolve_hydra_config_dir as _resolve_hydra_config_dir

    return _resolve_hydra_config_dir(navsim_tree=navsim_tree, kind=kind)


def _safe_to_container(cfg: Any) -> dict[str, Any]:
    if isinstance(cfg, DictConfig):
        try:
            data = OmegaConf.to_container(cfg, resolve=True)
        except OmegaConfBaseException:
            data = OmegaConf.to_container(cfg, resolve=False)
    elif isinstance(cfg, Mapping):
        data = dict(cfg)
    else:
        raise TypeError(f"Expected DictConfig or mapping, got {type(cfg).__name__}")
    if not isinstance(data, dict):
        raise ValueError("Configuration root must be a mapping")
    return data


def config_digest(cfg: Any) -> str:
    """Deterministic SHA-256 digest of the canonical agent configuration."""
    data = _safe_to_container(cfg)
    payload = {
        "agent": data.get("agent"),
        "data_loader": data.get("data_loader"),
        "waymoe2e": data.get("waymoe2e"),
    }
    canonical = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _git_commit() -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=repo_root(),
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        commit = result.stdout.strip()
        return commit if result.returncode == 0 and commit else None
    except (OSError, subprocess.SubprocessError):
        return None


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        tmp_path.replace(path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def save_run_config(cfg: Any, output_dir: Path, *, navsim_tree: Optional[str] = None) -> Path:
    """Atomically write a canonical resolved `config.yaml` next to checkpoints in `output_dir`."""
    output_dir = Path(output_dir)
    data = _safe_to_container(cfg)
    data.pop(META_KEY, None)
    for legacy_key in LEGACY_META_KEYS:
        data.pop(legacy_key, None)
    data[META_KEY] = {
        "schema_version": 1,
        "config_sha256": config_digest(data),
        "navsim_tree": navsim_tree or os.environ.get("NAVSIM_TREE", "1.1"),
        "git_commit": _git_commit(),
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    path = output_dir / RUN_CONFIG_NAME
    _atomic_write_text(path, yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return path


def discover_run_config(checkpoint: Path, explicit_config: Optional[Path] = None) -> Path:
    """Locate the training config for `checkpoint`, supporting both new and legacy Hydra run layouts."""
    if explicit_config is not None:
        explicit = Path(explicit_config).expanduser().resolve()
        if not explicit.is_file():
            raise FileNotFoundError(f"Explicit training config does not exist: {explicit}")
        return explicit

    ckpt = Path(checkpoint).expanduser().resolve()
    candidates = [
        ckpt.parent / RUN_CONFIG_NAME,
        ckpt.parent / "resolved_config.yaml",
        ckpt.parent / "code" / "hydra" / "config.yaml",
        ckpt.parent / "training_config.yaml",
        ckpt.parent.parent / RUN_CONFIG_NAME,
        ckpt.parent.parent / "resolved_config.yaml",
        ckpt.parent.parent / "code" / "hydra" / "config.yaml",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    for base in (ckpt.parent, ckpt.parent.parent):
        hydra_root = base / "code" / "hydra"
        if hydra_root.is_dir():
            nested = sorted(hydra_root.glob("**/config.yaml"), key=lambda p: p.stat().st_mtime, reverse=True)
            if nested:
                return nested[0]
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not find a saved training config next to checkpoint {ckpt}. "
        f"Searched: {searched}. Pass --training-config explicitly for legacy checkpoints."
    )


def _normalize_field_value(value: Any) -> Any:
    if isinstance(value, DictConfig):
        return OmegaConf.to_container(value, resolve=False)
    if isinstance(value, tuple):
        return list(value)
    return value


def _locked_snapshot(agent_cfg: DictConfig) -> dict[str, Any]:
    return {
        field: _normalize_field_value(OmegaConf.select(agent_cfg, field, throw_on_resolution_failure=False))
        for field in LOCKED_AGENT_FIELDS
    }


def _apply_eval_overrides(
    cfg: DictConfig,
    overrides: Sequence[str],
    allow_agent_overrides: Iterable[str] = (),
) -> DictConfig:
    if not overrides:
        return cfg
    allowed_agent = set(ALLOWED_EVAL_AGENT_OVERRIDES) | set(allow_agent_overrides)
    filtered = []
    for raw in overrides:
        item = str(raw).strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected key=value override, got {item!r}")
        key = item.lstrip("+~").split("=", 1)[0]
        if key == "agent" or key.startswith("agent."):
            subkey = key[len("agent."):] if key.startswith("agent.") else ""
            top_subkey = subkey.split(".", 1)[0]
            if not subkey or (subkey not in allowed_agent and top_subkey not in allowed_agent):
                raise ValueError(
                    f"Override {key!r} is locked by the checkpoint's saved training config. "
                    f"Allowed eval agent overrides: {sorted(allowed_agent)}"
                )
        filtered.append(item.lstrip("+"))
    if not filtered:
        return cfg
    OmegaConf.set_struct(cfg, False)
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist(filtered))


def load_replay_config(
    checkpoints: Path | Sequence[Path],
    *,
    explicit_config: Optional[Path] = None,
    overrides: Sequence[str] = (),
    allow_agent_overrides: Iterable[str] = (),
) -> tuple[DictConfig, list[Path]]:
    """Load and validate the saved training config(s) for one or more checkpoints.

    When multiple checkpoints are passed, every locked architectural and normalization field
    must match identically across all checkpoints.
    """
    ckpt_list = [Path(checkpoints)] if isinstance(checkpoints, (str, Path)) else [Path(p) for p in checkpoints]
    if not ckpt_list:
        raise ValueError("At least one checkpoint is required for replay")

    resolved_ckpts = []
    configs: list[tuple[Path, Path, DictConfig]] = []
    for ckpt in ckpt_list:
        resolved = ckpt.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {resolved}")
        resolved_ckpts.append(resolved)
        cfg_path = discover_run_config(resolved, explicit_config)
        loaded = normalize_legacy_config(OmegaConf.load(cfg_path))
        if not OmegaConf.is_dict(OmegaConf.select(loaded, "agent")):
            raise ValueError(f"Saved config {cfg_path} does not contain an 'agent' mapping")
        configs.append((resolved, cfg_path, loaded))

    # Verify architectural & normalization parity across multi-seed / ensemble checkpoints.
    ref_ckpt, _, ref_cfg = configs[0]
    ref_locked = _locked_snapshot(ref_cfg.agent)
    for other_ckpt, _, other_cfg in configs[1:]:
        other_locked = _locked_snapshot(other_cfg.agent)
        diffs = [
            f"{field}: {ref_locked[field]!r} ({ref_ckpt.name}) != {other_locked[field]!r} ({other_ckpt.name})"
            for field in LOCKED_AGENT_FIELDS
            if ref_locked[field] != other_locked[field]
        ]
        if diffs:
            raise ValueError(
                "Multi-checkpoint replay requires identical locked agent configuration:\n  "
                + "\n  ".join(diffs)
            )

    replayed = OmegaConf.create(OmegaConf.to_container(ref_cfg, resolve=False))
    OmegaConf.set_struct(replayed, False)
    for key, value in EVAL_AGENT_DEFAULTS.items():
        if key in replayed.agent:
            replayed.agent[key] = value
    replayed = _apply_eval_overrides(replayed, overrides, allow_agent_overrides=allow_agent_overrides)
    explicit_vlm = any(str(o).lstrip("+~").split("=", 1)[0] == "agent.vlm_path" for o in overrides)
    relocate_missing_assets(replayed.agent, explicit_vlm_path="explicit" if explicit_vlm else None)
    return replayed, [cfg_path for _, cfg_path, _ in configs]
