"""Unified cache signature manifest for DriveVLA offline caches.

Atomically writes `cache_manifest.json` (`schema="drivevla.cache_manifest"`, `schema_version=1`) with
canonical SHA-256 fingerprint, nested `signature` + `metadata`, and `fsync` + `os.replace` durability.
Transparently reads legacy flat `cache_manifest.json` and legacy `manifest.yaml` caches for backward compatibility.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "cache_manifest.json"
CACHE_MANIFEST_NAME = MANIFEST_FILENAME
LEGACY_MANIFEST_FILENAME = "manifest.yaml"
MANIFEST_SCHEMA = "drivevla.cache_manifest"
MANIFEST_SCHEMA_VERSION = 1

_ENVELOPE_ONLY_KEYS = frozenset({
    "schema_version",
    "manifest_schema_version",
    "created_at_utc",
    "sealed_at",
    "fingerprint",
    "signature",
    "metadata",
})
_TOPLEVEL_ENVELOPE_KEYS = _ENVELOPE_ONLY_KEYS | {"schema"}


class CacheSignatureError(ValueError):
    """Raised when a cache's recorded signature disagrees with the requested config."""


def _canonicalize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _canonicalize(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(v) for v in value]
    if isinstance(value, float):
        return round(value, 8)
    return value


def compute_fingerprint(signature_fields: Mapping[str, Any]) -> str:
    clean = {
        str(k): _canonicalize(v)
        for k, v in signature_fields.items()
        if str(k) not in _ENVELOPE_ONLY_KEYS and v is not None
    }
    encoded = json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_cache_signature(
    *,
    source: Optional[str] = None,
    dataset: Optional[str] = None,
    split: Optional[str] = None,
    frame: Optional[str] = None,
    horizon: Optional[int] = None,
    horizon_s: Optional[float] = None,
    pose_interval: Optional[float] = None,
    sample_interval_us: Optional[int] = None,
    views: Optional[Sequence[str]] = None,
    cameras: Optional[Sequence[str]] = None,
    image_hw: Optional[Sequence[int]] = None,
    schema: Optional[Any] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a canonical cache signature dict."""
    sig: Dict[str, Any] = {}
    resolved_source = source if source is not None else dataset
    if resolved_source is not None:
        sig["source"] = str(resolved_source)
    if dataset is not None and source is None:
        sig["dataset"] = str(dataset)
    if split is not None:
        sig["split"] = str(split)
    if frame is not None:
        sig["frame"] = str(frame)
    if horizon is not None:
        sig["horizon"] = int(horizon)
    if horizon_s is not None:
        sig["horizon_s"] = round(float(horizon_s), 8)
    if pose_interval is not None:
        sig["pose_interval"] = round(float(pose_interval), 8)
    if sample_interval_us is not None:
        sig["sample_interval_us"] = int(sample_interval_us)
    if views is not None:
        sig["views"] = [str(v) for v in views]
    if cameras is not None:
        sig["cameras"] = [str(c) for c in cameras]
    if image_hw is not None:
        sig["image_hw"] = [int(x) for x in image_hw]
    if schema is not None:
        sig["schema"] = _canonicalize(schema)
    if extra:
        for k, v in extra.items():
            key = str(k)
            if key in _ENVELOPE_ONLY_KEYS or v is None:
                continue
            sig[key] = _canonicalize(v)
    return sig


def unseal_cache_manifest(cache_dir: Path, *, manifest_name: str = MANIFEST_FILENAME) -> None:
    """Remove manifest files before building so interrupted builds are never mistaken for complete caches."""
    root = Path(cache_dir)
    (root / manifest_name).unlink(missing_ok=True)
    if manifest_name != LEGACY_MANIFEST_FILENAME:
        (root / LEGACY_MANIFEST_FILENAME).unlink(missing_ok=True)


def write_cache_manifest(
    cache_dir: Path,
    signature: Mapping[str, Any],
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    overwrite: bool = True,
    manifest_name: str = MANIFEST_FILENAME,
) -> Path:
    """Atomically write `cache_manifest.json` (`schema="drivevla.cache_manifest"`, `schema_version=1`)."""
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = root / manifest_name
    if target.exists() and not overwrite:
        raise FileExistsError(f"cache manifest already exists: {target}")

    clean_sig = {
        str(k): _canonicalize(v)
        for k, v in signature.items()
        if str(k) not in _ENVELOPE_ONLY_KEYS and v is not None
    }
    payload: Dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "fingerprint": compute_fingerprint(clean_sig),
        "signature": clean_sig,
    }
    if metadata:
        payload["metadata"] = {str(k): _canonicalize(v) for k, v in metadata.items() if v is not None}

    tmp_path: Optional[Path] = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=root,
            prefix=f".{manifest_name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(target))
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return target


def seal_cache_manifest(
    cache_root: Path,
    signature: Mapping[str, Any],
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    manifest_name: str = MANIFEST_FILENAME,
) -> Path:
    """Atomically seal `cache_root/cache_manifest.json` once a cache build finishes cleanly."""
    return write_cache_manifest(cache_root, signature, metadata=metadata, overwrite=True, manifest_name=manifest_name)


def _normalize_loaded_manifest(loaded: Mapping[str, Any]) -> Dict[str, Any]:
    if isinstance(loaded.get("signature"), Mapping):
        out = dict(loaded)
        out["signature"] = dict(loaded["signature"])
        if "schema_version" not in out and "manifest_schema_version" in out:
            out["schema_version"] = out["manifest_schema_version"]
        return out
    # Legacy flat cache_manifest.json (UniDriveVLA pre-unification layout)
    sig = {str(k): v for k, v in loaded.items() if str(k) not in _TOPLEVEL_ENVELOPE_KEYS}
    return {
        "schema": loaded.get("schema", MANIFEST_SCHEMA),
        "schema_version": loaded.get("schema_version", loaded.get("manifest_schema_version", 1)),
        "created_at_utc": loaded.get("created_at_utc", loaded.get("sealed_at")),
        "fingerprint": loaded.get("fingerprint") or compute_fingerprint(sig),
        "signature": sig,
        "metadata": dict(loaded["metadata"]) if isinstance(loaded.get("metadata"), Mapping) else {},
    }


def read_cache_manifest(cache_dir: Path, *, manifest_name: str = MANIFEST_FILENAME) -> Optional[Dict[str, Any]]:
    """Read `cache_manifest.json` (falling back to legacy `manifest.yaml` when absent)."""
    root = Path(cache_dir)
    primary = root / manifest_name
    if primary.is_file():
        loaded = json.loads(primary.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Invalid cache manifest (expected mapping): {primary}")
        return _normalize_loaded_manifest(loaded)

    legacy = root / LEGACY_MANIFEST_FILENAME
    if manifest_name == MANIFEST_FILENAME and legacy.is_file():
        import yaml

        loaded = yaml.safe_load(legacy.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Invalid legacy cache manifest (expected mapping): {legacy}")
        return _normalize_loaded_manifest(loaded)
    return None


def _lookup_signature_field(saved: Mapping[str, Any], key: str) -> Tuple[bool, Any]:
    if key in saved and saved[key] is not None:
        return True, saved[key]
    aliases = {
        "source": ("dataset",),
        "dataset": ("source",),
        "views": ("cameras",),
        "cameras": ("views",),
    }
    for alias in aliases.get(key, ()):
        if alias in saved and saved[alias] is not None:
            return True, saved[alias]
    return False, None


def diff_cache_signatures(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    root: Optional[Path] = None,
    allow_missing_optional: bool = True,
) -> List[str]:
    """Compare non-null expected signature fields against actual manifest signature."""
    saved = actual.get("signature") if isinstance(actual.get("signature"), Mapping) else actual
    where = f" at {root}" if root is not None else ""
    diffs: List[str] = []

    for key in sorted(expected.keys()):
        if key in _ENVELOPE_ONLY_KEYS:
            continue
        req_val = expected[key]
        if req_val is None:
            continue
        found, act_val = _lookup_signature_field(saved, key)
        if not found:
            if not allow_missing_optional:
                diffs.append(f"field {key!r}{where}: expected {_canonicalize(req_val)!r}, missing in cache manifest")
            continue
        if key in ("views", "cameras"):
            req_set = {str(v) for v in req_val}
            saved_set = {str(v) for v in act_val}
            missing_views = sorted(req_set - saved_set)
            if missing_views:
                diffs.append(
                    f"cache signature mismatch for {key!r}{where}: saved {sorted(saved_set)}, "
                    f"requested {sorted(req_set)} (missing {missing_views})"
                )
        elif key in ("horizon_s", "horizon"):
            if float(act_val) < float(req_val):
                diffs.append(
                    f"cache signature mismatch for {key!r}{where}: saved {act_val} < requested {req_val}"
                )
        elif _canonicalize(act_val) != _canonicalize(req_val):
            diffs.append(
                f"cache signature mismatch for {key!r}{where}: saved {_canonicalize(act_val)!r} -> requested {_canonicalize(req_val)!r}"
            )
    return diffs


def verify_cache_signature(
    cache_root: Path,
    expected: Mapping[str, Any],
    *,
    require_manifest: bool = False,
    manifest_name: str = MANIFEST_FILENAME,
) -> Tuple[List[str], List[str]]:
    """Check `cache_root/cache_manifest.json` (or legacy `manifest.yaml`) returning `(errors, warnings)`."""
    root = Path(cache_root)
    errors: List[str] = []
    warnings: List[str] = []
    try:
        manifest = read_cache_manifest(root, manifest_name=manifest_name)
    except Exception as exc:
        return [f"Cannot read cache manifest under {root}: {exc}"], warnings

    if manifest is None:
        message = (
            f"Cache at {root} has no {manifest_name} "
            "(either a legacy pre-manifest cache or an interrupted cache build)"
        )
        if require_manifest:
            errors.append(message)
        else:
            warnings.append(message)
        return errors, warnings

    saved = manifest.get("signature")
    if not isinstance(saved, Mapping):
        return [f"Cache manifest at {root / manifest_name} is missing a 'signature' mapping"], warnings

    errors.extend(diff_cache_signatures(expected, saved, root=root, allow_missing_optional=True))
    return errors, warnings


def check_cache_manifest(
    cache_dir: Path,
    expected_signature: Mapping[str, Any],
    *,
    require_manifest: bool = False,
    log: Optional[logging.Logger] = None,
    manifest_name: str = MANIFEST_FILENAME,
) -> Optional[Dict[str, Any]]:
    """Verify `cache_dir / manifest_name`; raise `CacheSignatureError` on mismatch or required absence."""
    active_log = log or logger
    root = Path(cache_dir)
    errors, warnings = verify_cache_signature(
        root,
        expected_signature,
        require_manifest=require_manifest,
        manifest_name=manifest_name,
    )
    for warn in warnings:
        active_log.warning("%s", warn)
    if errors:
        raise CacheSignatureError("; ".join(errors))
    return read_cache_manifest(root, manifest_name=manifest_name)
