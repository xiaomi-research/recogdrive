"""Anti-leakage clip filtering (e.g. excluding NuRec / AlpaSim evaluation clips from PhysicalAI-AV training)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
from typing import Iterable, List, Optional, Sequence, Set, Tuple

import yaml

UUID_PATTERN = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
DEFAULT_NUREC_SPLITS = ("nurec_val", "nurec_curated_val", "nurec_train", "nurec_other", "val", "test")


def _extract_uuids(text: str) -> Set[str]:
    return {m.group(0).lower() for m in UUID_PATTERN.finditer(text)}


def load_clip_ids_from_file(path: Path) -> Set[str]:
    """Read clip IDs to exclude from `.txt`, `.json`, `.yaml/.yml`, `.csv`, or `.parquet`."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Excluded-clips file not found: {file_path}")
    suffix = file_path.suffix.lower()
    ids: Set[str] = set()

    if suffix == ".parquet":
        import pandas as pd

        df = pd.read_parquet(file_path)
        if df.index.name == "clip_id":
            ids.update(str(v).strip() for v in df.index if str(v).strip())
        for col in ("clip_id", "scene_id", "log_name", "id"):
            if col in df.columns:
                ids.update(str(v).strip() for v in df[col].dropna() if str(v).strip())
                break
        return ids

    text = file_path.read_text(encoding="utf-8")
    if suffix == ".json":
        payload = json.loads(text)
        if isinstance(payload, list):
            ids.update(str(x).strip() for x in payload if str(x).strip())
        elif isinstance(payload, dict):
            for key in ("excluded_clips", "clip_ids", "clips"):
                if isinstance(payload.get(key), list):
                    ids.update(str(x).strip() for x in payload[key] if str(x).strip())
                    break
            else:
                ids.update(str(k).strip() for k in payload.keys() if str(k).strip())
        return ids

    if suffix in (".yaml", ".yml"):
        payload = yaml.safe_load(text)
        if isinstance(payload, list):
            ids.update(str(x).strip() for x in payload if str(x).strip())
        elif isinstance(payload, dict):
            for key in ("excluded_clips", "clip_ids", "clips"):
                if isinstance(payload.get(key), list):
                    ids.update(str(x).strip() for x in payload[key] if str(x).strip())
                    break
        return ids

    if suffix == ".csv":
        rows = list(csv.DictReader(text.splitlines()))
        if rows:
            for col in ("clip_id", "scene_id", "log_name", "id"):
                if col in rows[0]:
                    ids.update(str(r[col]).strip() for r in rows if str(r.get(col, "")).strip())
                    return ids
        for line in text.splitlines():
            token = line.split(",", 1)[0].strip()
            if token and not token.startswith("#") and token.lower() != "clip_id":
                ids.add(token)
        return ids

    # Plain text: one clip ID per line, `#` comments ignored.
    for line in text.splitlines():
        cleaned = line.split("#", 1)[0].strip()
        if cleaned:
            ids.add(cleaned)
    return ids


def extract_nurec_clip_ids(
    nurec_root: Path,
    *,
    splits: Optional[Sequence[str]] = None,
) -> Set[str]:
    """Scan a NuRec / AlpaSim / 123D NuRec directory and collect every reconstructed PhysicalAI clip ID.

    Supports:
      - `123D/logs/nurec_{val,train,other}/<clip_uuid>/`
      - `<nurec_root>/nurec_{val,curated_val,train,other}/<clip_uuid>*`
      - Flat directories of `<clip_uuid>.usdz`, `<clip_uuid>.parquet`, or `<clip_uuid>/`
    """
    root = Path(nurec_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"NuRec anti-leakage root does not exist: {root}")

    search_roots: List[Path] = []
    if splits is not None:
        split_names = tuple(splits)
    else:
        split_names = DEFAULT_NUREC_SPLITS

    logs_dir = root / "123D" / "logs"
    base = logs_dir if logs_dir.is_dir() else root
    for name in split_names:
        candidate = base / name
        if candidate.is_dir():
            search_roots.append(candidate)
    if not search_roots:
        search_roots.append(base)

    found: Set[str] = set()
    for scan_dir in search_roots:
        for entry in scan_dir.rglob("*"):
            found.update(_extract_uuids(entry.name))
            # Also record direct child directory stems under explicit split folders for non-UUID synthetic IDs.
            if entry.parent == scan_dir and (entry.is_dir() or entry.suffix.lower() in (".usdz", ".parquet", ".tar", ".zip")):
                stem = entry.name if entry.is_dir() else entry.name.split(".", 1)[0]
                if stem and not stem.startswith("."):
                    found.add(stem)
    return found


def resolve_excluded_clips(
    *,
    exclude_clips: Optional[Iterable[str]] = None,
    exclude_clips_file: Optional[Path] = None,
    nurec_root: Optional[Path] = None,
    nurec_splits: Optional[Sequence[str]] = None,
) -> Tuple[Set[str], List[str]]:
    """Combine explicit clip IDs, exclusion files, and NuRec directory scans into one normalized blacklist."""
    excluded: Set[str] = set()
    sources: List[str] = []

    if exclude_clips is not None:
        direct = {str(c).strip() for c in exclude_clips if str(c).strip()}
        excluded.update(direct)
        if direct:
            sources.append(f"explicit:{len(direct)}")

    if exclude_clips_file is not None:
        from_file = load_clip_ids_from_file(Path(exclude_clips_file))
        excluded.update(from_file)
        sources.append(f"file:{Path(exclude_clips_file).name}:{len(from_file)}")

    if nurec_root is not None:
        from_nurec = extract_nurec_clip_ids(Path(nurec_root), splits=nurec_splits)
        excluded.update(from_nurec)
        sources.append(f"nurec:{Path(nurec_root).name}:{len(from_nurec)}")

    # Store both exact and lowercase forms for case-insensitive UUID matching.
    normalized = set(excluded) | {c.lower() for c in excluded}
    return normalized, sources
