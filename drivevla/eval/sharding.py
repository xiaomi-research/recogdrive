"""Lock-free evaluation sharding, Parquet/JSONL trajectory export, and zero-tolerance coverage merge."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def _has_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        import pyarrow.parquet  # noqa: F401
        return True
    except ImportError:
        return False


def shard_indices(total: int, shard_index: int, num_shards: int) -> List[int]:
    """Deterministic contiguous partition of range(total) across num_shards without overlap or gaps."""
    if isinstance(total, bool) or not isinstance(total, int) or total < 0:
        raise ValueError(f"total must be a non-negative integer, got {total!r}")
    if isinstance(num_shards, bool) or not isinstance(num_shards, int) or num_shards < 1:
        raise ValueError(f"num_shards must be a positive integer, got {num_shards!r}")
    if isinstance(shard_index, bool) or not isinstance(shard_index, int) or not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index must be in [0, {num_shards - 1}], got {shard_index!r}")
    base, rem = divmod(total, num_shards)
    start = shard_index * base + min(shard_index, rem)
    size = base + (1 if shard_index < rem else 0)
    return list(range(start, start + size))


class ShardedDataset:
    """Thin lock-free shard view over any indexable dataset, preserving eval_info and sequences()."""

    def __init__(self, dataset: Any, shard_index: int, num_shards: int):
        self.dataset = dataset
        self.shard_index = int(shard_index)
        self.num_shards = int(num_shards)
        self.indices = shard_indices(len(dataset), self.shard_index, self.num_shards)
        self._index_to_local = {orig: local for local, orig in enumerate(self.indices)}

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        return self.dataset[self.indices[index]]

    def eval_info(self, token: str):
        return self.dataset.eval_info(token)

    def sequences(self):
        seq_fn = getattr(self.dataset, "sequences", None)
        if not callable(seq_fn):
            return [[i] for i in range(len(self.indices))]
        groups = []
        for group in seq_fn():
            mapped = [self._index_to_local[idx] for idx in group if idx in self._index_to_local]
            if mapped:
                groups.append(mapped)
        return groups


def _serialize_extra_value(val: Any) -> Any:
    if isinstance(val, (str, bool, int, float)):
        if isinstance(val, float) and not np.isfinite(val):
            raise ValueError(f"non-finite scalar extra value: {val!r}")
        return val
    if isinstance(val, Mapping):
        return {str(k): _serialize_extra_value(v) for k, v in val.items() if v is not None}
    if isinstance(val, np.ndarray) or hasattr(val, "detach"):
        raw = val.detach().cpu().numpy() if hasattr(val, "detach") else val
        arr = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError("non-finite numeric array extra value")
        return arr.tolist()
    if isinstance(val, (list, tuple)):
        try:
            arr = np.asarray(val, dtype=np.float64)
            if arr.dtype != object:
                if not np.isfinite(arr).all():
                    raise ValueError("non-finite numeric list extra value")
                return arr.tolist()
        except (TypeError, ValueError):
            pass
        return [_serialize_extra_value(v) for v in val]
    return str(val)


def _deserialize_extra_value(k: str, v: Any, token: str) -> Any:
    if isinstance(v, (str, bool, Mapping)):
        return v
    if isinstance(v, (int, float)):
        if not np.isfinite(float(v)):
            raise RuntimeError(f"non-finite extra prediction {k!r} for token {token!r}")
        return float(v)
    if isinstance(v, list):
        try:
            arr = np.asarray(v, dtype=np.float32)
            if arr.dtype != object:
                if not np.isfinite(arr).all():
                    raise RuntimeError(f"non-finite extra prediction {k!r} for token {token!r}")
                return arr
        except (TypeError, ValueError):
            pass
    return v


def _to_row(token: str, value: Any, shard_index: int) -> Dict[str, Any]:
    if isinstance(value, Mapping):
        traj = np.asarray(value["pred_traj"], dtype=np.float64)
        extras = {
            str(k): _serialize_extra_value(v)
            for k, v in value.items()
            if k not in ("pred_traj", "scoring_error") and v is not None
        }
        scoring_error = str(value.get("scoring_error") or "")
    else:
        traj = np.asarray(value, dtype=np.float64)
        extras = {}
        scoring_error = ""
    if traj.ndim != 2 or traj.shape[0] == 0 or traj.shape[1] < 2 or not np.isfinite(traj).all():
        raise ValueError(f"invalid or non-finite trajectory for token {token!r}: shape={traj.shape}")
    return {
        "token": str(token),
        "num_poses": int(traj.shape[0]),
        "pose_dim": int(traj.shape[1]),
        "pred_traj_json": json.dumps(traj.tolist(), separators=(",", ":"), allow_nan=False),
        "extras_json": json.dumps(extras, sort_keys=True, separators=(",", ":"), allow_nan=False) if extras else "",
        "shard_index": int(shard_index),
        "scoring_error": scoring_error,
    }


def write_trajectories_table(
    predictions: Mapping[str, Any],
    out_path: Path,
    *,
    shard_index: int = 0,
    num_shards: int = 1,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Atomically write predicted trajectories to Parquet (when pyarrow is installed) or JSONL."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [_to_row(token, predictions[token], shard_index) for token in sorted(predictions.keys())]

    use_parquet = path.suffix.lower() == ".parquet"
    if use_parquet and not _has_pyarrow():
        path = path.with_suffix(".jsonl")
        use_parquet = False

    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        if use_parquet:
            import pyarrow as pa
            import pyarrow.parquet as pq

            schema = pa.schema([
                ("token", pa.string()),
                ("num_poses", pa.int32()),
                ("pose_dim", pa.int32()),
                ("pred_traj_json", pa.string()),
                ("extras_json", pa.string()),
                ("shard_index", pa.int32()),
                ("scoring_error", pa.string()),
            ])
            columns = {field.name: [r[field.name] for r in rows] for field in schema}
            meta = {
                b"shard_index": str(shard_index).encode("utf-8"),
                b"num_shards": str(num_shards).encode("utf-8"),
                b"num_rows": str(len(rows)).encode("utf-8"),
            }
            if metadata:
                meta[b"eval_metadata"] = json.dumps(dict(metadata), sort_keys=True).encode("utf-8")
            pq.write_table(pa.table(columns, schema=schema.with_metadata(meta)), tmp)
        else:
            with open(tmp, "w", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return path


def read_trajectories_table(path: Path) -> List[Dict[str, Any]]:
    """Read trajectory shard rows from either `.parquet` or `.jsonl`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"trajectory shard file not found: {p}")
    if p.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(p).to_pylist()
    rows: List[Dict[str, Any]] = []
    with open(p, encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise ValueError(f"corrupt JSONL trajectory row at {p}:{line_no}: {exc}") from exc
    return rows


def merge_and_verify_shards(
    shard_paths: Sequence[Path],
    *,
    expected_num_scenes: Optional[int] = None,
    expected_tokens: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Merge trajectory shards with zero tolerance for scoring errors, duplicates, or missing scenes."""
    if not shard_paths:
        raise ValueError("merge_and_verify_shards requires at least one shard path")
    merged: Dict[str, Any] = {}
    scoring_errors: List[Tuple[str, str]] = []
    for path in shard_paths:
        for row in read_trajectories_table(Path(path)):
            token = str(row.get("token") or "")
            if not token:
                raise RuntimeError(f"empty token in trajectory shard {path}")
            err = str(row.get("scoring_error") or "").strip()
            if err:
                scoring_errors.append((token, err))
                continue
            if token in merged:
                raise RuntimeError(f"duplicate token {token!r} across evaluation shards ({path})")
            traj = np.asarray(json.loads(row["pred_traj_json"]), dtype=np.float32)
            if traj.ndim != 2 or not np.isfinite(traj).all():
                raise RuntimeError(f"non-finite or malformed trajectory for token {token!r} in {path}")
            extras_raw = row.get("extras_json") or ""
            if extras_raw:
                extras = json.loads(extras_raw)
                item = {"pred_traj": traj}
                for k, v in extras.items():
                    item[k] = _deserialize_extra_value(k, v, token)
                merged[token] = item
            else:
                merged[token] = traj

    if scoring_errors:
        preview = "; ".join(f"{tok}: {msg}" for tok, msg in scoring_errors[:5])
        raise RuntimeError(
            f"zero-tolerance coverage failure: {len(scoring_errors)} scene(s) had scoring_error ({preview})"
        )
    if expected_tokens is not None:
        wanted = set(map(str, expected_tokens))
        actual = set(merged.keys())
        if actual != wanted:
            missing = sorted(wanted - actual)
            extra = sorted(actual - wanted)
            raise RuntimeError(
                f"shard scene coverage mismatch: {len(missing)} missing (e.g. {missing[:3]}), "
                f"{len(extra)} extra (e.g. {extra[:3]})"
            )
    if expected_num_scenes is not None and len(merged) != int(expected_num_scenes):
        raise RuntimeError(f"shard coverage mismatch: merged {len(merged)} scenes, expected {int(expected_num_scenes)}")
    return merged
