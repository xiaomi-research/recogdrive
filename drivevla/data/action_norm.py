"""Compute and validate (x, y, heading) trajectory action normalization bounds for a cache split.

Works with Waymo E2E / PhysicalAI caches (<cache>/<split>/*/targets.gz) and NAVSIM caches
(<cache>/*/*/trajectory_target.gz). Prints ready-to-paste Hydra overrides for
agent.action_norm_min / agent.action_norm_max and reports any samples exceeding the default bounds.
"""

import argparse
import gzip
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from drivevla.models.recogdrive.diffusion_planner import (
    WAYPOINT_NORM_MAX,
    WAYPOINT_NORM_MAX_5S,
    WAYPOINT_NORM_MIN,
    WAYPOINT_NORM_MIN_5S,
)


def _extract_trajectory_array(payload: object) -> Optional[np.ndarray]:
    if not isinstance(payload, dict) or "trajectory" not in payload:
        return None
    traj = payload["trajectory"]
    arr = traj.detach().cpu().numpy() if torch.is_tensor(traj) else np.asarray(traj)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 3 or arr.shape[0] == 0:
        return None
    return arr[:, :3]


def _load_trajectory(path: Path) -> Optional[np.ndarray]:
    with gzip.open(path, "rb") as stream:
        payload = pickle.load(stream)
    return _extract_trajectory_array(payload)


def _iter_trajectories(cache: Path, split: Optional[str]):
    from drivevla.data.lmdb_store import LMDBShardReader, is_lmdb_split

    root = (cache / split) if split else cache
    if not root.is_dir():
        raise FileNotFoundError(f"Cache directory not found: {root}")
    if is_lmdb_split(root):
        reader = LMDBShardReader(root)
        try:
            for token in reader.tokens:
                _, targets, _, _ = reader.read_sample(token, decode_images=False)
                yield _extract_trajectory_array(targets)
        finally:
            reader.close()
        return
    files = sorted(root.glob("*/targets.gz"))
    if not files:
        files = sorted(root.rglob("trajectory_target.gz"))
    if not files:
        files = sorted(root.rglob("targets.gz"))
    if not files:
        raise FileNotFoundError(f"No targets.gz, trajectory_target.gz, or LMDB shards found under {root}")
    for path in files:
        yield _load_trajectory(path)


def compute_action_norm_stats(
    cache: Path,
    split: Optional[str] = None,
    margin: float = 0.05,
    poses: Optional[int] = None,
    interval_s: float = 0.5,
) -> Dict[str, object]:
    """Scan cached target trajectories and return observed bounds, padded overrides, and clipping check."""
    if margin < 0:
        raise ValueError(f"margin must be non-negative, got {margin}")
    lo = np.full(3, np.inf, dtype=np.float64)
    hi = np.full(3, -np.inf, dtype=np.float64)
    samples = 0
    observed_poses = None
    out_of_default = 0
    default_lo = None
    default_hi = None

    for arr in _iter_trajectories(Path(cache), split):
        if arr is None or not np.all(np.isfinite(arr)):
            continue
        if poses is not None:
            if arr.shape[0] < poses:
                continue
            arr = arr[:poses]
        if observed_poses is None:
            observed_poses = int(arr.shape[0])
            horizon_s = observed_poses * float(interval_s)
            default_lo = np.asarray(WAYPOINT_NORM_MIN_5S if horizon_s > 4.0 + 1e-6 else WAYPOINT_NORM_MIN, dtype=np.float64)
            default_hi = np.asarray(WAYPOINT_NORM_MAX_5S if horizon_s > 4.0 + 1e-6 else WAYPOINT_NORM_MAX, dtype=np.float64)
        sample_min = arr.min(axis=0)
        sample_max = arr.max(axis=0)
        lo = np.minimum(lo, sample_min)
        hi = np.maximum(hi, sample_max)
        if np.any(sample_min < default_lo) or np.any(sample_max > default_hi):
            out_of_default += 1
        samples += 1

    if samples == 0:
        raise ValueError(f"No valid 3D trajectory tensors found under {cache} (split={split!r})")

    span = np.maximum(hi - lo, 1e-3)
    pad = span * float(margin)
    rec_min = [round(float(v), 4) for v in (lo - pad)]
    rec_max = [round(float(v), 4) for v in (hi + pad)]
    # Clamp heading recommendation into [-pi, pi] when observed headings are within [-pi, pi].
    if lo[2] >= -np.pi - 1e-4 and hi[2] <= np.pi + 1e-4:
        rec_min[2] = round(float(max(-np.pi, lo[2] - pad[2])), 4)
        rec_max[2] = round(float(min(np.pi, hi[2] + pad[2])), 4)

    return {
        "samples": samples,
        "poses": observed_poses,
        "horizon_s": round(float(observed_poses) * float(interval_s), 4),
        "observed_min": [round(float(v), 4) for v in lo],
        "observed_max": [round(float(v), 4) for v in hi],
        "action_norm_min": rec_min,
        "action_norm_max": rec_max,
        "default_min": [round(float(v), 4) for v in default_lo],
        "default_max": [round(float(v), 4) for v in default_hi],
        "samples_exceeding_default": out_of_default,
        "hydra_overrides": [
            f"agent.action_norm_min=[{','.join(str(v) for v in rec_min)}]",
            f"agent.action_norm_max=[{','.join(str(v) for v in rec_max)}]",
        ],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path, help="Cache root directory.")
    parser.add_argument("--split", default=None, help="Optional split subdirectory (e.g. training, train, val).")
    parser.add_argument("--margin", type=float, default=0.05, help="Relative padding margin on each side (default: 0.05).")
    parser.add_argument("--poses", type=int, default=None, help="Optional leading pose count (e.g. 10 for 5 s at 2 Hz).")
    parser.add_argument("--interval", type=float, default=0.5, help="Pose interval in seconds (default: 0.5).")
    parser.add_argument("--write-json", type=Path, default=None, help="Optional path to save stats JSON.")
    args = parser.parse_args(argv)

    stats = compute_action_norm_stats(
        args.cache, split=args.split, margin=args.margin, poses=args.poses, interval_s=args.interval
    )
    rendered = json.dumps(stats, indent=2)
    if args.write_json is not None:
        args.write_json.parent.mkdir(parents=True, exist_ok=True)
        args.write_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
