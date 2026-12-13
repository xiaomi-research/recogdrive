"""Vectorized pure-NumPy physical plausibility filter for offline driving data conversion.

Rejects corrupted localization/map frames before caching (opt-in, default-off):
  - non-finite coordinates or timestamps,
  - non-increasing timestamps (dt <= min_dt_s),
  - localization speed jumps (> max_speed_mps, default 55 m/s),
  - sharp route heading kinks (> max_route_kink_deg, default 45 deg) within
    the forward lookahead window (default 60 m).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class PlausibilityConfig:
    max_speed_mps: float = 55.0
    max_route_kink_deg: float = 45.0
    route_lookahead_m: float = 60.0
    min_dt_s: float = 1e-6
    min_segment_m: float = 0.5


def _has_route_kink(polyline_xy: np.ndarray, cfg: PlausibilityConfig) -> bool:
    pts = np.asarray(polyline_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) < 3:
        return False
    xy = pts[:, :2]
    if not np.isfinite(xy).all():
        return True
    segs = np.diff(xy, axis=0)
    seg_lens = np.linalg.norm(segs, axis=1)
    cum_arc = np.cumsum(seg_lens)
    end_seg = min(int(np.searchsorted(cum_arc, cfg.route_lookahead_m, side="right")) + 1, len(segs))
    segs = segs[:end_seg]
    seg_lens = seg_lens[:end_seg]
    valid = seg_lens >= cfg.min_segment_m
    if int(np.count_nonzero(valid)) < 2:
        return False
    valid_segs = segs[valid]
    headings = np.arctan2(valid_segs[:, 1], valid_segs[:, 0])
    d_yaw = (np.diff(headings) + math.pi) % (2.0 * math.pi) - math.pi
    return bool(np.any(np.abs(d_yaw) > math.radians(cfg.max_route_kink_deg)))


def check_sequence_plausibility(
    timestamps_s: Sequence[float],
    xy_positions: Any,
    *,
    routes_xy: Optional[Sequence[Optional[Any]]] = None,
    config: Optional[PlausibilityConfig] = None,
) -> Dict[str, Any]:
    """Vectorized sequence filter returning per-frame boolean mask and structured drop statistics."""
    cfg = config or PlausibilityConfig()
    ts = np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
    xy = np.asarray(xy_positions, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] < 2 or len(xy) != len(ts):
        raise ValueError(f"xy_positions shape {xy.shape} does not match timestamps length {len(ts)}")
    n = len(ts)
    valid = np.ones(n, dtype=bool)
    reasons = {"non_finite": 0, "non_increasing_timestamp": 0, "speed_jump": 0, "route_kink": 0}
    if n == 0:
        return {"valid_mask": valid, "stats": {"total": 0, "kept": 0, "dropped": 0, "reasons": reasons}}

    finite_mask = np.isfinite(ts) & np.all(np.isfinite(xy[:, :2]), axis=1)
    reasons["non_finite"] = int(np.count_nonzero(~finite_mask))
    valid &= finite_mask

    if n >= 2:
        dt = np.diff(ts)
        pair_finite = finite_mask[:-1] & finite_mask[1:]
        non_inc = pair_finite & (dt <= cfg.min_dt_s)
        bad_ts_idx = np.zeros(n, dtype=bool)
        bad_ts_idx[1:] = non_inc
        reasons["non_increasing_timestamp"] = int(np.count_nonzero(bad_ts_idx))
        valid &= ~bad_ts_idx

        step_dist = np.linalg.norm(np.diff(xy[:, :2], axis=0), axis=1)
        safe_dt = np.where(dt > cfg.min_dt_s, dt, 1.0)
        speed = np.where(pair_finite & (dt > cfg.min_dt_s), step_dist / safe_dt, 0.0)
        bad_speed_idx = np.zeros(n, dtype=bool)
        bad_speed_idx[1:] = pair_finite & (dt > cfg.min_dt_s) & (speed > cfg.max_speed_mps)
        reasons["speed_jump"] = int(np.count_nonzero(bad_speed_idx))
        valid &= ~bad_speed_idx

    if routes_xy is not None:
        if len(routes_xy) != n:
            raise ValueError(f"routes_xy length {len(routes_xy)} must match sequence length {n}")
        kink_count = 0
        for idx, route in enumerate(routes_xy):
            if route is not None and _has_route_kink(np.asarray(route, dtype=np.float64), cfg):
                kink_count += 1
                valid[idx] = False
        reasons["route_kink"] = kink_count

    kept = int(np.count_nonzero(valid))
    return {
        "valid_mask": valid,
        "stats": {"total": n, "kept": kept, "dropped": n - kept, "reasons": reasons},
    }


def check_sample_plausibility(
    future_xy: Any,
    pose_interval_s: float,
    *,
    history_xy: Optional[Any] = None,
    route_xy: Optional[Any] = None,
    trajectory_mask: Optional[Any] = None,
    config: Optional[PlausibilityConfig] = None,
) -> Tuple[bool, List[str]]:
    """Single-sample plausibility check for offline converters (returns `(is_valid, reasons)`)."""
    cfg = config or PlausibilityConfig()
    reasons: List[str] = []
    if pose_interval_s <= cfg.min_dt_s or not math.isfinite(float(pose_interval_s)):
        return False, ["non_increasing_timestamp"]

    fut = np.asarray(future_xy, dtype=np.float64)
    if fut.ndim != 2 or fut.shape[1] < 2:
        return False, ["non_finite"]
    if trajectory_mask is not None:
        mask = np.asarray(trajectory_mask, dtype=np.float64).reshape(-1) > 0.5
        fut = fut[: len(mask)][mask]
    if len(fut) > 0:
        if not np.isfinite(fut[:, :2]).all():
            reasons.append("non_finite")
        else:
            pts = np.vstack((np.zeros((1, 2), dtype=np.float64), fut[:, :2]))
            speeds = np.linalg.norm(np.diff(pts, axis=0), axis=1) / float(pose_interval_s)
            if bool(np.any(speeds > cfg.max_speed_mps)):
                reasons.append("speed_jump")

    if history_xy is not None:
        hist = np.asarray(history_xy, dtype=np.float64)
        if hist.ndim == 2 and hist.shape[1] >= 2 and len(hist) >= 2:
            if not np.isfinite(hist[:, :2]).all():
                if "non_finite" not in reasons:
                    reasons.append("non_finite")
            else:
                h_speeds = np.linalg.norm(np.diff(hist[:, :2], axis=0), axis=1) / float(pose_interval_s)
                if bool(np.any(h_speeds > cfg.max_speed_mps)) and "speed_jump" not in reasons:
                    reasons.append("speed_jump")

    if route_xy is not None:
        r_pts = np.asarray(route_xy, dtype=np.float64)
        if r_pts.ndim == 2 and r_pts.shape[1] >= 2 and len(r_pts) >= 2:
            anchored = np.vstack((np.zeros((1, 2), dtype=np.float64), r_pts[:, :2]))
            if _has_route_kink(anchored, cfg):
                reasons.append("route_kink")

    return (len(reasons) == 0), reasons


def write_plausibility_report(stats: Dict[str, Any], path: Path) -> Path:
    """Atomically write physical plausibility filter statistics as JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as stream:
            json.dump(stats, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(tmp), str(out))
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return out
