"""Lightweight, zero-GUI driving VLA visualization:
  1. Day-0 calibration back-projection check (`render_calib_check`) — project 3D boxes, map polylines,
     and ego trajectories onto camera images via `(K, ego2cam)` to verify geometry in seconds.
  2. Headless Worst-K failure-case HTML dashboard (`generate_worst_k_html`) — pure PIL + static HTML
     ranking worst scenes with stitched multi-camera + BEV overlays and per-scene metrics.
  3. Optional Rerun `.rrd` export (`export_rerun_rrd`) — activated only when `rerun-sdk` is installed.
"""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw


def _ensure_rgb_pil(image: Union[Image.Image, np.ndarray, str, Path]) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB").copy()
    if isinstance(image, (str, Path)):
        with Image.open(Path(image)) as pil:
            return pil.convert("RGB").copy()
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return Image.fromarray(arr[..., :3].astype(np.uint8), mode="RGB")
    raise ValueError(f"Unsupported image input of type {type(image).__name__}")


def project_points_to_image(
    points_ego: np.ndarray,
    K: np.ndarray,
    ego2cam: np.ndarray,
    *,
    min_depth_m: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project `(N, 3)` ego-frame points into `(N, 2)` image pixel coordinates and valid front-of-camera mask."""
    pts = np.asarray(points_ego, dtype=np.float64).reshape(-1, 3)
    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    T_mat = np.asarray(ego2cam, dtype=np.float64).reshape(4, 4)
    cam = pts @ T_mat[:3, :3].T + T_mat[:3, 3]
    z = cam[:, 2]
    valid = np.isfinite(cam).all(axis=1) & (z > float(min_depth_m))
    safe_z = np.where(valid, z, 1.0)
    proj = (cam / safe_z[:, None]) @ K_mat.T
    return proj[:, :2], valid


def _box_3d_corners(box: Sequence[float]) -> np.ndarray:
    """Return `(8, 3)` corners of an ego-frame 3D box `[x, y, z, l, w, h, yaw]`."""
    x, y, z, l, w, h, yaw = [float(v) for v in box[:7]]
    hl, hw, hh = 0.5 * l, 0.5 * w, 0.5 * h
    local = np.array([
        [+hl, +hw, -hh], [+hl, -hw, -hh], [-hl, -hw, -hh], [-hl, +hw, -hh],
        [+hl, +hw, +hh], [+hl, -hw, +hh], [-hl, -hw, +hh], [-hl, +hw, +hh],
    ], dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return local @ rot.T + np.array([x, y, z], dtype=np.float64)


_BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def render_calib_check(
    image: Union[Image.Image, np.ndarray, str, Path],
    K: np.ndarray,
    ego2cam: np.ndarray,
    *,
    trajectory: Optional[np.ndarray] = None,
    boxes_3d: Optional[np.ndarray] = None,
    map_polylines: Optional[Sequence[np.ndarray]] = None,
    ground_z: float = 0.0,
    out_path: Optional[Path] = None,
) -> Image.Image:
    """Overlay ego-frame trajectory, 3D boxes, and map polylines onto a camera frame via `(K, ego2cam)`."""
    canvas = _ensure_rgb_pil(image)
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size

    def _in_bounds(u: float, v: float) -> bool:
        return -0.25 * w <= u <= 1.25 * w and -0.25 * h <= v <= 1.25 * h

    if map_polylines:
        for line in map_polylines:
            pts = np.asarray(line, dtype=np.float64)
            if pts.ndim != 2 or len(pts) < 2:
                continue
            pts3 = pts[:, :3] if pts.shape[1] >= 3 else np.column_stack([pts[:, :2], np.full(len(pts), ground_z)])
            uv, valid = project_points_to_image(pts3, K, ego2cam)
            for i in range(len(uv) - 1):
                if valid[i] and valid[i + 1] and _in_bounds(*uv[i]) and _in_bounds(*uv[i + 1]):
                    draw.line([tuple(uv[i]), tuple(uv[i + 1])], fill=(60, 180, 255), width=2)

    if boxes_3d is not None and len(boxes_3d) > 0:
        for box in np.asarray(boxes_3d, dtype=np.float64).reshape(-1, 7):
            corners = _box_3d_corners(box)
            uv, valid = project_points_to_image(corners, K, ego2cam)
            for a, b in _BOX_EDGES:
                if valid[a] and valid[b] and _in_bounds(*uv[a]) and _in_bounds(*uv[b]):
                    draw.line([tuple(uv[a]), tuple(uv[b])], fill=(255, 190, 40), width=2)

    if trajectory is not None and len(trajectory) > 0:
        traj = np.asarray(trajectory, dtype=np.float64)
        pts3 = np.column_stack([traj[:, 0], traj[:, 1], np.full(len(traj), ground_z)])
        uv, valid = project_points_to_image(pts3, K, ego2cam)
        prev = None
        for idx, (pt, ok) in enumerate(zip(uv, valid)):
            if not ok or not _in_bounds(*pt):
                prev = None
                continue
            u, v = float(pt[0]), float(pt[1])
            if prev is not None:
                draw.line([prev, (u, v)], fill=(40, 230, 90), width=3)
            draw.ellipse([u - 4, v - 4, u + 4, v + 4], fill=(40, 230, 90), outline=(10, 80, 30))
            prev = (u, v)

    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out)
    return canvas


def render_bev_panel(
    *,
    history: Optional[np.ndarray] = None,
    gt_traj: Optional[np.ndarray] = None,
    pred_traj: Optional[np.ndarray] = None,
    sample_fan: Optional[Sequence[np.ndarray]] = None,
    boxes_3d: Optional[np.ndarray] = None,
    map_polylines: Optional[Sequence[np.ndarray]] = None,
    x_range: Tuple[float, float] = (-12.0, 52.0),
    y_range: Tuple[float, float] = (-24.0, 24.0),
    size: Tuple[int, int] = (440, 440),
    title: str = "",
) -> Image.Image:
    """Fast pure-PIL bird's-eye view panel (x forward up, y left -> left) for headless cluster reporting."""
    w, h = int(size[0]), int(size[1])
    img = Image.new("RGB", (w, h), (18, 22, 28))
    draw = ImageDraw.Draw(img)

    def _to_px(x: float, y: float) -> Tuple[float, float]:
        # Ego +y is left, so pixel u increases to the right as -y increases.
        u = (-y - y_range[0]) / max(y_range[1] - y_range[0], 1e-6) * (w - 1)
        v = (x_range[1] - x) / max(x_range[1] - x_range[0], 1e-6) * (h - 1)
        return u, v

    # Subtle 10 m grid lines and ego footprint.
    for gx in range(int(math.ceil(x_range[0] / 10.0) * 10), int(x_range[1]) + 1, 10):
        draw.line([_to_px(gx, y_range[1]), _to_px(gx, y_range[0])], fill=(38, 44, 54), width=1)
    for gy in range(int(math.ceil(y_range[0] / 10.0) * 10), int(y_range[1]) + 1, 10):
        draw.line([_to_px(x_range[0], gy), _to_px(x_range[1], gy)], fill=(38, 44, 54), width=1)

    if map_polylines:
        for line in map_polylines:
            pts = np.asarray(line, dtype=np.float64)
            if pts.ndim == 2 and len(pts) >= 2:
                px = [_to_px(float(p[0]), float(p[1])) for p in pts]
                draw.line(px, fill=(75, 115, 160), width=1)

    if boxes_3d is not None and len(boxes_3d) > 0:
        for box in np.asarray(boxes_3d, dtype=np.float64).reshape(-1, 7):
            corners = _box_3d_corners(box)[:4]
            poly = [_to_px(float(c[0]), float(c[1])) for c in corners]
            draw.polygon(poly, outline=(255, 195, 65))

    def _draw_track(arr: Optional[np.ndarray], color: Tuple[int, int, int], width: int = 3, radius: int = 3):
        if arr is None:
            return
        pts = np.asarray(arr, dtype=np.float64)
        if pts.ndim != 2 or len(pts) == 0 or pts.shape[1] < 2:
            return
        px = [_to_px(float(p[0]), float(p[1])) for p in pts if np.isfinite(p[:2]).all()]
        if len(px) >= 2:
            draw.line(px, fill=color, width=width)
        for u, v in px:
            draw.ellipse([u - radius, v - radius, u + radius, v + radius], fill=color)

    if sample_fan:
        for traj in sample_fan:
            _draw_track(np.asarray(traj, dtype=np.float64), (110, 145, 220), width=1, radius=1)
    _draw_track(history, (150, 155, 165), width=2, radius=2)
    _draw_track(gt_traj, (60, 215, 110), width=3, radius=3)
    _draw_track(pred_traj, (245, 85, 85), width=3, radius=3)

    # Ego bounding box (~4.6m x 2.0m centered at origin).
    ego_corners = _box_3d_corners([0.0, 0.0, 0.0, 4.6, 2.0, 1.5, 0.0])[:4]
    draw.polygon([_to_px(float(c[0]), float(c[1])) for c in ego_corners], outline=(240, 240, 250))

    if title:
        draw.text((8, 6), title[:60], fill=(235, 240, 245))
    draw.text((8, h - 18), "GT: green | Pred: red | Hist: gray", fill=(180, 188, 200))
    return img


def generate_worst_k_html(
    records: Sequence[Mapping[str, Any]],
    output_dir: Path,
    *,
    top_k: int = 20,
    sort_by: str = "score",
    ascending: bool = True,
    title: str = "ReCogDrive Worst-K Evaluation Triage",
) -> Path:
    """Render top-K worst scenes into side-by-side multi-cam + BEV PNGs and a static HTML report."""
    out = Path(output_dir)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    def _sort_key(rec: Mapping[str, Any]) -> float:
        val = rec.get(sort_by)
        if val is None and isinstance(rec.get("metrics"), Mapping):
            val = rec["metrics"].get(sort_by)
        try:
            f = float(val)
            return f if math.isfinite(f) else (float("-inf") if ascending else float("inf"))
        except (TypeError, ValueError):
            return float("inf") if ascending else float("-inf")

    ordered = sorted(records, key=_sort_key, reverse=not ascending)[: max(1, int(top_k))]
    rows_html: List[str] = []
    for rank_idx, rec in enumerate(ordered, 1):
        token = str(rec.get("token") or f"scene_{rank_idx:04d}")
        safe_name = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in token)
        bev = render_bev_panel(
            history=rec.get("history"),
            gt_traj=rec.get("gt_traj"),
            pred_traj=rec.get("pred_traj"),
            sample_fan=rec.get("sample_fan"),
            boxes_3d=rec.get("boxes_3d"),
            map_polylines=rec.get("map_polylines"),
            title=f"#{rank_idx} {token}",
        )
        panels: List[Image.Image] = []
        front_img = rec.get("front_image")
        if front_img is not None:
            cam = _ensure_rgb_pil(front_img)
            new_w = max(1, round(cam.width * bev.height / max(cam.height, 1)))
            panels.append(cam.resize((new_w, bev.height)))
        panels.append(bev)
        canvas = Image.new("RGB", (sum(p.width for p in panels), bev.height), (18, 22, 28))
        cursor = 0
        for p in panels:
            canvas.paste(p, (cursor, 0))
            cursor += p.width
        rel_img = f"images/{rank_idx:03d}_{safe_name}.png"
        canvas.save(out / rel_img)

        metrics = rec.get("metrics") if isinstance(rec.get("metrics"), Mapping) else {}
        metric_str = ", ".join(
            f"<b>{html.escape(str(k))}</b>={float(v):.4g}"
            for k, v in metrics.items()
            if isinstance(v, (int, float)) and math.isfinite(float(v))
        )
        violations = rec.get("violations") or []
        viol_html = " ".join(
            f"<span class='badge'>{html.escape(str(v))}</span>" for v in violations
        )
        note = html.escape(str(rec.get("reasoning_text") or rec.get("command") or ""))
        rows_html.append(
            "<div class='card'>"
            f"<h3>#{rank_idx} — <code>{html.escape(token)}</code> {viol_html}</h3>"
            f"<p class='meta'>{metric_str or 'no scalar metrics'} {(' | ' + note) if note else ''}</p>"
            f"<img src='{html.escape(rel_img)}' loading='lazy'/>"
            "</div>"
        )

    doc = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title>"
        "<style>"
        "body{font-family:system-ui,sans-serif;background:#0f1318;color:#e6edf3;margin:24px;}"
        ".card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:16px;margin-bottom:18px;}"
        ".card img{max-width:100%;height:auto;border-radius:4px;border:1px solid #30363d;}"
        ".meta{color:#9da7b3;font-size:14px;margin:6px 0 12px;}"
        ".badge{background:#da3633;color:#fff;padding:2px 8px;border-radius:10px;font-size:12px;margin-left:6px;}"
        "</style></head><body>"
        f"<h1>{html.escape(title)}</h1>"
        f"<p class='meta'>Showing {len(ordered)} of {len(records)} scenes sorted by <code>{html.escape(sort_by)}</code> "
        f"({'ascending' if ascending else 'descending'}).</p>"
        + "\n".join(rows_html)
        + "</body></html>\n"
    )
    report_path = out / "report.html"
    report_path.write_text(doc, encoding="utf-8")
    return report_path


def generate_eval_report(summary_dir: Union[Path, Mapping[str, Any]], out_path: Path) -> Path:
    """Render an evaluation `summary.json` directory or dict into a self-contained static `report.html`."""
    import json

    if isinstance(summary_dir, Mapping):
        summary = dict(summary_dir)
    else:
        summary_file = Path(summary_dir) / "summary.json"
        summary = json.loads(summary_file.read_text(encoding="utf-8"))

    rows = []
    for bench, metrics in sorted((summary.get("aggregate_mean_std") or {}).items()):
        for metric_name, stats in sorted(metrics.items()):
            mean = stats.get("mean")
            std = stats.get("std")
            n = stats.get("n")
            rows.append(
                f"<tr><td>{html.escape(str(bench))}</td><td>{html.escape(str(metric_name))}</td>"
                f"<td>{float(mean):.4f}</td><td>{float(std):.4f}</td><td>{int(n)}</td></tr>"
            )
    err_items = "".join(f"<li><code>{html.escape(str(e))}</code></li>" for e in (summary.get("errors") or []))
    warn_items = "".join(f"<li>{html.escape(str(w))}</li>" for w in (summary.get("contract_warnings") or []))
    doc = (
        "<!doctype html><html><head><meta charset='utf-8'><title>DriveVLA Evaluation Report</title>"
        "<style>body{font-family:system-ui,sans-serif;background:#0f1318;color:#e6edf3;margin:24px;}"
        "table{border-collapse:collapse;width:100%;max-width:960px;margin:16px 0;}"
        "th,td{border:1px solid #30363d;padding:8px 12px;text-align:left;}th{background:#161b22;}</style></head><body>"
        "<h1>DriveVLA Evaluation Report</h1>"
        f"<p>Mode: <code>{html.escape(str(summary.get('mode', 'single')))}</code> | "
        f"Benchmarks: <code>{html.escape(', '.join(summary.get('benchmarks') or []))}</code> | "
        f"Checkpoints: {len(summary.get('checkpoints') or [])}</p>"
        "<table><thead><tr><th>Benchmark</th><th>Metric</th><th>Mean</th><th>Std</th><th>N</th></tr></thead>"
        f"<tbody>{''.join(rows) or '<tr><td colspan=5>No numeric metrics</td></tr>'}</tbody></table>"
        + (f"<h2>Contract Warnings</h2><ul>{warn_items}</ul>" if warn_items else "")
        + (f"<h2>Errors</h2><ul>{err_items}</ul>" if err_items else "")
        + "</body></html>\n"
    )
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(doc, encoding="utf-8")
    return target


def export_rerun_rrd(frames: Sequence[Mapping[str, Any]], out_path: Path, *, app_id: str = "drivevla") -> Path:
    """Optionally export synchronized multi-cam + 3D/BEV + scalar telemetry frames to a Rerun `.rrd` file."""
    try:
        import rerun as rr
    except ImportError as exc:
        raise ImportError(
            "Rerun `.rrd` export requires optional `rerun-sdk`. Install with `pip install rerun-sdk`."
        ) from exc

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rr.init(app_id, spawn=False)
    rr.save(str(target))
    for step, frame in enumerate(frames):
        rr.set_time_sequence("step", int(step))
        if "timestamp_s" in frame and frame["timestamp_s"] is not None:
            rr.set_time_seconds("timestamp_s", float(frame["timestamp_s"]))
        for view, img in (frame.get("cameras") or {}).items():
            rr.log(f"cameras/{view}", rr.Image(np.asarray(_ensure_rgb_pil(img))))
        for name, color in (("gt_traj", [60, 215, 110]), ("pred_traj", [245, 85, 85])):
            traj = frame.get(name)
            if traj is not None and len(traj) > 0:
                pts = np.asarray(traj, dtype=np.float32)
                pts3 = np.column_stack([pts[:, 0], pts[:, 1], np.zeros(len(pts), dtype=np.float32)])
                rr.log(f"ego/{name}", rr.LineStrips3D([pts3], colors=[color]))
        for scalar_key in ("speed_f32", "target_speed_f32", "min_ttc", "lane_offset"):
            val = frame.get(scalar_key)
            if val is not None and math.isfinite(float(val)):
                rr.log(f"telemetry/{scalar_key}", rr.Scalar(float(val)))
        if frame.get("reasoning_text"):
            rr.log("vlm/reasoning", rr.TextDocument(str(frame["reasoning_text"])))
    return target


def project_ego_points_to_camera(
    points_ego: np.ndarray,
    intrinsic: np.ndarray,
    sensor2ego: np.ndarray,
    image_hw: Tuple[int, int],
    *,
    min_depth: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """UniDriveVLA-compatible projection taking `sensor2ego` (inverted to `ego2cam`) and clipping to `image_hw=(H, W)`."""
    s2e = np.asarray(sensor2ego, dtype=np.float64).reshape(4, 4)
    ego2cam = np.linalg.inv(s2e)
    uv, valid = project_points_to_image(points_ego, intrinsic, ego2cam, min_depth_m=min_depth)
    h, w = int(image_hw[0]), int(image_hw[1])
    in_bounds = (uv[:, 0] >= 0.0) & (uv[:, 0] < float(w)) & (uv[:, 1] >= 0.0) & (uv[:, 1] < float(h))
    return uv, (valid & in_bounds)


def render_calibration_overlay(
    frame: Any,
    out_path: Path,
    *,
    ground_z: float = 0.0,
    cols: int = 3,
) -> Path:
    """UniDriveVLA-compatible multi-camera calibration overlay accepting a dict/VisFrame and writing `out_path`."""
    getter = (lambda k, d=None: frame.get(k, d)) if isinstance(frame, Mapping) else (lambda k, d=None: getattr(frame, k, d))
    raw_cams = getter("cameras") or []
    cam_entries: List[Dict[str, Any]] = []
    if isinstance(raw_cams, Mapping):
        for view, cam in raw_cams.items():
            if isinstance(cam, Mapping):
                cam_entries.append({"view": str(view), **cam})
            else:
                cam_entries.append({"view": str(view), "image": cam})
    else:
        for cam in raw_cams:
            if isinstance(cam, Mapping):
                cam_entries.append(dict(cam))
    traj = getter("pred_traj")
    if traj is None:
        traj = getter("gt_traj")
    boxes = getter("boxes_3d")
    if boxes is None:
        boxes = getter("gt_boxes_3d")
    map_polys = getter("map_polylines")

    panels: List[Image.Image] = []
    for cam in cam_entries:
        img_src = cam.get("image") if cam.get("image") is not None else cam.get("path")
        if img_src is None:
            continue
        K = cam.get("intrinsic") if cam.get("intrinsic") is not None else cam.get("K")
        ego2cam = cam.get("ego2cam")
        if ego2cam is None and cam.get("sensor2ego") is not None:
            ego2cam = np.linalg.inv(np.asarray(cam["sensor2ego"], dtype=np.float64).reshape(4, 4))
        if K is not None and ego2cam is not None:
            panel = render_calib_check(
                img_src, K, ego2cam,
                trajectory=traj, boxes_3d=boxes, map_polylines=map_polys, ground_z=ground_z,
            )
        else:
            panel = _ensure_rgb_pil(img_src)
        panels.append(panel)
    if not panels:
        raise ValueError("render_calibration_overlay requires at least one camera image")

    tile_w = max(p.width for p in panels)
    tile_h = max(p.height for p in panels)
    ncols = max(1, min(int(cols), len(panels)))
    nrows = math.ceil(len(panels) / ncols)
    grid = Image.new("RGB", (ncols * tile_w, nrows * tile_h), (18, 22, 28))
    for idx, panel in enumerate(panels):
        r, c = divmod(idx, ncols)
        resized = panel if panel.size == (tile_w, tile_h) else panel.resize((tile_w, tile_h))
        grid.paste(resized, (c * tile_w, r * tile_h))
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    grid.save(target)
    return target


def generate_html_report(
    frames: Sequence[Any],
    out_path: Path,
    *,
    title: str = "DriveVLA Evaluation Report",
    summary_metrics: Optional[Mapping[str, Any]] = None,
    worst_k: int = 20,
    stratified_k: int = 0,
) -> Path:
    """UniDriveVLA-compatible HTML report accepting a target file `out_path` and flexible frame/record schemas."""
    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(frames):
        getter = (lambda k, d=None: item.get(k, d)) if isinstance(item, Mapping) else (lambda k, d=None: getattr(item, k, d))
        rec: Dict[str, Any] = {
            "token": str(getter("token", f"scene_{idx:04d}")),
            "score": getter("score"),
            "metrics": dict(getter("metrics") or {}),
            "gt_traj": getter("gt_traj"),
            "pred_traj": getter("pred_traj"),
            "history": getter("history"),
            "sample_fan": getter("sample_fan") if getter("sample_fan") is not None else getter("sample_trajs_fan"),
            "violations": list(getter("violations") or getter("violation_flags") or ()),
            "reasoning_text": getter("reasoning_text", ""),
        }
        front = getter("front_image")
        if front is None:
            cams = getter("cameras") or []
            if isinstance(cams, Mapping) and cams:
                front = cams.get("front") or next(iter(cams.values()))
            elif isinstance(cams, Sequence) and cams:
                first_cam = cams[0]
                front = first_cam.get("image") or first_cam.get("path") if isinstance(first_cam, Mapping) else first_cam
        if front is not None:
            rec["front_image"] = front
        if rec["score"] is None:
            rec["score"] = float(rec["metrics"].get("score", rec["metrics"].get("epdms", -rec["metrics"].get("ade", 0.0))))
        normalized.append(rec)

    target = Path(out_path)
    out_dir = target if target.suffix.lower() != ".html" else target.parent
    generated = generate_worst_k_html(
        normalized,
        out_dir,
        top_k=max(1, int(worst_k) + int(stratified_k)),
        sort_by="score",
        ascending=True,
        title=title,
    )
    if target.suffix.lower() == ".html" and generated.resolve() != target.resolve():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(generated.read_text(encoding="utf-8"), encoding="utf-8")
        return target
    return generated
