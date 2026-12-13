"""Tests for physical camera geometry rectification (f-theta fisheye and Brown-Conrady pinhole)."""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import yaml

from drivevla.data.camera_rectification import (
    CANONICAL_FRONT_TARGET,
    FThetaIntrinsics,
    FThetaRectifier,
    PinholeIntrinsics,
    PinholeRectifier,
    RectifierRegistry,
    VirtualCameraTarget,
    _apply_brown_conrady,
    _distortion_vector,
    load_rectification_config,
)


def _synthetic_smooth_scene(height: int, width: int) -> np.ndarray:
    y = np.linspace(0.0, 255.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 255.0, width, dtype=np.float32)[None, :]
    r = np.broadcast_to(x, (height, width))
    g = np.broadcast_to(y, (height, width))
    b = 0.5 * (r + g)
    return np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)


def test_pinhole_identity_rectification_is_exact():
    w, h = 160, 90
    target = VirtualCameraTarget.from_fov(w, h, hfov_deg=60.0)
    src = PinholeIntrinsics(width=w, height=h, fx=target.fx, fy=target.fy, cx=target.cx, cy=target.cy)
    rectifier = PinholeRectifier(src, target)

    img = _synthetic_smooth_scene(h, w)
    out = rectifier.rectify(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.array_equal(out, img)

    # PIL Image interface preserves type and pixel values identically.
    pil_in = Image.fromarray(img)
    pil_out = rectifier.rectify(pil_in)
    assert isinstance(pil_out, Image.Image)
    assert np.array_equal(np.asarray(pil_out), img)


def test_pinhole_undistortion_recovers_distorted_coordinates():
    w, h = 128, 96
    fx = fy = 110.0
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    radial = (-0.22, 0.06)
    tangential = (0.002, -0.001)
    src = PinholeIntrinsics(width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy, radial=radial, tangential=tangential)
    target = VirtualCameraTarget(width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy)
    rectifier = PinholeRectifier(src, target)

    # Verify the precomputed remap table projects a known undistorted ray (nx, ny) to the exact distorted source pixel.
    dist = _distortion_vector(radial, tangential)
    u_test, v_test = 90, 60
    nx, ny = (u_test - cx) / fx, (v_test - cy) / fy
    xd, yd = _apply_brown_conrady(np.array(nx), np.array(ny), dist)
    expected_x = float(fx * xd + cx)
    expected_y = float(fy * yd + cy)
    assert rectifier._map_x[v_test, u_test] == pytest.approx(expected_x, abs=1e-4)
    assert rectifier._map_y[v_test, u_test] == pytest.approx(expected_y, abs=1e-4)


def test_ftheta_rectifier_matches_fisheye_projection_and_overscan():
    w, h = 160, 120
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    # Synthetic f-theta fisheye: r(theta) = 95 * theta - 4 * theta^3
    src = FThetaIntrinsics(width=w, height=h, cx=cx, cy=cy, fw_poly=(0.0, 95.0, 0.0, -4.0))
    target = VirtualCameraTarget.from_fov(w, h, hfov_deg=70.0)
    rectifier = FThetaRectifier(src, target)

    # Check exact forward ray -> f-theta pixel mapping at an off-axis point.
    u, v = 120, 40
    rx, ry = (u - target.cx) / target.fx, (v - target.cy) / target.fy
    theta = math.atan2(math.hypot(rx, ry), 1.0)
    r_expected = 95.0 * theta - 4.0 * (theta ** 3)
    norm_xy = math.hypot(rx, ry)
    assert rectifier._map_x[v, u] == pytest.approx(cx + rx / norm_xy * r_expected, abs=1e-4)
    assert rectifier._map_y[v, u] == pytest.approx(cy + ry / norm_xy * r_expected, abs=1e-4)

    img = _synthetic_smooth_scene(h, w)
    out = rectifier.rectify(img)
    assert out.shape == (h, w, 3) and out.dtype == np.uint8
    # Center pixel maps to center of source image unchanged.
    assert np.allclose(out[h // 2, w // 2].astype(float), img[h // 2, w // 2].astype(float), atol=1.5)

    # Overscan + target pinhole re-distortion keeps output shape exact.
    distorted_target = VirtualCameraTarget.from_fov(w, h, hfov_deg=70.0, radial=(-0.15, 0.02))
    rect_dist = FThetaRectifier(src, distorted_target)
    out_dist = rect_dist.rectify(img)
    assert out_dist.shape == (h, w, 3)


def test_rectifier_registry_lru_and_yaml_json_config_loading(tmp_path: Path):
    reg = RectifierRegistry(max_entries=2)
    t1 = VirtualCameraTarget.from_fov(64, 48, hfov_deg=60.0)
    s1 = FThetaIntrinsics(width=64, height=48, cx=31.5, cy=23.5, fw_poly=(0.0, 40.0))
    s2 = FThetaIntrinsics(width=64, height=48, cx=31.5, cy=23.5, fw_poly=(0.0, 45.0))
    s3 = FThetaIntrinsics(width=64, height=48, cx=31.5, cy=23.5, fw_poly=(0.0, 50.0))

    r1 = reg.get(s1, t1)
    assert reg.get(s1, t1) is r1
    _ = reg.get(s2, t1)
    _ = reg.get(s3, t1)
    assert len(reg._cache) == 2

    cfg_payload = {
        "default_target": {"width": 96, "height": 54, "hfov_deg": 60.0},
        "cameras": {
            "camera_front_wide_120fov": {
                "model": "ftheta",
                "source": {"width": 96, "height": 54, "cx": 47.5, "cy": 26.5, "fw_poly": [0.0, 55.0]},
            },
            "front_pinhole": {
                "model": "pinhole",
                "source": {"width": 96, "height": 54, "fx": 80.0, "fy": 80.0, "radial": [-0.1, 0.01]},
            },
        },
    }
    yaml_path = tmp_path / "rect.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg_payload), encoding="utf-8")
    loaded_yaml = load_rectification_config(yaml_path)
    assert isinstance(loaded_yaml["camera_front_wide_120fov"], FThetaRectifier)
    assert isinstance(loaded_yaml["front_pinhole"], PinholeRectifier)

    json_path = tmp_path / "rect.json"
    json_path.write_text(json.dumps(cfg_payload), encoding="utf-8")
    loaded_json = load_rectification_config(json_path)
    assert set(loaded_json) == set(loaded_yaml)
    assert CANONICAL_FRONT_TARGET.width == 1920 and CANONICAL_FRONT_TARGET.height == 1080
