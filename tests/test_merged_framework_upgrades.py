"""Tests for Option-A merged upgrades: local_mirror, plausibility, LMDB lazy decode,
runtime_ops, eval/sharding, tools/verify, tools/soup_checkpoints, and vis/report.py.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from PIL import Image
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drivevla.data.lmdb_store import LMDBShardReader, pack_gz_cache_to_lmdb
from drivevla.data.local_mirror import mirror_to_local
from drivevla.data.plausibility import (
    PlausibilityConfig,
    check_sample_plausibility,
    check_sequence_plausibility,
    write_plausibility_report,
)
from drivevla.eval.sharding import (
    ShardedDataset,
    merge_and_verify_shards,
    shard_indices,
    write_trajectories_table,
)
from drivevla.train.runtime_ops import StepWatchdog, available_cpu_count, enable_fault_diagnostics
from drivevla.vis.report import (
    export_rerun_rrd,
    generate_worst_k_html,
    project_points_to_image,
    render_bev_panel,
    render_calib_check,
)
from tools.verify import check_batch_parity, check_lmdb_vs_gz, main as verify_main

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _make_legacy_gz_split(split_dir: Path, num_samples: int = 3) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(num_samples):
        tok = f"scene_{idx:03d}"
        sample_dir = split_dir / tok
        sample_dir.mkdir(parents=True, exist_ok=True)
        front_path = sample_dir / "front.jpg"
        left_path = sample_dir / "left.jpg"
        Image.fromarray(np.full((24, 32, 3), fill_value=(idx * 30 + 20) % 255, dtype=np.uint8)).save(front_path, format="JPEG", quality=95)
        Image.fromarray(np.full((24, 32, 3), fill_value=(idx * 50 + 10) % 255, dtype=np.uint8)).save(left_path, format="JPEG", quality=95)
        features = {
            "history_trajectory": np.linspace(-1.5, 0.0, 12, dtype=np.float32).reshape(4, 3) + idx,
            "high_command_one_hot": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "status_feature": np.array([0.0, 1.0, 0.0, 0.0, 5.0 + idx, 0.0, 0.1, 0.0], dtype=np.float32),
            "camera_paths": [("front", str(front_path)), ("left", str(left_path))],
        }
        targets = {"trajectory": np.linspace(0.5, 4.0, 24, dtype=np.float32).reshape(8, 3) + idx * 0.25}
        eval_info = {"scene_idx": idx}
        with gzip.open(sample_dir / "features.gz", "wb") as stream:
            pickle.dump(features, stream)
        with gzip.open(sample_dir / "targets.gz", "wb") as stream:
            pickle.dump(targets, stream)
        with gzip.open(sample_dir / "eval.gz", "wb") as stream:
            pickle.dump(eval_info, stream)


def test_local_mirror_atomic_file_and_dir_copy(tmp_path: Path):
    src_file = tmp_path / "src" / "weights.bin"
    src_file.parent.mkdir(parents=True)
    src_file.write_bytes(b"hello-world-12345")
    mirror = tmp_path / "nvme"

    mirrored_1 = mirror_to_local(src_file, mirror)
    assert mirrored_1.is_file() and mirrored_1.read_bytes() == b"hello-world-12345"
    mirrored_2 = mirror_to_local(src_file, mirror)
    assert mirrored_2 == mirrored_1

    src_dir = tmp_path / "src_shard"
    src_dir.mkdir()
    (src_dir / "data.mdb").write_bytes(b"shard-payload")
    mirrored_dir = mirror_to_local(src_dir, mirror)
    assert (mirrored_dir / "data.mdb").read_bytes() == b"shard-payload"
    assert mirror_to_local(src_file, None) == src_file.resolve()


def test_plausibility_filters_and_report(tmp_path: Path):
    ts = [0.0, 0.5, 1.0, 0.9, 1.5, 2.0]  # idx 3 goes backward
    xy = [[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [11.0, 0.0], [100.0, 0.0], [105.0, 0.0]]  # idx 4 jumps >55 m/s
    routes = [
        [[0, 0], [5, 0], [10, 0]],
        [[0, 0], [5, 0], [5, 5]],  # 90 deg kink -> rejected
        None, None, None, None,
    ]
    res = check_sequence_plausibility(ts, xy, routes_xy=routes)
    mask = res["valid_mask"]
    assert mask.tolist() == [True, False, True, False, False, True]
    assert res["stats"]["reasons"]["non_increasing_timestamp"] == 1
    assert res["stats"]["reasons"]["speed_jump"] == 1
    assert res["stats"]["reasons"]["route_kink"] == 1

    ok, reasons = check_sample_plausibility([[3.0, 0.0], [6.0, 0.0]], 0.5)
    assert ok and reasons == []
    bad, reasons = check_sample_plausibility([[40.0, 0.0], [80.0, 0.0]], 0.5, config=PlausibilityConfig(max_speed_mps=55.0))
    assert not bad and "speed_jump" in reasons

    report_path = write_plausibility_report(res["stats"], tmp_path / "plausibility.json")
    assert json.loads(report_path.read_text(encoding="utf-8"))["kept"] == 3


def test_lmdb_lazy_view_decode_decoders_and_tools_verify(tmp_path: Path, capsys):
    pytest.importorskip("lmdb")
    gz_root = tmp_path / "gz_cache"
    lmdb_root = tmp_path / "lmdb_cache"
    _make_legacy_gz_split(gz_root / "training", num_samples=3)
    pack_gz_cache_to_lmdb(gz_root, lmdb_root, splits=["training"], shard_size=2, embed_images=True)

    # Gate 1 + LMDB-vs-GZ parity via tools/verify.py
    parity = check_lmdb_vs_gz(gz_root / "training", lmdb_root / "training", max_samples=3, decode_images=True, atol=0.0)
    assert parity.passed is True and parity.max_abs_diff == 0.0
    assert verify_main(["--check", "lmdb-vs-gz", "--gz-split", str(gz_root / "training"), "--lmdb-split", str(lmdb_root / "training")]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True

    # Lazy view selection decodes only requested cameras; cv2 decoder works cleanly.
    reader = LMDBShardReader(lmdb_root / "training", mirror_root=tmp_path / "nvme_mirror")
    try:
        feat_front, _, _, imgs_front = reader.read_sample("scene_000", views=["front"], image_decoder="pil")
        assert list(imgs_front.keys()) == ["front"] and "camera_paths" not in feat_front
        _, _, _, imgs_cv2 = reader.read_sample("scene_000", selected_views=["front"], image_decoder="cv2", image_output="pil")
        assert imgs_cv2["front"].size == (32, 24)
    finally:
        reader.close()

    # Batch parity catches tensor drift immediately.
    b1 = {"x": np.zeros((2, 3), dtype=np.float32)}
    b2 = {"x": np.zeros((2, 3), dtype=np.float32)}
    assert check_batch_parity(b1, b2).passed is True
    b2["x"][0, 0] = 0.1
    assert check_batch_parity(b1, b2, atol=0.0).passed is False


def test_runtime_ops_and_step_watchdog():
    assert isinstance(enable_fault_diagnostics(), bool)
    assert available_cpu_count() >= 1

    triggered = []
    wd = StepWatchdog(timeout_s=0.12, poll_interval_s=0.03, on_timeout=lambda step, phase, dt: triggered.append((step, phase)))
    with wd:
        wd.heartbeat(7, "train")
        time.sleep(0.22)
    assert triggered and triggered[0] == (7, "train")

    off = StepWatchdog(timeout_s=0.0)
    with off:
        off.heartbeat(1, "train")
    assert off.triggered_count == 0


def test_eval_sharding_and_zero_tolerance_merge(tmp_path: Path):
    parts = [shard_indices(10, i, 3) for i in range(3)]
    assert [idx for part in parts for idx in part] == list(range(10))

    ds = ShardedDataset(list(range(10)), shard_index=1, num_shards=3)
    assert len(ds) == 3 and ds[0] == 4

    s0 = write_trajectories_table(
        {"tok_a": np.zeros((8, 3), dtype=np.float32), "tok_b": np.ones((8, 3), dtype=np.float32)},
        tmp_path / "shard_0.jsonl",
        shard_index=0,
        num_shards=2,
    )
    s1 = write_trajectories_table(
        {"tok_c": {"pred_traj": np.full((8, 3), 2.0, dtype=np.float32), "route": np.zeros((4, 2), dtype=np.float32)}},
        tmp_path / "shard_1.jsonl",
        shard_index=1,
        num_shards=2,
    )
    merged = merge_and_verify_shards([s0, s1], expected_num_scenes=3, expected_tokens=["tok_a", "tok_b", "tok_c"])
    assert set(merged) == {"tok_a", "tok_b", "tok_c"}
    assert merged["tok_c"]["pred_traj"].shape == (8, 3)

    with pytest.raises(RuntimeError, match="duplicate token"):
        merge_and_verify_shards([s0, s0])
    with pytest.raises(RuntimeError, match="coverage mismatch"):
        merge_and_verify_shards([s0, s1], expected_num_scenes=4)

    bad = write_trajectories_table(
        {"tok_err": {"pred_traj": np.zeros((8, 3)), "scoring_error": "simulator crash"}},
        tmp_path / "shard_err.jsonl",
    )
    with pytest.raises(RuntimeError, match="scoring_error"):
        merge_and_verify_shards([bad])


def test_vis_calib_check_bev_and_worst_k_html(tmp_path: Path):
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    K = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera looks along ego +x: cam_z = ego_x, cam_x = -ego_y, cam_y = -ego_z
    ego2cam = np.array([
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 1.5],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    uv, valid = project_points_to_image(np.array([[10.0, 0.0, 0.0], [-5.0, 0.0, 0.0]]), K, ego2cam)
    assert valid.tolist() == [True, False]
    np.testing.assert_allclose(uv[0], [80.0, 75.0], atol=1e-6)

    calib_out = tmp_path / "calib.png"
    rendered = render_calib_check(
        img,
        K,
        ego2cam,
        trajectory=np.array([[5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [15.0, 0.5, 0.0]]),
        boxes_3d=np.array([[12.0, -1.0, 0.5, 4.5, 2.0, 1.6, 0.0]]),
        map_polylines=[np.array([[4.0, -2.0], [15.0, -2.0]])],
        out_path=calib_out,
    )
    assert calib_out.is_file() and np.asarray(rendered).sum() > 0

    bev = render_bev_panel(
        history=np.array([[-4.0, 0.0], [-2.0, 0.0], [0.0, 0.0]]),
        gt_traj=np.array([[3.0, 0.0], [6.0, 0.2]]),
        pred_traj=np.array([[3.0, -0.1], [6.0, 0.4]]),
        sample_fan=[np.array([[3.0, 0.1], [6.0, 0.6]])],
        title="bev_test",
    )
    assert bev.size == (440, 440)

    records = [
        {
            "token": "good_scene",
            "score": 0.95,
            "metrics": {"epdms": 0.95, "l2": 0.2},
            "front_image": img,
            "gt_traj": np.array([[3.0, 0.0], [6.0, 0.0]]),
            "pred_traj": np.array([[3.0, 0.0], [6.0, 0.1]]),
        },
        {
            "token": "bad_collision_scene",
            "score": 0.10,
            "metrics": {"epdms": 0.10, "l2": 3.5},
            "violations": ["at_fault_collision"],
            "reasoning_text": "failed to yield",
            "front_image": img,
            "gt_traj": np.array([[3.0, 0.0], [6.0, 0.0]]),
            "pred_traj": np.array([[3.0, 2.0], [6.0, 4.0]]),
        },
    ]
    report = generate_worst_k_html(records, tmp_path / "triage", top_k=2, sort_by="score", ascending=True)
    html_text = report.read_text(encoding="utf-8")
    assert report.is_file()
    assert html_text.index("bad_collision_scene") < html_text.index("good_scene")
    assert "at_fault_collision" in html_text

    if importlib.util.find_spec("rerun") is None:
        with pytest.raises(ImportError, match="rerun-sdk"):
            export_rerun_rrd([], tmp_path / "out.rrd")


def test_eval_templates_are_valid():
    odyssey = yaml.safe_load((ROOT / "configs/eval/odyssey_template.yaml").read_text(encoding="utf-8"))
    navsafe = yaml.safe_load((ROOT / "configs/eval/navsafe_template.yaml").read_text(encoding="utf-8"))
    assert "{agent_yaml}" in odyssey["evaluator"]["odyssey"]["simulator_command"]
    assert navsafe["evaluator"]["navsafe"]["policy_owned_by_simulator"] is True


def test_closedloop_searchpath_and_replay_logger_guards():
    closedloop_py = (ROOT / "drivevla/eval/closedloop.py").read_text(encoding="utf-8")
    odyssey_py = (ROOT / "drivevla/eval/odyssey.py").read_text(encoding="utf-8")
    navsim_py = (ROOT / "drivevla/eval/navsim.py").read_text(encoding="utf-8")
    vqa_export_py = (ROOT / "drivevla/eval/vqa/export.py").read_text(encoding="utf-8")
    cli_py = (ROOT / "drivevla/cli.py").read_text(encoding="utf-8")
    navsim_eval_py = (ROOT / "scripts/verify/navsim_eval.py").read_text(encoding="utf-8")
    closedloop_sh = (ROOT / "scripts/infer/run_recogdrive_closedloop.sh").read_text(encoding="utf-8")
    replay_py = (ROOT / "drivevla/config/replay.py").read_text(encoding="utf-8")
    assert "pkg://drivevla.config.hydra" in closedloop_py
    assert "pkg://drivevla.config.hydra" in closedloop_sh
    assert "DRIVEVLA_PYTHON" in closedloop_py
    assert "${DRIVEVLA_PYTHON:-${RECOGDRIVE_PYTHON:-python}}" in closedloop_sh
    assert "logger = logging.getLogger(__name__)" in replay_py
    assert "def normalize_legacy_config(" in replay_py
    assert "normalize_legacy_config(" in closedloop_py
    assert "_rewrite_legacy_targets(" in closedloop_py
    assert "_rewrite_legacy_targets(" in odyssey_py
    assert "_rewrite_legacy_targets(" in navsim_py
    assert "normalize_legacy_config(" in vqa_export_py
    assert "normalize_legacy_config(" in cli_py
    assert "normalize_legacy_config(" in navsim_eval_py


def test_unified_storage_ckpt_args_cli_and_report_contracts(tmp_path: Path):
    from drivevla.cli import SUBCOMMANDS, build_parser
    from drivevla.vis.report import generate_eval_report

    # 1. Locked 5-subcommand CLI (no verify/vis/soup in top-level CLI)
    assert SUBCOMMANDS == ("train", "eval", "infer", "serve", "cache")
    parser = build_parser()
    eval_ns = parser.parse_args(["eval", "-c", "a.safetensors", "-b", "navsim", "-o", "out", "--config", "c.yaml", "--vlm-path", "/vlm", "--html-report"])
    assert eval_ns.config == "c.yaml" and eval_ns.vlm_path == "/vlm" and eval_ns.html_report is True
    eval_legacy = parser.parse_args(["eval", "-c", "a.ckpt", "-b", "navsim", "-o", "out", "--training-config", "old.yaml"])
    assert eval_legacy.config == "old.yaml"

    # 2. Clean naming (no ugly v2 in unified storage/manifest schemas)
    lmdb_src = (ROOT / "drivevla/data/lmdb_store.py").read_text(encoding="utf-8")
    manifest_src = (ROOT / "drivevla/data/cache_manifest.py").read_text(encoding="utf-8")
    assert 'LMDB_SCHEMA = "drivevla.lmdb"' in lmdb_src
    assert 'MANIFEST_SCHEMA = "drivevla.cache_manifest"' in manifest_src
    assert '"drivevla.lmdb.v2"' not in lmdb_src

    # 3. Safetensors + DCP + TrainArgs + closedloop output guards
    ckpt_src = (ROOT / "drivevla/distributed/checkpoint.py").read_text(encoding="utf-8")
    args_src = (ROOT / "drivevla/train/args.py").read_text(encoding="utf-8")
    trainer_src = (ROOT / "drivevla/train/trainer.py").read_text(encoding="utf-8")
    closedloop_src = (ROOT / "drivevla/eval/closedloop.py").read_text(encoding="utf-8")
    assert 'MODEL_CKPT_EXT = ".safetensors"' in ckpt_src
    assert "untyped_storage().data_ptr()" in ckpt_src
    assert "def _prune_optimizer_slots(" in ckpt_src
    assert "save_frozen_params: bool = False" in args_src
    assert "ddp_find_unused_parameters: bool = False" in args_src
    assert "self.output_dir / \"resume\"" in trainer_src
    assert "drivevla_result.json" in closedloop_src
    assert (ROOT / "drivevla/tools/verify.py").is_file()
    assert (ROOT / "drivevla/tools/soup_checkpoints.py").is_file()
    assert (ROOT / "drivevla/train/optim.py").is_file()

    # 4. Evaluation HTML report generation
    summary_dir = tmp_path / "eval_out"
    summary_dir.mkdir()
    (summary_dir / "summary.json").write_text(json.dumps({
        "mode": "single",
        "benchmarks": ["navsim"],
        "checkpoints": ["best.safetensors"],
        "aggregate_mean_std": {"navsim": {"epdms": {"mean": 0.91, "std": 0.0, "n": 1}}},
        "contract_warnings": ["demo warning"],
        "errors": [],
    }), encoding="utf-8")
    html_out = generate_eval_report(summary_dir, summary_dir / "report.html")
    assert html_out.is_file() and "0.9100" in html_out.read_text(encoding="utf-8")


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch unavailable in CPU-only environment")
def test_torch_isolated_eval_dtypes_soup_and_fwd_bwd_parity(tmp_path: Path):
    import torch
    from torch import nn
    from drivevla.adapters import (
        collect_compute_parameter_dtypes,
        isolated_evaluation_state,
        restore_compute_parameter_dtypes,
    )
    from tools.soup_checkpoints import soup_checkpoints
    from tools.verify import check_fwd_bwd_parity

    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 3)

        def forward(self, features, targets=None):
            return {"pred_traj": self.fc(features["x"])}

        def compute_loss(self, features, targets, preds):
            return torch.nn.functional.mse_loss(preds["pred_traj"], targets["y"])

    net = TinyNet()
    net.train(True)
    torch.manual_seed(42)
    with isolated_evaluation_state(net, eval_seed=999):
        assert net.training is False
        _ = torch.randn(5)
    assert net.training is True
    after_val = torch.randn(1).item()
    torch.manual_seed(42)
    assert after_val == pytest.approx(torch.randn(1).item(), abs=1e-7)

    dtypes = collect_compute_parameter_dtypes(net)
    net.fc.weight.data = net.fc.weight.data.to(torch.bfloat16)
    restore_compute_parameter_dtypes(net, dtypes)
    assert net.fc.weight.dtype == torch.float32

    # Soup checkpoints averaging check
    c1, c2 = tmp_path / "c1.ckpt", tmp_path / "c2.ckpt"
    torch.save({"state_dict": {"fc.weight": torch.ones(3, 4), "fc.bias": torch.zeros(3)}, "meta": {"vlm_type": "qwen"}}, c1)
    torch.save({"state_dict": {"fc.weight": torch.full((3, 4), 3.0), "fc.bias": torch.full((3,), 2.0)}, "meta": {"vlm_type": "qwen"}}, c2)
    out_soup = soup_checkpoints([c1, c2], tmp_path / "soup.ckpt")
    loaded = torch.load(out_soup, map_location="cpu", weights_only=True)
    assert torch.allclose(loaded["state_dict"]["fc.weight"], torch.full((3, 4), 2.0))
    assert torch.allclose(loaded["state_dict"]["fc.bias"], torch.ones(3))

    # Gate 2 forward+backward cosine similarity check
    res = check_fwd_bwd_parity(net, net, {"x": torch.randn(2, 4)}, {"y": torch.randn(2, 3)})
    assert res.passed is True and res.details["min_grad_cosine"] >= 0.9999


def test_navsim_dual_load_image_path_and_evaluator_guards(monkeypatch):
    import ast
    from dataclasses import asdict, dataclass
    import types
    from typing import List, Union

    # 1. Both navsim1.1 and navsim2.0 SensorConfig accept load_image_path=True and omit it from sensor names
    for tree in ("navsim1.1", "navsim2.0"):
        dc_src = (ROOT / tree / "navsim/common/dataclasses.py").read_text(encoding="utf-8")
        dl_src = (ROOT / tree / "navsim/common/dataloader.py").read_text(encoding="utf-8")
        assert "load_image_path: bool = False" in dc_src
        assert "bool(load_image_path or sensor_config.load_image_path)" in dc_src
        assert 'bool(load_image_path or getattr(sensor_config, "load_image_path", False))' in dl_src

        # Execute the real SensorConfig class AST from each tree without needing nuplan/torch
        mod_ast = ast.parse(dc_src)
        sensor_cls_node = next(n for n in mod_ast.body if isinstance(n, ast.ClassDef) and n.name == "SensorConfig")
        ns = {"dataclass": dataclass, "asdict": asdict, "Union": Union, "List": List, "SensorConfig": None}
        exec(compile(ast.Module(body=[sensor_cls_node], type_ignores=[]), f"{tree}_SensorConfig", "exec"), ns)
        SensorConfig = ns["SensorConfig"]
        ns["SensorConfig"] = SensorConfig

        cfg = SensorConfig(
            cam_f0=[3], cam_l0=False, cam_l1=False, cam_l2=False,
            cam_r0=False, cam_r1=False, cam_r2=False, cam_b0=False,
            lidar_pc=False, load_image_path=True,
        )
        assert cfg.load_image_path is True
        assert cfg.get_sensors_at_iteration(3) == ["cam_f0"]
        assert cfg.get_sensors_at_iteration(0) == []
        assert SensorConfig.build_no_sensors().load_image_path is False
        assert SensorConfig.build_all_sensors(include=False, load_image_path=True).get_sensors_at_iteration(0) == []

    # 2. Unified navsim_devkit resolution + NAVSIM_TREE / NAVSIM_DEVKIT_ROOT mismatch guards
    from drivevla.navsim_devkit import devkit_root, ensure_navsim_on_path, resolve_hydra_config_dir

    fake_navsim = types.ModuleType("navsim")
    fake_navsim.__file__ = str(ROOT / "navsim2.0" / "navsim" / "__init__.py")
    monkeypatch.setitem(sys.modules, "navsim", fake_navsim)
    monkeypatch.delenv("NAVSIM_DEVKIT_ROOT", raising=False)
    monkeypatch.setenv("NAVSIM_TREE", "2.0")
    assert devkit_root().name == "navsim2.0"
    monkeypatch.setenv("NAVSIM_TREE", "1.1")
    with pytest.raises(ValueError, match="NAVSIM_TREE=1.1 disagrees"):
        devkit_root()

    # NAVSIM_DEVKIT_ROOT takes precedence cleanly when navsim is not yet imported
    monkeypatch.delitem(sys.modules, "navsim", raising=False)
    monkeypatch.delenv("NAVSIM_TREE", raising=False)
    monkeypatch.setenv("NAVSIM_DEVKIT_ROOT", str(ROOT / "navsim2.0"))
    resolved = ensure_navsim_on_path()
    assert resolved == (ROOT / "navsim2.0").resolve()
    assert resolve_hydra_config_dir(kind="training") == (ROOT / "navsim2.0/navsim/planning/script/config/training").resolve()
    monkeypatch.setenv("NAVSIM_TREE", "1.1")
    with pytest.raises(ValueError, match="NAVSIM_TREE=1.1 disagrees with NAVSIM_DEVKIT_ROOT"):
        ensure_navsim_on_path()

    # 3. Evaluator guards: extended two_stage detection + verify_scene_coverage
    navsim_eval_src = (ROOT / "drivevla/eval/navsim.py").read_text(encoding="utf-8")
    mod_ast = ast.parse(navsim_eval_src)
    fn_nodes = [n for n in mod_ast.body if isinstance(n, ast.FunctionDef) and n.name == "verify_scene_coverage"]
    eval_ns = {"Path": Path, "Any": object, "Dict": dict, "Iterable": object, "Optional": object}
    exec(compile(ast.Module(body=fn_nodes, type_ignores=[]), "navsim_eval_helpers", "exec"), eval_ns)

    assert '"_two_stage" in split' in navsim_eval_src

    verify_cov = eval_ns["verify_scene_coverage"]
    ok_loader = types.SimpleNamespace(tokens=["orig_1", "syn_1"], synthetic_scenes_tokens={"syn_1"})
    ok_filter = types.SimpleNamespace(
        include_synthetic_scenes=True, tokens=["orig_1"], max_scenes=None, synthetic_scene_tokens=["syn_1"]
    )
    cov = verify_cov(
        ok_loader, ok_filter, "warmup_navsafe_two_stage_extended", metric_cache_tokens=["orig_1", "syn_1"]
    )
    assert cov == {
        "split": "warmup_navsafe_two_stage_extended",
        "two_stage": True,
        "total_scenes": 2,
        "original_scenes": 1,
        "synthetic_scenes": 1,
    }
    with pytest.raises(ValueError, match="does not enable synthetic scenes"):
        verify_cov(ok_loader, types.SimpleNamespace(include_synthetic_scenes=False), "warmup_navsafe_two_stage_extended")
    with pytest.raises(ValueError, match="missing 1 requested synthetic"):
        verify_cov(
            types.SimpleNamespace(tokens=["orig_1"], synthetic_scenes_tokens=set()),
            ok_filter,
            "navhard_two_stage",
        )
    with pytest.raises(ValueError, match="missing metric cache for 1/2"):
        verify_cov(ok_loader, ok_filter, "navhard_two_stage", metric_cache_tokens=["orig_1"])


def test_infra_alignment_fresh_dir_strict_csv_pad_eval_legacy_and_vis_aliases(tmp_path: Path):
    import ast
    import types
    from drivevla.eval.registry import average_row, fresh_eval_dir
    from drivevla.vis import report as vis_report

    # 1. Immutable fresh_eval_dir allocation
    d0 = fresh_eval_dir(tmp_path, "epoch_0001")
    d1 = fresh_eval_dir(tmp_path, "epoch_0001")
    assert d0.name == "epoch_0001" and d1.name == "epoch_0001_run_001" and d0 != d1

    # 2. Strict NAVSIM CSV average_row rejects valid=False, missing scenes, and NaN scores
    good_csv = tmp_path / "good.csv"
    good_csv.write_text(
        "token,valid,score\ns1,True,0.8\ns2,True,0.9\nextended_pdm_score_combined,True,0.85\n",
        encoding="utf-8",
    )
    res = average_row(good_csv, expected_tokens=("extended_pdm_score_combined",), expected_scenes=["s1", "s2"])
    assert res["score"] == pytest.approx(0.85)
    assert average_row(good_csv)["score"] == pytest.approx(0.85)

    invalid_agg_csv = tmp_path / "invalid_agg.csv"
    invalid_agg_csv.write_text(
        "token,valid,score\ns1,True,0.8\nextended_pdm_score_combined,False,0.8\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="marked aggregate row .* invalid"):
        average_row(invalid_agg_csv)

    missing_scene_csv = tmp_path / "missing_scene.csv"
    missing_scene_csv.write_text(
        "token,valid,score\ns1,True,0.8\naverage,True,0.8\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="coverage mismatch"):
        average_row(missing_scene_csv, expected_tokens=("average",), expected_scenes=["s1", "s2"])

    invalid_scene_csv = tmp_path / "invalid_scene.csv"
    invalid_scene_csv.write_text(
        "token,valid,score\ns1,True,0.8\ns2,False,0.0\naverage,True,0.4\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="1 invalid"):
        average_row(invalid_scene_csv, expected_tokens=("average",), expected_scenes=["s1", "s2"])

    # 3. EvalBatchSampler non-duplicating sharding & pad_eval lockstep (tested via real AST on CPU-only Python)
    reg_src = (ROOT / "drivevla/data/registry.py").read_text(encoding="utf-8")
    mod_ast = ast.parse(reg_src)
    cls_node = next(n for n in mod_ast.body if isinstance(n, ast.ClassDef) and n.name == "EvalBatchSampler")
    ns = {"Sampler": object}
    exec(compile(ast.Module(body=[cls_node], type_ignores=[]), "EvalBatchSampler", "exec"), ns)
    EvalBatchSampler = ns["EvalBatchSampler"]
    # 5 samples across 2 ranks, batch_size=2 -> rank0: [[0,2],[4]] (2 batches), rank1: [[1,3]] (1 batch -> padded to 2)
    s0 = EvalBatchSampler(5, 2, rank=0, world=2, pad_eval=True)
    s1 = EvalBatchSampler(5, 2, rank=1, world=2, pad_eval=True)
    assert len(s0) == len(s1) == 2
    assert s0.valid_batch_sizes == [2, 1]
    assert s1.valid_batch_sizes == [2, 0]
    seen_real = [idx for b, n in zip(s0, s0.valid_batch_sizes) for idx in b[:n]] + [
        idx for b, n in zip(s1, s1.valid_batch_sizes) for idx in b[:n]
    ]
    assert sorted(seen_real) == [0, 1, 2, 3, 4]

    # 4. Cross-repo legacy target rewriting supports both recogdrive.* and unidrivevla.*
    replay_src = (ROOT / "drivevla/config/replay.py").read_text(encoding="utf-8")
    assert '"_unidrivevla_meta"' in replay_src
    assert 'v.startswith("unidrivevla.")' in replay_src
    fn_node = next(n for n in ast.parse(replay_src).body if isinstance(n, ast.FunctionDef) and n.name == "_rewrite_legacy_targets")
    r_ns = {"Any": object}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "_rewrite_legacy_targets", "exec"), r_ns)
    rewritten = r_ns["_rewrite_legacy_targets"]({
        "a": {"_target_": "recogdrive.adapters.A"},
        "b": {"_target_": "unidrivevla.adapters.B"},
    })
    assert rewritten["a"]["_target_"] == "drivevla.adapters.A"
    assert rewritten["b"]["_target_"] == "drivevla.adapters.B"

    # 5. vis/report.py real signature-compatible adapters (inverted sensor2ego, multi-cam grid -> Path, file out_path)
    K = np.array([[100.0, 0.0, 80.0], [0.0, 100.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ego2cam = np.array([
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 1.5],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    sensor2ego = np.linalg.inv(ego2cam)
    uv_u, valid_u = vis_report.project_ego_points_to_camera(
        np.array([[10.0, 0.0, 0.0], [-5.0, 0.0, 0.0], [10.0, 50.0, 0.0]]), K, sensor2ego, (120, 160)
    )
    assert valid_u.tolist() == [True, False, False]
    np.testing.assert_allclose(uv_u[0], [80.0, 75.0], atol=1e-6)
    cam_img = np.zeros((120, 160, 3), dtype=np.uint8)
    overlay_path = vis_report.render_calibration_overlay(
        {"cameras": [{"view": "front", "image": cam_img, "intrinsic": K, "sensor2ego": sensor2ego}],
         "pred_traj": np.array([[5.0, 0.0, 0.0], [10.0, 0.0, 0.0]])},
        tmp_path / "overlay.png",
    )
    assert overlay_path == tmp_path / "overlay.png" and overlay_path.is_file()
    html_file = vis_report.generate_html_report(
        [{"token": "s0", "score": 0.25, "front_image": cam_img, "violation_flags": ["offroad"]}],
        tmp_path / "custom_report.html",
        worst_k=1,
    )
    assert html_file == tmp_path / "custom_report.html" and "offroad" in html_file.read_text(encoding="utf-8")

    # 5b. cache_manifest preserves signature["schema"], sharding preserves string/dict extras, verify catches extra keys
    from drivevla.data.cache_manifest import build_cache_signature, diff_cache_signatures, read_cache_manifest, write_cache_manifest
    from drivevla.eval.sharding import merge_and_verify_shards, write_trajectories_table
    from drivevla.tools.verify import check_batch_parity

    sig_a = build_cache_signature(source="navsim", split="mini", schema="drivevla.lmdb")
    sig_b = build_cache_signature(source="navsim", split="mini", schema="other.schema")
    write_cache_manifest(tmp_path / "cm", sig_a)
    loaded_cm = read_cache_manifest(tmp_path / "cm")
    assert loaded_cm["signature"]["schema"] == "drivevla.lmdb"
    assert diff_cache_signatures(sig_b, loaded_cm)

    sh_path = write_trajectories_table(
        {"tok_str": {"pred_traj": np.zeros((4, 3)), "violation_flags": ["collision"], "reasoning_text": "yield", "metrics": {"epdms": 0.5}}},
        tmp_path / "str_shard.jsonl",
    )
    sh_merged = merge_and_verify_shards([sh_path])
    assert sh_merged["tok_str"]["violation_flags"] == ["collision"]
    assert sh_merged["tok_str"]["reasoning_text"] == "yield"
    assert sh_merged["tok_str"]["metrics"] == {"epdms": 0.5}

    assert check_batch_parity({"x": np.zeros(2)}, {"x": np.zeros(2), "extra": np.ones(2)}).passed is False

    # 6. O(1) validate_dataset_contract behavioral check (via AST without omegaconf)
    contract_src = (ROOT / "drivevla/contract.py").read_text(encoding="utf-8")
    c_ast = ast.parse(contract_src)
    c_nodes = [
        n for n in c_ast.body
        if (isinstance(n, ast.ClassDef) and n.name == "ContractViolationError")
        or (isinstance(n, ast.FunctionDef) and n.name in ("_to_numpy_2d", "_finalize_report", "validate_dataset_contract"))
    ]
    c_ns = {
        "Any": object, "Dict": dict, "DictConfig": object, "List": list, "Optional": object,
        "logger": __import__("logging").getLogger("test_contract"),
        "_select": lambda cfg, path, default=None: default,
    }
    exec(compile(ast.Module(body=c_nodes, type_ignores=[]), "contract_helpers", "exec"), c_ns)
    val_ds = c_ns["validate_dataset_contract"]
    ContractViolationError = c_ns["ContractViolationError"]
    fake_agent = types.SimpleNamespace(trajectory_sampling=types.SimpleNamespace(num_poses=8))
    good_ds = [({"history_trajectory": np.zeros((4, 3))}, {"trajectory": np.ones((8, 3))}, "t0")]
    assert val_ds(good_ds, None, fake_agent)["errors"] == []
    nan_ds = [({"history_trajectory": np.zeros((4, 3))}, {"trajectory": np.full((8, 3), np.nan)}, "t0")]
    with pytest.raises(ContractViolationError, match="NaN/Inf"):
        val_ds(nan_ds, None, fake_agent)
    short_ds = [({"history_trajectory": np.zeros((4, 3))}, {"trajectory": np.ones((4, 3))}, "t0")]
    with pytest.raises(ContractViolationError, match="requires 8"):
        val_ds(short_ds, None, fake_agent)

    assert "check_eval_loader(" in (ROOT / "drivevla/train/trainer.py").read_text(encoding="utf-8")
    assert "check_eval_loader(" in (ROOT / "drivevla/adapters/__init__.py").read_text(encoding="utf-8")
    assert "pad_eval=" in (ROOT / "drivevla/eval/openloop.py").read_text(encoding="utf-8")
    assert "pad_eval=" in (ROOT / "drivevla/eval/navsim.py").read_text(encoding="utf-8")


