"""Unit tests for overnight infrastructure optimizations in recogdrive-1."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image

from drivevla.cli import _with_default_split_for_non_navsim
from drivevla.distributed.checkpoint import save_model_checkpoint
from drivevla.eval.vqa import __main__ as vqa_cli
from drivevla.eval.vqa import engine as vqa_engine
from drivevla.models.recogdrive import muon as muon_mod
from drivevla.navsim_preflight import check_navsim
from drivevla.train import ema as ema_mod
from drivevla.train import optim as optim_mod
from drivevla.train.args import TrainArgs
from drivevla.train.trainer import Trainer, vlm_dir


def _ref_newton_schulz(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    x = grad.to(dtype=torch.bfloat16 if grad.dtype != torch.float64 else grad.dtype)
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        x = a * x + (b * gram + c * gram @ gram) @ x
    if transposed:
        x = x.mT
    return x.to(dtype=grad.dtype)


@pytest.mark.parametrize("shape", [(16, 16), (32, 12), (12, 32), (3, 16, 16), (2, 24, 10), (2, 10, 24)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_newton_schulz_fused_matches_reference(shape, dtype):
    torch.manual_seed(42)
    raw = torch.randn(shape, dtype=dtype)
    # Also test a non-contiguous transposed view
    for tensor in (raw, raw.mT):
        got = muon_mod.orthogonalize_via_newton_schulz(tensor, steps=5)
        ref = _ref_newton_schulz(tensor, steps=5)
        assert got.shape == ref.shape
        assert got.dtype == tensor.dtype
        cos = torch.nn.functional.cosine_similarity(
            got.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item()
        min_cos = 0.999999 if dtype == torch.float64 else 0.999
        assert cos >= min_cos, f"cosine={cos} for shape={tensor.shape} dtype={dtype}"


@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_muon_lazy_bucketed_step_and_reexport(nesterov, dtype, monkeypatch):
    assert optim_mod.Muon is muon_mod.Muon
    assert optim_mod.orthogonalize_via_newton_schulz is muon_mod.orthogonalize_via_newton_schulz

    torch.manual_seed(7)
    # Force multi-chunk buckets inside _local_muon_step
    monkeypatch.setattr(muon_mod, "NS_BATCH_ELEMENTS", 128)
    params = [
        torch.nn.Parameter(torch.randn(16, 8, dtype=dtype)),
        torch.nn.Parameter(torch.randn(16, 8, dtype=dtype)),
        torch.nn.Parameter(torch.randn(8, 16, dtype=dtype)),
        torch.nn.Parameter(torch.randn(4, 4, 2, dtype=dtype)),  # 3D weight flattened to (4, 8)
        torch.nn.Parameter(torch.randn(8, dtype=dtype)),  # 1D -> AdamW branch
        torch.nn.Parameter(torch.randn(8, 8, dtype=dtype)),  # grad stays None
    ]
    opt = muon_mod.Muon(params, lr=1e-2, weight_decay=0.05, momentum=0.9, nesterov=nesterov)
    before = [p.detach().clone() for p in params]

    for _ in range(3):
        for p in params[:-1]:
            p.grad = torch.randn_like(p)
        params[-1].grad = None
        opt.step()

    for p, init in zip(params[:-1], before[:-1]):
        assert not torch.equal(p.detach(), init)
        assert torch.isfinite(p.float()).all()
    assert torch.equal(params[-1].detach(), before[-1])
    assert params[-1] not in opt.state or "momentum_buffer" not in opt.state[params[-1]]


def test_master_adamw_skips_state_allocation_for_none_grads():
    p_active = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
    p_unused = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
    opt = optim_mod.MasterAdamW([p_active, p_unused], lr=1e-3)
    p_active.grad = torch.randn_like(p_active)
    p_unused.grad = None
    opt.step()
    assert "master" in opt.state[p_active]
    assert "exp_avg" in opt.state[p_active]
    assert p_unused not in opt.state or len(opt.state[p_unused]) == 0


def test_muon_world_one_fsdp_fast_path_skips_collectives(tmp_path):
    if muon_mod.DTensor is None:
        pytest.skip("DTensor unavailable")
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    owns = not dist.is_initialized()
    if owns:
        store = tmp_path / "dist-init"
        dist.init_process_group("gloo", init_method=store.as_uri(), rank=0, world_size=1)
    try:
        if dist.get_world_size() != 1:
            pytest.skip("requires world_size == 1")
        torch.manual_seed(19)
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("fsdp",))
        raw_w = torch.randn(16, 8, dtype=torch.float32)
        raw_g = torch.randn(16, 8, dtype=torch.float32)

        plain_p = torch.nn.Parameter(raw_w.clone())
        plain_p.grad = raw_g.clone()
        plain_opt = muon_mod.Muon([plain_p], lr=1e-2, weight_decay=0.01)
        plain_opt.step()

        sharded_p = torch.nn.Parameter(distribute_tensor(raw_w.clone(), mesh, [Shard(0)]))
        sharded_p.grad = distribute_tensor(raw_g.clone(), mesh, [Shard(0)])
        sharded_opt = muon_mod.Muon([sharded_p], lr=1e-2, weight_decay=0.01)

        with patch.object(dist, "all_gather_into_tensor", side_effect=AssertionError("unexpected all_gather")), \
                patch.object(dist, "reduce_scatter_tensor", side_effect=AssertionError("unexpected reduce_scatter")):
            sharded_opt.step()

        torch.testing.assert_close(sharded_p.to_local(), plain_p.detach(), rtol=0.0, atol=0.0)
    finally:
        if owns:
            dist.destroy_process_group()


def test_ema_chunked_update_and_swap_matches_unchunked(monkeypatch):
    torch.manual_seed(11)
    model_chunked = torch.nn.Sequential(
        torch.nn.Linear(8, 12, bias=True),
        torch.nn.Linear(12, 4, bias=True),
    ).to(torch.bfloat16)
    model_ref = torch.nn.Sequential(
        torch.nn.Linear(8, 12, bias=True),
        torch.nn.Linear(12, 4, bias=True),
    ).to(torch.bfloat16)
    model_ref.load_state_dict(model_chunked.state_dict())

    ema_chunked = ema_mod.EMA(model_chunked, decay=0.9)
    ema_ref = ema_mod.EMA(model_ref, decay=0.9)

    with torch.no_grad():
        for p1, p2 in zip(model_chunked.parameters(), model_ref.parameters()):
            delta = torch.randn_like(p1) * 0.25
            p1.add_(delta)
            p2.add_(delta)

    monkeypatch.setattr(ema_mod, "EMA_CHUNK_NUMEL", 16)
    ema_chunked.update()
    monkeypatch.setattr(ema_mod, "EMA_CHUNK_NUMEL", 1 << 24)
    ema_ref.update()

    for s1, s2 in zip(ema_chunked.shadow, ema_ref.shadow):
        torch.testing.assert_close(s1, s2, rtol=0.0, atol=0.0)

    trained = [p.detach().clone() for p in model_chunked.parameters()]
    with ema_chunked.swapped():
        for p, s in zip(model_chunked.parameters(), ema_chunked.shadow):
            torch.testing.assert_close(p.float(), s.to(torch.bfloat16).float(), rtol=0.0, atol=0.0)
    for p, orig in zip(model_chunked.parameters(), trained):
        torch.testing.assert_close(p, orig, rtol=0.0, atol=0.0)


def test_trainer_hardlink_copy_ckpt_and_atomic_save_vlm_immutability(tmp_path):
    class FakeModel:
        def __init__(self):
            self.tag = b"epoch-1"
            self.fail = False

        def save_pretrained(self, directory, **kwargs):
            if self.fail:
                (Path(directory) / "partial.bin").write_bytes(b"corrupt")
                raise RuntimeError("disk full")
            (Path(directory) / "model.safetensors").write_bytes(self.tag)

    model = FakeModel()
    trainer = Trainer.__new__(Trainer)
    trainer.agent = SimpleNamespace(backbone=SimpleNamespace(model=model, tokenizer=None, processor=None))

    last = tmp_path / "last.safetensors"
    best = tmp_path / "best.safetensors"
    save_model_checkpoint(last, {"w": torch.tensor([1.0])})
    trainer.save_vlm({"w": torch.tensor([1.0])}, last)
    trainer.copy_ckpt(last, best)

    # Same inode (zero-copy hardlink) on same filesystem
    assert last.stat().st_ino == best.stat().st_ino
    assert (vlm_dir(last) / "model.safetensors").stat().st_ino == (vlm_dir(best) / "model.safetensors").stat().st_ino

    # Epoch 2 overwrites `last` and `last_vlm`; `best` and `best_vlm` must stay immutable!
    model.tag = b"epoch-2"
    save_model_checkpoint(last, {"w": torch.tensor([2.0])})
    trainer.save_vlm({"w": torch.tensor([2.0])}, last)

    assert (vlm_dir(last) / "model.safetensors").read_bytes() == b"epoch-2"
    assert (vlm_dir(best) / "model.safetensors").read_bytes() == b"epoch-1"
    assert (vlm_dir(last) / "model.safetensors").stat().st_ino != (vlm_dir(best) / "model.safetensors").stat().st_ino

    # Failed save_vlm restores the prior intact `last_vlm`
    model.fail = True
    with pytest.raises(RuntimeError, match="disk full"):
        trainer.save_vlm({"w": torch.tensor([3.0])}, last)
    assert (vlm_dir(last) / "model.safetensors").read_bytes() == b"epoch-2"
    assert not (vlm_dir(last) / "partial.bin").exists()


def test_trainer_log_train_single_sync_local_and_multi_rank():
    # Single-rank: zero all_reduce_sum or all_reduce_mean calls
    class StrictLocalCtx:
        world_size = 1
        is_main = True
        device = torch.device("cpu")

        def all_reduce_mean(self, value):
            raise AssertionError("single-rank log_train should not invoke all_reduce_mean")

        def all_reduce_sum(self, value):
            raise AssertionError("single-rank log_train should not invoke all_reduce_sum")

    logged = []
    trainer = Trainer.__new__(Trainer)
    trainer.args = TrainArgs(log_every=1)
    trainer.ctx = StrictLocalCtx()
    trainer.optimizer = SimpleNamespace(param_groups=[{"lr": 0.01}])
    trainer.global_step = 4
    trainer.monitor = SimpleNamespace(log=lambda m, s, e: logged.append(m))
    window = {"time": 10.0, "wait": 0.5, "step": 2, "input_samples": 8}
    with patch("drivevla.train.trainer.time.perf_counter", return_value=14.0), \
            patch("torch.cuda.is_available", return_value=False):
        trainer.log_train(0, SimpleNamespace(), torch.tensor(1.5), None, window, SimpleNamespace(wait_s=0.7))
    assert logged[0]["train/loss"] == pytest.approx(1.5)
    assert logged[0]["perf/samples_per_s"] == pytest.approx(2.0)
    assert logged[0]["perf/step_ms"] == pytest.approx(2000.0)

    # Multi-rank: exactly ONE all_reduce_mean carrying both metrics and sample count, ZERO all_reduce_sum
    reduce_calls = []

    class MultiRankCtx:
        world_size = 4
        is_main = True
        device = torch.device("cpu")

        def all_reduce_mean(self, value):
            reduce_calls.append(tuple(value.shape))
            return value

        def all_reduce_sum(self, value):
            raise AssertionError("multi-rank log_train should pack samples into all_reduce_mean")

    logged_multi = []
    trainer.ctx = MultiRankCtx()
    trainer.monitor = SimpleNamespace(log=lambda m, s, e: logged_multi.append(m))
    window_m = {"time": 20.0, "wait": 0.0, "step": 3, "input_samples": 3}
    with patch("drivevla.train.trainer.time.perf_counter", return_value=22.0), \
            patch("torch.cuda.is_available", return_value=False):
        trainer.log_train(0, SimpleNamespace(), torch.tensor(2.0), None, window_m, SimpleNamespace(wait_s=0.0))
    assert reduce_calls == [(2,)]
    assert logged_multi[0]["perf/samples_per_s"] == pytest.approx(6.0)  # 3 samples/rank * 4 ranks / 2s


def test_vqa_engine_family_template_backend_and_qwen_prompt_splitting(tmp_path, monkeypatch):
    qwen3 = tmp_path / "qwen3_ckpt"
    qwen3.mkdir()
    (qwen3 / "config.json").write_text(json.dumps({"model_type": "qwen3_vl", "architectures": ["Qwen3VLForConditionalGeneration"]}))

    internvl = tmp_path / "internvl_ckpt"
    internvl.mkdir()
    (internvl / "config.json").write_text(json.dumps({"model_type": "internvl_chat", "architectures": ["InternVLChatModel"]}))

    assert vqa_engine.detect_model_family(str(qwen3)) == "qwen3_vl"
    assert vqa_engine.detect_model_family(str(internvl)) == "internvl"
    assert vqa_engine.resolve_lmdeploy_template(str(internvl)) == "internvl2_5"
    assert vqa_engine.resolve_lmdeploy_template(str(qwen3)) is None

    monkeypatch.setattr(vqa_engine.importlib.util, "find_spec", lambda name: object() if name == "lmdeploy" else None)
    assert vqa_engine.resolve_backend("auto", str(internvl)) == "turbomind"
    assert vqa_engine.resolve_backend("auto", str(qwen3)) == "hf"
    assert vqa_engine.resolve_backend("hf", str(internvl)) == "hf"

    monkeypatch.setattr(vqa_engine.importlib.util, "find_spec", lambda name: None)
    assert vqa_engine.resolve_backend("auto", str(internvl)) == "hf"

    imgs = [Image.new("RGB", (8, 8), color=c) for c in ("red", "green", "blue")]
    content = vqa_engine._split_prompt_for_qwen("<FRONT>:\n<image>\n<LEFT>:\n<image>\nWhat do you see?", imgs[:2])
    assert [item["type"] for item in content] == ["text", "image", "text", "image", "text"]
    assert content[1]["image"] is imgs[0] and content[3]["image"] is imgs[1]

    # Extra images without placeholders stay in order at the front
    extra_content = vqa_engine._split_prompt_for_qwen("Describe the scene.", imgs[:2])
    assert [item["type"] for item in extra_content] == ["image", "image", "text"]
    assert extra_content[0]["image"] is imgs[0] and extra_content[1]["image"] is imgs[1]

    parsed = vqa_cli.parse([
        "drivelm", "--model", str(qwen3), "--data", "d.json", "--image-root", "imgs",
        "--out", str(tmp_path / "out"), "--backend", "hf", "--max-new-tokens", "32", "--min-new-tokens", "1",
    ])
    assert parsed.backend == "hf"
    assert parsed.max_new_tokens == 32
    assert parsed.min_new_tokens == 1


def test_cli_auto_default_split_for_non_navsim_loaders():
    assert _with_default_split_for_non_navsim(["data_loader=vqa", "agent=recogdrive_agent"]) == [
        "train_test_split=mini", "data_loader=vqa", "agent=recogdrive_agent"
    ]
    assert _with_default_split_for_non_navsim(["data_loader=physicalai"])[0] == "train_test_split=mini"
    assert _with_default_split_for_non_navsim(["waymoe2e=true"])[0] == "train_test_split=mini"
    assert _with_default_split_for_non_navsim(["data_loader=vqa", "train_test_split=navtrain"]) == [
        "data_loader=vqa", "train_test_split=navtrain"
    ]
    assert _with_default_split_for_non_navsim(["data_loader=navsim", "agent=recogdrive_agent"]) == [
        "data_loader=navsim", "agent=recogdrive_agent"
    ]
    assert _with_default_split_for_non_navsim(["agent=recogdrive_agent"]) == ["agent=recogdrive_agent"]


def test_navsim_preflight_discovers_modern_trainer_config_yaml(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    sensors = tmp_path / "images"
    sensors.mkdir()
    Image.new("RGB", (32, 16)).save(sensors / "first.jpg")
    import pickle
    (logs / "kept.pkl").write_bytes(pickle.dumps([
        {"token": "first", "log_name": "kept", "cams": {"CAM_F0": {"data_path": "first.jpg"}}}
    ]))
    run_dir = tmp_path / "exp"
    run_dir.mkdir()
    ckpt = run_dir / "last.safetensors"
    ckpt.write_bytes(b"safetensors fixture")
    cfg = OmegaConf.create({
        "agent": {"_target_": "drivevla.adapters.navsim.ReCogDriveAgent", "cache_hidden_state": False,
                  "cam_type": "single", "vlm_type": "qwen", "vlm_size": "small", "dit_type": "small",
                  "lora_rank": 8},
        "navsim_log_path": str(logs), "sensor_blobs_path": str(sensors),
        "train_test_split": {"scene_filter": {"_target_": "navsim.common.dataclasses.SceneFilter",
                             "num_history_frames": 1, "num_future_frames": 0, "has_route": False,
                             "log_names": ["kept"], "tokens": ["first"]}},
        "train_logs": ["kept"], "val_logs": [],
        "cache_path": str(tmp_path / "cache"), "use_cache_without_dataset": False, "force_cache_computation": False,
        "metric_cache_path": str(tmp_path / "metric"),
    })
    # Modern Trainer saves `config.yaml` directly in the checkpoint directory (not code/hydra/config.yaml).
    OmegaConf.save(cfg, run_dir / "config.yaml")
    summary = check_navsim(cfg, "test", ckpt)
    assert summary["errors"] == []
    assert summary["warnings"] == []
    assert Path(summary["checkpoint_recipe"]).resolve() == (run_dir / "config.yaml").resolve()

    # Mismatch in modern config.yaml is caught!
    OmegaConf.save(OmegaConf.merge(cfg, {"agent": {"lora_rank": 16}}), run_dir / "config.yaml")
    bad = check_navsim(cfg, "test", ckpt)
    assert any("checkpoint lora_rank" in err for err in bad["errors"])


def test_eval_snapshot_uses_hardlinks_and_survives_pruning(tmp_path):
    from drivevla.eval.registry import snapshot

    src = tmp_path / "epoch_0001.safetensors"
    src.write_bytes(b"weights")
    src_vlm = tmp_path / "epoch_0001_vlm"
    src_vlm.mkdir()
    (src_vlm / "model.safetensors").write_bytes(b"vlm-weights")

    snap = snapshot(src, tmp_path / "eval" / "epoch_0001")
    snap_vlm = snap.with_name(snap.stem + "_vlm")
    assert snap.stat().st_ino == src.stat().st_ino
    assert (snap_vlm / "model.safetensors").stat().st_ino == (src_vlm / "model.safetensors").stat().st_ino

    src.unlink()
    import shutil
    shutil.rmtree(src_vlm)
    assert snap.read_bytes() == b"weights"
    assert (snap_vlm / "model.safetensors").read_bytes() == b"vlm-weights"
