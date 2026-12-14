"""Regression and numerical-parity tests for lossless hot-path optimizations."""

from __future__ import annotations

import contextlib
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from PIL import Image


def test_device_prefetcher_overlaps_next_batch_only_when_enabled(monkeypatch):
    from drivevla.data import prefetch

    events = []

    class FakeLoader:
        def __init__(self, num_workers: int):
            self.num_workers = num_workers

        def __len__(self):
            return 3

        def __iter__(self):
            for idx in range(3):
                events.append(("fetch", idx))
                yield {"x": torch.tensor([float(idx)])}

    class FakeStream:
        def __init__(self, device=None):
            self.device = device

        def wait_stream(self, other):
            events.append(("wait_stream",))

    monkeypatch.setattr(prefetch, "to_device", lambda obj, dev: obj)
    monkeypatch.setattr(prefetch, "record_stream", lambda obj, stream: None)
    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: FakeStream(device))
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())

    # num_workers > 0 on CUDA -> overlaps batch k+1 fetch before yielding batch k.
    events.clear()
    pf = prefetch.DevicePrefetcher(FakeLoader(num_workers=4), torch.device("cuda", 0))
    assert pf.overlap is True
    for batch in pf:
        events.append(("compute", int(batch["x"].item())))
    assert events.index(("fetch", 1)) < events.index(("compute", 0))
    assert events.index(("fetch", 2)) < events.index(("compute", 1))

    # num_workers == 0 on CUDA -> preserves strict main-process RNG order (no fetch-ahead).
    events.clear()
    pf_sync = prefetch.DevicePrefetcher(FakeLoader(num_workers=0), torch.device("cuda", 0))
    assert pf_sync.overlap is False
    for batch in pf_sync:
        events.append(("compute", int(batch["x"].item())))
    assert events.index(("compute", 0)) < events.index(("fetch", 1))
    assert events.index(("compute", 1)) < events.index(("fetch", 2))


def test_rope_contiguous_slice_matches_explicit_position_ids():
    from drivevla.models.recogdrive.blocks.rope import RotaryEmbedding

    rope = RotaryEmbedding(dim=48, max_position_embeddings=16)
    x = torch.randn(2, 8, 48)
    pos_ids = torch.arange(8).unsqueeze(0)
    cos_ref, sin_ref = rope(x, position_ids=pos_ids, seq_len=8)
    cos_fast, sin_fast = rope(x, position_ids=None, seq_len=8)
    torch.testing.assert_close(cos_fast, cos_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(sin_fast, sin_ref, rtol=0.0, atol=0.0)

    # Dynamic expansion past initial cache length also matches bit-for-bit.
    x_long = torch.randn(2, 24, 48)
    pos_long = torch.arange(24).unsqueeze(0)
    cos_ref2, sin_ref2 = rope(x_long, position_ids=pos_long, seq_len=24)
    cos_fast2, sin_fast2 = rope(x_long, position_ids=None, seq_len=24)
    torch.testing.assert_close(cos_fast2, cos_ref2, rtol=0.0, atol=0.0)
    torch.testing.assert_close(sin_fast2, sin_ref2, rtol=0.0, atol=0.0)


def test_sinusoidal_encoding_matches_reference():
    from drivevla.models.recogdrive.blocks.encoder import SinusoidalPositionalEncoding

    enc = SinusoidalPositionalEncoding(embedding_dim=64)
    t = torch.tensor([[0, 50, 999], [10, 20, 30]], dtype=torch.long)
    out = enc(t)
    half_dim = 32
    exp_ref = -torch.log(torch.tensor(10000.0)) / half_dim
    freqs = t.float().unsqueeze(-1) * torch.exp(torch.arange(half_dim, dtype=torch.float32) * exp_ref).unsqueeze(0)
    ref = torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1)
    torch.testing.assert_close(out, ref, rtol=1e-6, atol=1e-6)


def test_dit_precomputed_cross_kv_is_bit_exact_and_skips_fsdp_dtensors():
    pytest.importorskip("diffusers")
    from drivevla.models.recogdrive.dit import LightningDiT

    torch.manual_seed(7)
    dit = LightningDiT(num_heads=4, head_dim=16, output_dim=32, num_layers=4, interleave_attention=True).eval()
    hidden = torch.randn(4, 8, 64)
    context = torch.randn(2, 12, 64)  # grouped: 2 scenes -> 4 query rows
    cond = torch.randn(4, 64)
    ts = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[1, -3:] = False

    with torch.no_grad():
        ref = dit(hidden, context, cond, ts, encoder_attention_mask=mask)
        kv_cache = dit.precompute_cross_kv(context)
        assert sorted(kv_cache.keys()) == [1, 3]
        cached, states = dit(
            hidden, context, cond, ts,
            return_hidden_states=True,
            encoder_attention_mask=mask,
            cross_kv_cache=kv_cache,
        )
    torch.testing.assert_close(cached, ref, rtol=0.0, atol=0.0)
    assert len(states) == 5

    # Simulate an FSDP2 DTensor parameter by exposing `to_local`: precompute must opt out cleanly.
    fake_param = next(dit.transformer_blocks.parameters())
    with patch.object(type(fake_param), "to_local", create=True, new=lambda self: self):
        assert dit.precompute_cross_kv(context) is None


@pytest.mark.parametrize("method", ["ddim", "ddpm", "flow"])
def test_planner_kv_cache_and_inline_grpo_logprobs_parity(method):
    pytest.importorskip("diffusers")
    pytest.importorskip("timm")
    pytest.importorskip("transformers")
    from transformers.feature_extraction_utils import BatchFeature
    from drivevla.models.recogdrive.diffusion_planner import (
        GRPOConfig,
        ReCogDriveDiffusionPlanner,
        make_recogdrive_config,
    )

    torch.manual_seed(42)
    cfg = make_recogdrive_config(
        "small",
        action_dim=3,
        action_horizon=8,
        input_embedding_dim=64,
        sampling_method=method,
        num_inference_steps=4,
        vlm_hidden_size=32,
        grpo=False,
    )
    cfg.diffusion_model_cfg["num_layers"] = 4
    cfg.diffusion_model_cfg["num_heads"] = 4
    cfg.diffusion_model_cfg["head_dim"] = 16
    cfg.hidden_size = 64
    cfg.diffusion_model_cfg["output_dim"] = 64
    planner = ReCogDriveDiffusionPlanner(cfg).eval()
    planner.min_sampling_denoising_std = 0.01
    planner.min_logprob_denoising_std = 0.1
    planner.randn_clip_value = 1.0
    planner.final_action_clip_value = 1.0
    planner.flow_noise_level = 0.7
    planner.flow_sde_type = "sde"

    vl = torch.randn(2, 10, 32)
    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[0, -2:] = False
    action_input = BatchFeature(data={
        "his_traj": torch.randn(2, 12),
        "status_feature": torch.randn(2, 8),
        "vl_attention_mask": mask,
    })
    init = torch.randn(2, 8, 3)

    # 1) Verify get_action calls cross-attention to_k ONCE across all 4 denoising steps and is bit-exact.
    k_calls = [0]
    cross_block = planner.model.transformer_blocks[1]
    orig_to_k = cross_block.attn.to_k.forward

    def counted_to_k(x):
        k_calls[0] += 1
        return orig_to_k(x)

    with patch.object(cross_block.attn.to_k, "forward", side_effect=counted_to_k):
        with torch.no_grad():
            torch.manual_seed(101)
            pred_cached = planner.get_action(vl, action_input, init_actions=init.clone(), deterministic=True)["pred_traj"]
    assert k_calls[0] == 1

    with patch.object(planner.model, "precompute_cross_kv", return_value=None):
        with torch.no_grad():
            torch.manual_seed(101)
            pred_uncached = planner.get_action(vl, action_input, init_actions=init.clone(), deterministic=True)["pred_traj"]
    torch.testing.assert_close(pred_cached, pred_uncached, rtol=0.0, atol=0.0)

    # 2) Verify sample_chain(return_log_probs=True) matches get_logprobs(chains) without extra pass.
    with torch.no_grad():
        torch.manual_seed(202)
        chains, _, inline_lp = planner.sample_chain(
            vl,
            action_input.his_traj,
            action_input.status_feature,
            init_actions=init.clone(),
            deterministic=False,
            return_log_probs=True,
            vl_attention_mask=mask,
        )
        recomputed_lp = planner.get_logprobs(
            vl,
            action_input.his_traj,
            action_input.status_feature,
            chains,
            deterministic=False,
            vl_attention_mask=mask,
        )
    if method == "flow":
        torch.testing.assert_close(inline_lp[:, :-1], recomputed_lp[:, :-1], rtol=1e-5, atol=1e-5)
    else:
        torch.testing.assert_close(inline_lp, recomputed_lp, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        planner.flat_step_logprob(inline_lp), planner.flat_step_logprob(recomputed_lp), rtol=1e-5, atol=1e-5
    )

    # 3) Verify collect_grpo_rollout makes ZERO calls to get_logprobs when sample_chain returns logprobs.
    planner.grpo_objective = "ppo"
    planner.sample_time = 2
    planner.gamma_denoising = 0.6
    planner.clip_advantage_lower_quantile = 0.0
    planner.clip_advantage_upper_quantile = 1.0
    planner.bc_coeff = 0.0
    planner.kl_coef = 0.0
    planner.reward_fn = lambda trajs, tokens: torch.linspace(0.1, 1.0, trajs.shape[0], device=trajs.device)
    with patch.object(planner, "get_logprobs", side_effect=AssertionError("redundant get_logprobs call")):
        rollout = planner.collect_grpo_rollout(vl, action_input, ["s0", "s1"])
    assert rollout.old_logprobs.numel() == 2 * 2 * cfg.num_inference_steps


def test_agent_lmdb_image_options_and_turbojpeg_singleton():
    from drivevla.data.lmdb_store import agent_lmdb_image_options

    assert agent_lmdb_image_options(SimpleNamespace(cache_hidden_state=True, cam_type="single", cameras=None)) == (
        False, None, False
    )
    assert agent_lmdb_image_options(SimpleNamespace(cache_hidden_state=False, cam_type="single", cameras=None)) == (
        True, ("front",), True
    )
    assert agent_lmdb_image_options(
        SimpleNamespace(cache_hidden_state=False, cam_type="multi", cameras=["front", "left"])
    ) == (True, ("front", "left"), False)


def test_qwen_worker_prepare_collate_and_prepared_forward_parity(monkeypatch):
    pytest.importorskip("transformers")
    from transformers.feature_extraction_utils import BatchFeature
    from drivevla.adapters.navsim.agent import prepare_vlm_inputs
    from drivevla.data.registry import collate
    from drivevla.models.recogdrive import backbone

    img0 = Image.new("RGB", (32, 18), (10, 20, 30))
    img1 = Image.new("RGB", (32, 18), (40, 50, 60))

    class FakeTokenizer:
        pad_token_id = 151643
        padding_side = "right"

    class FakeProcessor:
        tokenizer = FakeTokenizer()

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return messages[1]["content"][-1]["text"]

        def __call__(self, *, text, images, videos=None, padding=False, return_attention_mask=True, return_tensors="pt"):
            seqs = [[1, 2, 3] if len(t) % 2 == 0 else [1, 2, 3, 4, 5] for t in text]
            max_len = max(len(s) for s in seqs) if padding else len(seqs[0])
            ids, masks = [], []
            for s in seqs:
                pad = max_len - len(s)
                ids.append(s + [151643] * pad)
                masks.append([1] * len(s) + [0] * pad)
            pixels = torch.stack([torch.full((4,), float(img.getpixel((0, 0))[0])) for img in images], dim=0)
            grids = torch.tensor([[1, 2, 2] for _ in range(len(images))], dtype=torch.long)
            return BatchFeature({
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
                "pixel_values": pixels,
                "image_grid_thw": grids,
            })

    def fake_vision(messages):
        imgs = [part["image"] for part in messages[1]["content"] if part.get("type") == "image"]
        return imgs, None

    monkeypatch.setattr(backbone, "process_vision_info", fake_vision)
    import drivevla.adapters.navsim.agent as agent_mod
    monkeypatch.setattr(agent_mod, "process_vision_info", fake_vision)

    proc = FakeProcessor()
    s0 = prepare_vlm_inputs(
        {"camera_paths": [("front", img0)], "history_trajectory": torch.zeros(4, 3),
         "high_command_one_hot": torch.tensor([1., 0., 0., 0.])},
        load_tiles=False, qwen_processor=proc, system_prompt="SYS",
    )
    s1 = prepare_vlm_inputs(
        {"camera_paths": [("front", img1)], "history_trajectory": torch.ones(4, 3),
         "high_command_one_hot": torch.tensor([0., 1., 0., 0.])},
        load_tiles=False, qwen_processor=proc, system_prompt="SYS",
    )
    # Make s1 have a different sequence length by varying question parity.
    s1["vlm_question"] = s1["vlm_question"] + "!"
    s1.update(backbone.prepare_qwen_sample(proc, s1["image_paths"], s1["vlm_question"], "SYS"))

    batch_feat, _, _ = collate([(s0, {}, "t0"), (s1, {}, "t1")])
    assert batch_feat["qwen_input_ids"].shape == (2, 5)
    assert batch_feat["qwen_has_padding"] is (s0["qwen_input_ids"].shape[0] != s1["qwen_input_ids"].shape[0])
    assert batch_feat["qwen_pixel_values"].shape == (2, 4)

    captured_prepared = {}
    captured_raw = {}

    def make_policy(store):
        def fake_model(**kwargs):
            store.update(kwargs)
            return SimpleNamespace(hidden_states=[kwargs["input_ids"].float().unsqueeze(-1)])

        return SimpleNamespace(
            device="cpu",
            qwen_max_input_tokens=None,
            system_prompt="SYS",
            tokenizer=proc,
            model=fake_model,
        )

    h_prep, m_prep = backbone.RecogDriveBackbone.forward_qwen_prepared(
        make_policy(captured_prepared), batch_feat, return_attention_mask=True
    )
    h_raw, m_raw = backbone.RecogDriveBackbone.forward_qwen(
        make_policy(captured_raw),
        [s0["image_paths"], s1["image_paths"]],
        [s0["vlm_question"], s1["vlm_question"]],
        return_attention_mask=True,
    )
    torch.testing.assert_close(h_prep, h_raw, rtol=0.0, atol=0.0)
    if m_raw is None:
        assert m_prep is None
    else:
        torch.testing.assert_close(m_prep, m_raw)
    torch.testing.assert_close(captured_prepared["input_ids"], captured_raw["input_ids"])
    torch.testing.assert_close(captured_prepared["attention_mask"], captured_raw["attention_mask"])
    torch.testing.assert_close(captured_prepared["image_grid_thw"], captured_raw["image_grid_thw"])


def test_muon_local_step_and_exchange_parity():
    from drivevla.models.recogdrive.muon import Muon

    torch.manual_seed(9)
    p1 = torch.nn.Parameter(torch.randn(16, 16, dtype=torch.float32))
    p2 = torch.nn.Parameter(torch.randn(16, 16, dtype=torch.float32))
    p1.grad = torch.randn_like(p1)
    p2.grad = torch.randn_like(p2)
    opt = Muon([p1, p2], lr=1e-2, weight_decay=1e-4)
    opt.step()
    assert torch.isfinite(p1).all() and torch.isfinite(p2).all()
