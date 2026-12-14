"""Tests for Flow deterministic zero-noise / FP32 ODE inference (#1) and IL multi-noise draws (#2)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from transformers.feature_extraction_utils import BatchFeature

from drivevla.config.replay import load_replay_config, save_run_config
from drivevla.models.recogdrive.blocks.attention import Attention
from drivevla.models.recogdrive.diffusion_planner import (
    FlowConfig,
    ReCogDriveDiffusionPlanner,
    make_recogdrive_config,
)


def _make_planner(
    *,
    sampling_method: str = "flow",
    num_noise_draws: int = 1,
    flow_noise_temperature: float = 1.0,
    flow_fp32_ode: bool = False,
    dtype: torch.dtype = torch.float32,
) -> ReCogDriveDiffusionPlanner:
    cfg = make_recogdrive_config(
        "small",
        action_dim=3,
        action_horizon=8,
        input_embedding_dim=32,
        sampling_method=sampling_method,
        num_inference_steps=5,
        num_noise_draws=num_noise_draws,
        flow_noise_temperature=flow_noise_temperature,
        flow_fp32_ode=flow_fp32_ode,
        vlm_hidden_size=32,
    )
    cfg.hidden_size = 32
    cfg.diffusion_model_cfg["num_layers"] = 2
    cfg.diffusion_model_cfg["num_heads"] = 2
    cfg.diffusion_model_cfg["head_dim"] = 16
    cfg.diffusion_model_cfg["output_dim"] = 32
    planner = ReCogDriveDiffusionPlanner(cfg).to(dtype=dtype)
    # Exercise cross-attention and non-zero flow velocities (DiT gates/head start zero-initialized).
    with torch.no_grad():
        for block in planner.model.transformer_blocks:
            block.adaLN_modulation[-1].bias.view(6, -1)[2].fill_(1.0)
        torch.nn.init.normal_(planner.model.final_layer.linear.weight, mean=0.0, std=0.05)
        torch.nn.init.normal_(planner.model.final_layer.linear.bias, mean=0.0, std=0.05)
    return planner


def _make_batch(batch_size: int = 2, seq_len: int = 6, hidden: int = 32, dtype: torch.dtype = torch.float32):
    vl = torch.randn(batch_size, seq_len, hidden, dtype=dtype)
    action_input = BatchFeature(
        data={
            "his_traj": torch.randn(batch_size, 12, dtype=dtype),
            "status_feature": torch.randn(batch_size, 8, dtype=dtype),
            "action": torch.randn(batch_size, 8, 3, dtype=dtype),
        }
    )
    return vl, action_input


def test_flow_defaults_match_legacy_behavior():
    cfg = FlowConfig()
    assert cfg.noise_temperature == 1.0
    assert cfg.fp32_ode is False

    torch.manual_seed(123)
    planner = _make_planner(sampling_method="flow", num_noise_draws=1, flow_noise_temperature=1.0, flow_fp32_ode=False)
    planner.eval()
    vl, batch = _make_batch(batch_size=2)

    # Same RNG seed -> bit-exact reproducible stochastic sampling
    torch.manual_seed(99)
    out1 = planner.get_action(vl, batch)["pred_traj"]
    torch.manual_seed(99)
    out2 = planner.get_action(vl, batch)["pred_traj"]
    torch.testing.assert_close(out1, out2, rtol=0.0, atol=0.0)

    # Different RNG seeds -> stochastic start differs when noise_temperature=1.0
    torch.manual_seed(100)
    out3 = planner.get_action(vl, batch)["pred_traj"]
    assert not torch.equal(out1, out3)


def test_flow_zero_noise_temperature_and_deterministic_are_exact():
    torch.manual_seed(11)
    p_zero = _make_planner(sampling_method="flow", flow_noise_temperature=0.0, flow_fp32_ode=False).eval()
    p_default = _make_planner(sampling_method="flow", flow_noise_temperature=1.0, flow_fp32_ode=False).eval()
    p_default.load_state_dict(p_zero.state_dict())

    vl, batch = _make_batch(batch_size=2)

    # noise_temperature=0.0 ignores RNG completely
    torch.manual_seed(1)
    a = p_zero.get_action(vl, batch)["pred_traj"]
    torch.manual_seed(999)
    b = p_zero.get_action(vl, batch)["pred_traj"]
    torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)

    # deterministic=True on default planner matches noise_temperature=0.0 and explicit zero init_actions
    torch.manual_seed(777)
    c = p_default.get_action(vl, batch, deterministic=True)["pred_traj"]
    d = p_default.get_action(vl, batch, init_actions=torch.zeros(2, 8, 3))["pred_traj"]
    torch.testing.assert_close(a, c, rtol=0.0, atol=0.0)
    torch.testing.assert_close(a, d, rtol=0.0, atol=0.0)


def test_flow_fp32_ode_runs_in_float32_under_bf16_planner():
    torch.manual_seed(21)
    planner = _make_planner(
        sampling_method="flow",
        flow_noise_temperature=0.0,
        flow_fp32_ode=True,
        dtype=torch.bfloat16,
    ).eval()
    vl, batch = _make_batch(batch_size=2, dtype=torch.bfloat16)

    seen_input_dtypes = []
    orig_predict = planner.predict_flow

    def spy_predict(actions, *args, **kwargs):
        seen_input_dtypes.append(actions.dtype)
        return orig_predict(actions, *args, **kwargs)

    planner.predict_flow = spy_predict
    out = planner.get_action(vl, batch)["pred_traj"]

    assert seen_input_dtypes == [torch.bfloat16] * 5
    assert out.dtype == torch.float32
    assert out.shape == (2, 8, 3)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("sampling_method", ["flow", "ddim"])
@pytest.mark.parametrize("use_mask", [False, True])
def test_num_noise_draws_reuses_single_vlm_kv_and_backprops(sampling_method, use_mask, monkeypatch):
    torch.manual_seed(31)
    batch_size = 2
    num_draws = 4
    planner = _make_planner(sampling_method=sampling_method, num_noise_draws=num_draws).train()
    vl, batch = _make_batch(batch_size=batch_size, seq_len=6)
    if use_mask:
        mask = torch.ones(batch_size, 6, dtype=torch.bool)
        mask[1, 4:] = False
        batch["vl_attention_mask"] = mask

    cross_kv_batch_sizes = []
    orig_attn_forward = Attention.forward

    def spy_attn(self, hidden_states, encoder_hidden_states=None, *args, **kwargs):
        if encoder_hidden_states is not None:
            cross_kv_batch_sizes.append((hidden_states.shape[0], encoder_hidden_states.shape[0]))
        return orig_attn_forward(self, hidden_states, encoder_hidden_states, *args, **kwargs)

    monkeypatch.setattr(Attention, "forward", spy_attn)

    out = planner(vl, batch)
    loss = out["loss"]
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()

    # Cross-attention ran with K*B queries against un-repeated B context rows (single K/V projection!)
    assert cross_kv_batch_sizes, "expected cross-attention calls"
    assert all(q_b == batch_size * num_draws and kv_b == batch_size for q_b, kv_b in cross_kv_batch_sizes)
    grads = [p.grad for p in planner.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_invalid_flow_and_noise_draw_args_rejected():
    with pytest.raises(ValueError, match="num_noise_draws"):
        _make_planner(num_noise_draws=0)
    with pytest.raises(ValueError, match="num_noise_draws"):
        _make_planner(num_noise_draws=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="flow_noise_temperature"):
        _make_planner(flow_noise_temperature=-0.1)


def test_replay_allows_flow_inference_overrides_for_zero_retrain_ab(tmp_path):
    ckpt = tmp_path / "last.safetensors"
    ckpt.write_bytes(b"placeholder")
    cfg = OmegaConf.create(
        {
            "agent": {
                "_target_": "drivevla.adapters.navsim.ReCogDriveAgent",
                "vlm_type": "qwen",
                "vlm_size": "small",
                "dit_type": "small",
                "sampling_method": "flow",
                "flow_noise_temperature": 1.0,
                "flow_fp32_ode": False,
                "num_noise_draws": 4,
            }
        }
    )
    save_run_config(cfg, tmp_path)

    replayed, _ = load_replay_config(
        ckpt,
        overrides=["agent.flow_noise_temperature=0.0", "agent.flow_fp32_ode=true"],
    )
    assert replayed.agent.flow_noise_temperature == 0.0
    assert replayed.agent.flow_fp32_ode is True


@pytest.mark.parametrize("tree", ["navsim1.1", "navsim2.0"])
def test_navsim_agent_yaml_declares_flow_and_noise_draw_defaults(tree):
    root = Path(__file__).resolve().parents[1]
    yaml_path = root / tree / "navsim/planning/script/config/common/agent/recogdrive_agent.yaml"
    cfg = OmegaConf.load(yaml_path)
    assert cfg.flow_noise_temperature == 1.0
    assert cfg.flow_fp32_ode is False
    assert cfg.num_noise_draws == 1
