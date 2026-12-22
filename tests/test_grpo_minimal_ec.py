"""Tests for minimal 3-step NAVSIM RL / EC stabilization switches:
1. Axis-weighted mean anchor to frozen ref_policy (SimWAM Eq. 7)
2. Shared initial noise across group G + tie-group skipping (DriveRSI / AUGUstus)
3. Deterministic evaluation with fixed initial noise (DDIM/DDPM/Flow)
"""

import pytest
import torch
from transformers.feature_extraction_utils import BatchFeature

from drivevla.config.replay import ALLOWED_EVAL_AGENT_OVERRIDES
from drivevla.models.recogdrive.diffusion_planner import (
    GRPOConfig,
    ReCogDriveDiffusionPlanner,
    ReCogDriveDiffusionPlannerConfig,
)


def _tiny_planner(sampling_method: str, **grpo_kwargs) -> ReCogDriveDiffusionPlanner:
    grpo_cfg = GRPOConfig(
        sample_time=4,
        reference_policy_checkpoint="__nonexistent_ckpt__.pt",
        **grpo_kwargs,
    )
    cfg = ReCogDriveDiffusionPlannerConfig(
        diffusion_model_cfg={
            "num_heads": 2,
            "head_dim": 8,
            "num_layers": 1,
            "output_dim": 16,
            "dropout": 0.0,
            "attention_bias": True,
            "norm_eps": 1e-5,
            "interleave_attention": True,
            "max_position_embeddings": 8,
        },
        input_embedding_dim=16,
        hidden_size=16,
        action_dim=3,
        action_horizon=8,
        sampling_method=sampling_method,
        num_inference_steps=3,
        grpo=True,
        vlm_size="small",
        vlm_hidden_size=16,
        grpo_cfg=grpo_cfg,
    )
    return ReCogDriveDiffusionPlanner(cfg)


def _dummy_inputs(batch: int = 2):
    vl = torch.randn(batch, 6, 16)
    action_input = BatchFeature(
        data={
            "his_traj": torch.randn(batch, 12),
            "status_feature": torch.randn(batch, 8),
        }
    )
    return vl, action_input


def test_grpo_config_validation_for_minimal_ec_knobs():
    cfg = GRPOConfig(anchor_coef=10.0, anchor_axis_weights=[0.2, 1.0, 1.0], shared_init_noise=True, tie_threshold=0.02)
    assert cfg.anchor_coef == 10.0
    assert cfg.anchor_axis_weights == [0.2, 1.0, 1.0]
    assert cfg.shared_init_noise is True
    assert cfg.tie_threshold == 0.02
    assert "eval_deterministic" in ALLOWED_EVAL_AGENT_OVERRIDES

    with pytest.raises(ValueError, match="anchor_coef"):
        GRPOConfig(anchor_coef=-1.0)
    with pytest.raises(ValueError, match="anchor_axis_weights"):
        GRPOConfig(anchor_axis_weights=[0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="tie_threshold"):
        GRPOConfig(tie_threshold=-0.01)


@pytest.mark.parametrize("sampling_method", ["ddim", "flow"])
def test_shared_init_noise_and_tie_threshold(sampling_method: str):
    torch.manual_seed(42)
    planner = _tiny_planner(
        sampling_method,
        bc_coeff=0.0,
        anchor_coef=5.0,
        anchor_axis_weights=[0.2, 1.0, 1.0],
        shared_init_noise=True,
        tie_threshold=0.02,
    )
    # Scene 0 is tied (std = 0.005 <= 0.02); Scene 1 is untied (std > 0.02)
    fixed_rewards = torch.tensor([0.95, 0.955, 0.96, 0.955, 0.1, 0.9, 0.2, 0.85], dtype=torch.float32)
    planner.reward_fn = lambda trajs, tokens: fixed_rewards

    vl, action_input = _dummy_inputs(batch=2)
    rollout = planner.collect_grpo_rollout(vl, action_input, ["s0", "s1"])

    # 1) Shared initial noise x_1 within each scene's G=4 group, distinct across scenes
    init_states = rollout.chains[:, 0].view(2, 4, 8, 3)
    assert torch.allclose(init_states[0, 0], init_states[0, 1], atol=0.0)
    assert torch.allclose(init_states[0, 0], init_states[0, 3], atol=0.0)
    assert torch.allclose(init_states[1, 0], init_states[1, 2], atol=0.0)
    assert not torch.allclose(init_states[0, 0], init_states[1, 0])

    # 2) Scene 0 advantages are zeroed out; Scene 1 advantages are non-zero; untied_frac == 0.5
    steps = rollout.chains.shape[1] - 1
    adv_per_scene = rollout.adv_weighted.view(2, 4, steps)
    assert torch.all(adv_per_scene[0] == 0.0)
    assert adv_per_scene[1].abs().max().item() > 0.1
    assert rollout.untied_frac.item() == pytest.approx(0.5)

    # 3) Anchor loss starts at exact 0.0 when policy == ref_policy, becomes > 0 after weight perturbation
    out_same = planner.grpo_loss_from_rollout(rollout)
    assert out_same["anchor_loss"].item() == pytest.approx(0.0, abs=1e-7)

    with torch.no_grad():
        for p in planner.model.parameters():
            p.add_(0.05)
    out_moved = planner.grpo_loss_from_rollout(rollout)
    assert out_moved["anchor_loss"].item() > 0.0
    out_moved["loss"].backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in planner.model.parameters())
    assert has_grad


@pytest.mark.parametrize("sampling_method", ["ddim", "flow"])
def test_anchor_axis_weights_asymmetry(sampling_method: str):
    """Verify longitudinal (x) errors carry weight 0.2/2.2 while lateral (y) / heading carry 1.0/2.2."""
    torch.manual_seed(7)
    planner = _tiny_planner(sampling_method, bc_coeff=0.0, anchor_coef=1.0, anchor_axis_weights=[0.2, 1.0, 1.0])
    planner.reward_fn = lambda trajs, tokens: torch.linspace(0.1, 0.9, trajs.shape[0])
    vl, action_input = _dummy_inputs(batch=1)
    rollout = planner.collect_grpo_rollout(vl, action_input, ["s0"])

    # Shift ref_means along x by +1 vs along y by +1: ratio of anchor_loss must be 0.2 : 1.0 = 1 : 5
    base_ref = rollout.ref_means.clone()
    rollout.ref_means = base_ref + torch.tensor([1.0, 0.0, 0.0]).view(1, 1, 1, 3)
    loss_x = planner.grpo_loss_from_rollout(rollout)["anchor_loss"].item()

    rollout.ref_means = base_ref + torch.tensor([0.0, 1.0, 0.0]).view(1, 1, 1, 3)
    loss_y = planner.grpo_loss_from_rollout(rollout)["anchor_loss"].item()

    assert loss_x == pytest.approx(0.2 / 2.2, rel=1e-5)
    assert loss_y == pytest.approx(1.0 / 2.2, rel=1e-5)
    assert loss_y / loss_x == pytest.approx(5.0, rel=1e-5)


@pytest.mark.parametrize("sampling_method", ["ddim", "flow"])
def test_anchor_smooth_zero_on_linear_speedup_and_positive_on_sawtooth(sampling_method: str):
    """Second-difference smoothness anchor must NOT penalize smooth constant-speed speedup,
    while strongly penalizing longitudinal sawtooth / final-waypoint reversal kinks."""
    torch.manual_seed(11)
    planner = _tiny_planner(
        sampling_method,
        bc_coeff=0.0,
        anchor_coef=1.0,
        anchor_axis_weights=[0.0, 1.0, 1.0],
        anchor_smooth_coef=10.0,
    )
    planner.reward_fn = lambda trajs, tokens: torch.linspace(0.1, 0.9, trajs.shape[0])
    vl, action_input = _dummy_inputs(batch=1)
    rollout = planner.collect_grpo_rollout(vl, action_input, ["s0"])
    base_ref = rollout.ref_means.clone()

    # Smooth linear speedup along x: delta_x(h) = 0.1 * (h + 1) -> d2 == 0 everywhere!
    lin_x = torch.arange(1, 9, dtype=torch.float32).view(1, 1, 8, 1) * 0.1
    shift_lin = torch.cat([lin_x, torch.zeros_like(lin_x), torch.zeros_like(lin_x)], dim=-1)
    rollout.ref_means = base_ref - shift_lin
    loss_linear = planner.grpo_loss_from_rollout(rollout)["anchor_loss"].item()
    assert loss_linear == pytest.approx(0.0, abs=1e-6)

    # Sawtooth kink on final waypoint (reversal hack): d2 > 0!
    saw = torch.zeros(1, 1, 8, 3)
    saw[0, 0, -1, 0] = -0.5
    rollout.ref_means = base_ref - saw
    loss_saw = planner.grpo_loss_from_rollout(rollout)["anchor_loss"].item()
    assert loss_saw > 0.1


@pytest.mark.parametrize("sampling_method", ["ddim", "ddpm", "flow"])
def test_eval_deterministic_reproducible_across_calls_and_batch_sizes(sampling_method: str):
    torch.manual_seed(123)
    planner = _tiny_planner(sampling_method)
    planner.eval()
    vl, action_input = _dummy_inputs(batch=2)

    torch.manual_seed(1)
    out1 = planner.get_action(vl, action_input, deterministic=True)["pred_traj"]
    torch.manual_seed(999)
    out2 = planner.get_action(vl, action_input, deterministic=True)["pred_traj"]
    assert torch.allclose(out1, out2, atol=1e-6)

    # Single-sample call must match row 0 of batched call (identical fixed init noise across batch sizes)
    single_in = BatchFeature(
        data={
            "his_traj": action_input["his_traj"][:1],
            "status_feature": action_input["status_feature"][:1],
        }
    )
    out_single = planner.get_action(vl[:1], single_in, deterministic=True)["pred_traj"]
    assert torch.allclose(out_single[0], out1[0], atol=1e-5)
