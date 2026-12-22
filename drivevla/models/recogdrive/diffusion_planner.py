# Copyright 2025 The Xiaomi Corporation. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations

import copy
import functools
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Literal, Optional

import numpy as np
import torch
from timm.models.layers import Mlp
from torch import nn
from torch.distributions import Beta, Normal
import torch.nn.functional as F
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature

from .blocks.encoder import ActionEncoder
from .dit import LightningDiT
from .trajectory_utils import delta_to_waypoint, validate_training_target

WAYPOINT_NORM_MIN = [-1.57, -19.68, -1.67]
WAYPOINT_NORM_MAX = [65.17, 22.32, 1.86]
# 5 s highway-safe defaults for Waymo E2E / PhysicalAI-AV when action_norm_min/max are unset.
WAYPOINT_NORM_MIN_5S = [-5.0, -40.0, -3.141593]
WAYPOINT_NORM_MAX_5S = [150.0, 40.0, 3.141593]
DELTA_NORM_MIN = [-1.62, -9.38, -1.02]
DELTA_NORM_MAX = [29.72, 9.98, 0.86]


@functools.lru_cache(maxsize=None)
def action_norm_bounds(low: tuple, high: tuple, device: torch.device, dtype: torch.dtype):
    """(1, 1, 3) min/max tensors, built once per device and dtype: building them every step syncs the GPU."""
    if any(h <= l for l, h in zip(low, high)):
        raise ValueError("All action norm max values must be greater than min values.")
    return (torch.tensor(low, device=device, dtype=dtype).view(1, 1, -1),
            torch.tensor(high, device=device, dtype=dtype).view(1, 1, -1))

@dataclass
class FlowConfig:
    """Configuration specific to Flow Matching."""
    noise_beta_alpha: float = 1.5
    noise_beta_beta: float = 1.0
    noise_s: float = 0.999
    num_timestep_buckets: int = 1000
    noise_temperature: float = 1.0
    fp32_ode: bool = False

@dataclass
class DDPMConfig:
    """Configuration specific to DDPM."""
    num_train_timesteps: int = 100

@dataclass
class DDIMConfig:
    """Configuration specific to DDIM."""
    num_train_timesteps: int = 100
    ddim_eta: float = 0.0

@dataclass
class GRPOConfig:
    """Configuration specific to GRPO training."""
    denoised_clip_value: float = 1.0
    eval_randn_clip_value: float = 1.0
    randn_clip_value: float = 5.0
    final_action_clip_value: float = 1.0
    eps_clip_value: Optional[float] = None
    eval_min_sampling_denoising_std: float = 0.0001
    min_sampling_denoising_std: float = 0.04
    min_logprob_denoising_std: float = 0.1
    clip_advantage_lower_quantile: float = 0.0
    clip_advantage_upper_quantile: float = 1.0
    gamma_denoising: float = 0.6
    flow_noise_level: float = 0.7
    flow_sde_type: Literal['sde', 'cps'] = 'sde'
    # PPO inner updates; main mode requires one.
    num_iterations: int = 1
    clip_eps: float = 0.2
    kl_coef: float = 0.0
    bc_coeff: float = 0.1
    anchor_coef: float = 0.0
    anchor_axis_weights: List[float] = field(default_factory=lambda: [0.2, 1.0, 1.0])
    anchor_smooth_coef: float = 0.0
    shared_init_noise: bool = False
    tie_threshold: float = 0.0
    sample_time: int = 8

    reference_policy_checkpoint: str = "/path/to/IL_Model.ckpt"
    # ``main`` matches the historical REINFORCE loss. Flow applies it to Flow
    # log-probabilities, which is an extension of the legacy DDIM setup.
    objective: Literal["main", "ppo"] = "main"

    def __post_init__(self):
        self.validate()

    def validate(self):
        if int(self.sample_time) < 2:
            raise ValueError("GRPO sample_time must be at least 2 for group-relative advantages")
        if self.objective not in ("main", "ppo"):
            raise ValueError(f"Unsupported GRPO objective: {self.objective!r}; expected 'main' or 'ppo'.")
        if self.objective == "main" and int(self.num_iterations) != 1:
            raise ValueError("GRPO objective 'main' requires num_iterations=1; use 'ppo' for rollout reuse.")
        if self.objective == "main" and float(self.kl_coef) != 0:
            raise ValueError("GRPO objective 'main' matches the historical loss only with kl_coef=0; use 'ppo' for KL.")
        if not math.isfinite(float(self.anchor_coef)) or float(self.anchor_coef) < 0.0:
            raise ValueError(f"GRPO anchor_coef must be finite and >= 0, got {self.anchor_coef!r}")
        if not math.isfinite(float(self.anchor_smooth_coef)) or float(self.anchor_smooth_coef) < 0.0:
            raise ValueError(f"GRPO anchor_smooth_coef must be finite and >= 0, got {self.anchor_smooth_coef!r}")
        weights = list(self.anchor_axis_weights)
        if not weights or any(not math.isfinite(float(w)) or float(w) < 0.0 for w in weights) or sum(float(w) for w in weights) <= 0.0:
            raise ValueError(f"GRPO anchor_axis_weights must be non-negative finite numbers with positive sum, got {self.anchor_axis_weights!r}")
        if not math.isfinite(float(self.tie_threshold)) or float(self.tie_threshold) < 0.0:
            raise ValueError(f"GRPO tie_threshold must be finite and >= 0, got {self.tie_threshold!r}")
        if type(self.shared_init_noise) is not bool:
            raise ValueError(f"GRPO shared_init_noise must be a boolean, got {self.shared_init_noise!r}")


@dataclass
class GRPORollout:
    """Cached generation for μ inner updates. π_old is old_logprobs, not a weight copy. vl holds one row per
    sample; the *_rep inputs and chains one per trajectory, a sample's G trajectories in a row."""
    his_rep: torch.Tensor
    status_rep: torch.Tensor
    vl: torch.Tensor
    his: torch.Tensor
    status: torch.Tensor
    chains: torch.Tensor
    old_logprobs: torch.Tensor
    adv_weighted: torch.Tensor
    teacher_chains: Optional[torch.Tensor]
    ref_logprobs: Optional[torch.Tensor]
    reward_mean: torch.Tensor
    vl_attention_mask: Optional[torch.Tensor] = None  # One row per scene, shared by its trajectories and steps.
    ref_means: Optional[torch.Tensor] = None
    untied_frac: Optional[torch.Tensor] = None


def clipped_pg_loss(
    logp: torch.Tensor,
    logp_old: torch.Tensor,
    adv: torch.Tensor,
    clip_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """TRL/DeepSeek GRPO clip. μ=1 with logp_old=logp.detach() has the same ∇logπ as REINFORCE."""
    ratio = (logp - logp_old).exp()
    loss = -torch.mean(torch.min(ratio * adv, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv))
    return loss, ratio


@dataclass
class ReCogDriveDiffusionPlannerConfig(PretrainedConfig):
    """A refined configuration for the ReCogDriveDiffusionPlanner."""
    # --- Core Architecture ---
    diffusion_model_cfg: dict = field(default_factory=dict)
    input_embedding_dim: int = 1536
    hidden_size: int = 1024
    action_dim: int = 3
    action_horizon: int = 8
    add_pos_embed: bool = True
    max_seq_len: int = 8

    sampling_method: Literal['flow', 'ddpm', 'ddim'] = 'ddim'
    num_inference_steps: int = 5
    num_noise_draws: int = 1
    grpo: bool = False
    vlm_size: str = 'large'
    vlm_hidden_size: Optional[int] = None
    training_target: Literal['waypoint', 'delta'] = 'waypoint'
    delta_interval_length: float = 0.5
    # (x, y, heading) range mapped to [-1, 1]; sampled actions are clipped to it.
    # None = NAVSIM 4 s statistics for <=4 s horizons, or 5 s highway-safe bounds for >4 s horizons.
    action_norm_min: Optional[List[float]] = None
    action_norm_max: Optional[List[float]] = None
    
    flow_cfg: FlowConfig = field(default_factory=FlowConfig)
    ddpm_cfg: DDPMConfig = field(default_factory=DDPMConfig)
    ddim_cfg: DDIMConfig = field(default_factory=DDIMConfig)
    grpo_cfg: GRPOConfig = field(default_factory=GRPOConfig)


class ReCogDriveDiffusionPlanner(nn.Module):
    config_class = ReCogDriveDiffusionPlannerConfig

    def __init__(self, config: ReCogDriveDiffusionPlannerConfig):
        super().__init__()
        self.config = config
        validate_training_target(config.training_target)
        num_draws = getattr(config, "num_noise_draws", 1)
        if isinstance(num_draws, bool) or not isinstance(num_draws, int) or num_draws < 1:
            raise ValueError(f"num_noise_draws must be a positive integer, got {num_draws!r}")
        
        self.model = LightningDiT(**config.diffusion_model_cfg)

        self.his_traj_encoder = Mlp(
            in_features=12,
            hidden_features=config.hidden_size,
            out_features=config.input_embedding_dim,
            norm_layer=nn.LayerNorm
        )

        self.ego_status_encoder = Mlp(
            in_features=8,
            hidden_features=config.hidden_size,
            out_features=config.input_embedding_dim,
            norm_layer=nn.LayerNorm
        )

        self.action_encoder = ActionEncoder(
            action_dim=config.action_dim,
            hidden_size=config.input_embedding_dim,
        )
        feature_dim = config.vlm_hidden_size
        if feature_dim is None:
            feature_dim = 3584 if config.vlm_size == "large" else 1536
        self.feature_encoder = nn.Linear(feature_dim, config.input_embedding_dim)
            
        self.fusion_projector = nn.Linear(config.input_embedding_dim * 3, config.input_embedding_dim)

        self.action_decoder = Mlp(
            in_features=self.model.output_dim,
            hidden_features=config.hidden_size,
            out_features=config.action_dim,
            norm_layer=nn.LayerNorm
        )
        
        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, config.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        
        if self.config.sampling_method == 'flow':
            self.init_flow_sampler(config.flow_cfg)
        elif self.config.sampling_method == 'ddpm':
            self.init_ddpm_sampler(config.ddpm_cfg)
        elif self.config.sampling_method == 'ddim':
            self.init_ddim_sampler(config.ddim_cfg)

        if config.grpo:
            self.init_grpo(config.grpo_cfg)

    def init_flow_sampler(self, cfg: FlowConfig):
        """Initializes components required for Flow Matching."""
        temp = float(getattr(cfg, "noise_temperature", 1.0))
        if not math.isfinite(temp) or temp < 0.0:
            raise ValueError(f"flow_cfg.noise_temperature must be finite and >= 0, got {temp!r}")
        self.beta_dist = Beta(cfg.noise_beta_alpha, cfg.noise_beta_beta)
        self._device_beta_dists: Dict[torch.device, Beta] = {}
        self.num_timestep_buckets = cfg.num_timestep_buckets

    def init_ddpm_sampler(self, cfg: DDPMConfig):
        """Initializes buffers required for DDPM, using original naming."""
        self.ddpm_num_train_timesteps = cfg.num_train_timesteps
        ddpm_betas = self.cosine_beta_schedule(cfg.num_train_timesteps)
        self.register_buffer('ddpm_betas', ddpm_betas)

        ddpm_alphas = 1.0 - ddpm_betas
        self.register_buffer('ddpm_alphas', ddpm_alphas)

        ddpm_alphas_cumprod = torch.cumprod(ddpm_alphas, dim=0)
        self.register_buffer('ddpm_alphas_cumprod', ddpm_alphas_cumprod)

        ddpm_alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), ddpm_alphas_cumprod[:-1]])
        self.register_buffer('ddpm_alphas_cumprod_prev', ddpm_alphas_cumprod_prev)

        self.register_buffer('ddpm_sqrt_alphas_cumprod', torch.sqrt(ddpm_alphas_cumprod))
        self.register_buffer('ddpm_sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - ddpm_alphas_cumprod))
        self.register_buffer('ddpm_sqrt_recip_alphas_cumprod', torch.sqrt(1.0 / ddpm_alphas_cumprod))
        self.register_buffer('ddpm_sqrt_recipm1_alphas_cumprod', torch.sqrt(1.0 / ddpm_alphas_cumprod - 1.0))

        ddpm_var = ddpm_betas * (1.0 - ddpm_alphas_cumprod_prev) / (1.0 - ddpm_alphas_cumprod)
        self.register_buffer('ddpm_var', ddpm_var)
        self.register_buffer('ddpm_logvar_clipped', torch.log(ddpm_var.clamp(min=1e-20)))
        
        self.register_buffer('ddpm_mu_coef1', ddpm_betas * torch.sqrt(ddpm_alphas_cumprod_prev) / (1.0 - ddpm_alphas_cumprod))
        self.register_buffer('ddpm_mu_coef2', (1.0 - ddpm_alphas_cumprod_prev) * torch.sqrt(ddpm_alphas) / (1.0 - ddpm_alphas_cumprod))

    def ddpm_inference_timesteps(self) -> List[int]:
        num_train = self.config.ddpm_cfg.num_train_timesteps
        num_infer = self.config.num_inference_steps
        step_size = max(num_train // num_infer, 1)
        return list(reversed(range(0, num_train, step_size)))

    def init_ddim_sampler(self, cfg: DDIMConfig):
        """Initializes buffers required for DDIM sampling, using original naming."""
        self.init_ddpm_sampler(DDPMConfig(num_train_timesteps=cfg.num_train_timesteps))

        self.eta = EtaFixed(base_eta=1.0).to(self.device)
        for param in self.eta.parameters():
            param.requires_grad = False
        ddim_steps = self.config.num_inference_steps
        self.ddim_steps = ddim_steps
        self.ft_denoising_steps = ddim_steps
        ddim_eta = cfg.ddim_eta 

        self.ddpm_num_train_timesteps = cfg.num_train_timesteps
        step_ratio = self.ddpm_num_train_timesteps // ddim_steps
        ddim_t = torch.arange(0, ddim_steps) * step_ratio
        self.register_buffer('ddim_t_schedule', ddim_t.long()) # Die originalen Zeitpunkte

        ddim_alphas = self.ddpm_alphas_cumprod[self.ddim_t_schedule].clone().to(torch.float32)
        ddim_alphas_prev = torch.cat([
            torch.tensor([1.0], dtype=torch.float32),
            self.ddpm_alphas_cumprod[self.ddim_t_schedule[:-1]]
        ])
        ddim_sqrt_one_minus_alphas = (1.0 - ddim_alphas) ** 0.5

        ddim_sigmas = ddim_eta * (
            (1 - ddim_alphas_prev) / (1 - ddim_alphas) *
            (1 - ddim_alphas / ddim_alphas_prev)
        )**0.5

        # Flip all for sampling order (T -> 0)
        def flip_buffer(name, tensor):
            self.register_buffer(name, torch.flip(tensor, [0]))

        flip_buffer('ddim_t', self.ddim_t_schedule)
        self.ddim_timesteps = torch.flip(ddim_t, [0]).tolist()  # host ints: the sampling loop never reads the GPU
        flip_buffer('ddim_alphas', ddim_alphas)
        flip_buffer('ddim_alphas_sqrt', torch.sqrt(ddim_alphas))
        flip_buffer('ddim_alphas_prev', ddim_alphas_prev)
        flip_buffer('ddim_sqrt_one_minus_alphas', ddim_sqrt_one_minus_alphas)
        flip_buffer('ddim_sigmas', ddim_sigmas)

    def init_grpo(self, cfg: GRPOConfig):
        """Initializes components and hyperparameters for GRPO training."""
        cfg.validate()
        self.grpo_objective = cfg.objective
        self.denoised_clip_value = cfg.denoised_clip_value
        self.eval_randn_clip_value = cfg.eval_randn_clip_value
        self.randn_clip_value = cfg.randn_clip_value
        self.final_action_clip_value = cfg.final_action_clip_value
        self.eps_clip_value = cfg.eps_clip_value
        self.eval_min_sampling_denoising_std = cfg.eval_min_sampling_denoising_std
        self.min_sampling_denoising_std = cfg.min_sampling_denoising_std
        self.min_logprob_denoising_std = cfg.min_logprob_denoising_std
        self.clip_advantage_lower_quantile = cfg.clip_advantage_lower_quantile
        self.clip_advantage_upper_quantile = cfg.clip_advantage_upper_quantile
        self.gamma_denoising = cfg.gamma_denoising
        self.flow_noise_level = cfg.flow_noise_level
        self.flow_sde_type = cfg.flow_sde_type
        self.num_iterations = max(int(cfg.num_iterations), 1)
        self.clip_eps = float(cfg.clip_eps)
        self.kl_coef = float(cfg.kl_coef)
        self.bc_coeff = float(cfg.bc_coeff)
        self.anchor_coef = float(cfg.anchor_coef)
        self.anchor_axis_weights = [float(w) for w in cfg.anchor_axis_weights]
        self.anchor_smooth_coef = float(cfg.anchor_smooth_coef)
        if self.anchor_coef > 0 and len(self.anchor_axis_weights) != self.config.action_dim:
            raise ValueError(
                f"anchor_axis_weights length ({len(self.anchor_axis_weights)}) must match action_dim ({self.config.action_dim})"
            )
        self.shared_init_noise = bool(cfg.shared_init_noise)
        self.tie_threshold = float(cfg.tie_threshold)
        self.sample_time = int(cfg.sample_time)
        # (trajectories (N, T, 3), scene tokens) -> rewards (N,); set by the benchmark adapter.
        self.reward_fn: Optional[Callable[[torch.Tensor, List[str]], torch.Tensor]] = None
        
        try:
            from pathlib import Path
            from drivevla.distributed.checkpoint import load_model_checkpoint

            state_dict, _ = load_model_checkpoint(Path(cfg.reference_policy_checkpoint))
            model_dict = self.state_dict()
            filtered_ckpt = {}
            skipped_backbone = 0
            for k, v in state_dict.items():
                kk = k[len("agent."):] if k.startswith("agent.") else k
                if kk.startswith("backbone."):
                    skipped_backbone += 1
                    continue
                if kk.startswith("action_head."):
                    k2 = kk[len("action_head."):]
                else:
                    k2 = kk
                if k2 in model_dict and v.shape == model_dict[k2].shape:
                    filtered_ckpt[k2] = v
                else:
                    expected = tuple(model_dict[k2].shape) if k2 in model_dict else "missing"
                    print(f"Skip loading '{k}' → '{k2}' (checkpoint shape {tuple(v.shape)} vs model shape {expected})")
            if skipped_backbone:
                print(f"Skipped {skipped_backbone} backbone tensors while loading planner reference policy.")
            # exported checkpoints hold the trainable weights only; frozen ones (eta) keep their configured values
            missing = self.load_state_dict(filtered_ckpt, strict=False).missing_keys
            trainable = {name for name, p in self.named_parameters() if p.requires_grad}
            if trainable & set(missing):
                raise RuntimeError(f"reference policy checkpoint lacks trainable weights: {sorted(trainable & set(missing))[:5]}")
        except FileNotFoundError:
            print(f"Warning: GRPO checkpoint not found at {cfg.reference_policy_checkpoint}. Skipping loading.")
        
        self.old_policy = copy.deepcopy(self)
        self.old_policy.eval()
        for param in self.old_policy.parameters():
            param.requires_grad = False
        # paper π_ref (BC/KL). DeepSeek π_old is old_logprobs on the rollout, not this copy.
        self.ref_policy = self.old_policy

    @staticmethod
    def cosine_beta_schedule(timesteps: int, s: float = 0.008, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """
        Calculates a cosine noise schedule as proposed in the iDDPM paper.
        
        This method is static as it does not depend on the instance's state.
        """
        steps = timesteps + 1
        x = np.linspace(0, steps, steps)
        alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas_clipped = np.clip(betas, a_min=0, a_max=0.999)
        return torch.tensor(betas_clipped, dtype=dtype)

    def extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: tuple, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """
        Extracts values from tensor `a` at indices `t` and reshapes them
        to be broadcastable with a tensor of shape `x_shape`.
        """
        b, *_ = t.shape
        if a.device != t.device:
            a = a.to(device=t.device)
        out = a.gather(-1, t)
        target = dtype or next(self.parameters()).dtype
        if out.dtype != target:
            out = out.to(target)
        return out.reshape(b, *((1,) * (len(x_shape) - 1)))

    @staticmethod
    def make_timesteps(batch_size: int, i: int, device: torch.device) -> torch.Tensor:
        """
        Creates a tensor of a constant value `i` for a given batch size and device.
        
        This method is static as it does not depend on the instance's state.
        """
        t = torch.full((batch_size,), i, device=device, dtype=torch.long)
        return t


    def sample_time(self, batch_size, device, dtype):
        """Samples time for training based on the sampling method."""
        if self.config.sampling_method == 'flow':
            dev = torch.device(device)
            if dev.type == "cpu":
                dist = self.beta_dist
            else:
                dists = getattr(self, "_device_beta_dists", None)
                if dists is None:
                    dists = {}
                    self._device_beta_dists = dists
                dist = dists.get(dev)
                if dist is None:
                    cfg = self.config.flow_cfg
                    dist = Beta(
                        torch.tensor(cfg.noise_beta_alpha, device=dev, dtype=torch.float32),
                        torch.tensor(cfg.noise_beta_beta, device=dev, dtype=torch.float32),
                    )
                    dists[dev] = dist
            sample = dist.sample([batch_size]).to(dtype=dtype)
            return (self.config.flow_cfg.noise_s - sample) / self.config.flow_cfg.noise_s
        elif self.config.sampling_method in ['ddpm', 'ddim']:
            return torch.randint(0, self.ddpm_num_train_timesteps, (batch_size,), device=device).long()
        else:
            raise ValueError(f"Unsupported sampling method: {self.config.sampling_method}")


    def _prepare_vl_context(
        self,
        vl_features: torch.Tensor,
        num_queries: int,
        vl_attention_mask: Optional[torch.Tensor],
        *,
        precompute_kv: bool = False,
    ):
        """Mask, pool, and optionally precompute cross-attention (K, V) once per scene batch."""
        if vl_attention_mask is None:
            masked_vl = vl_features
            pooled = vl_features.mean(1)
        else:
            if vl_attention_mask.shape != vl_features.shape[:2]:
                raise ValueError("vl_attention_mask must match the scene and token dimensions of vl_features")
            vl_attention_mask = vl_attention_mask.to(device=vl_features.device, dtype=torch.bool)
            masked_vl = vl_features.masked_fill(~vl_attention_mask.unsqueeze(-1), 0)
            accum_dtype = torch.float32 if masked_vl.dtype in (torch.float16, torch.bfloat16) else masked_vl.dtype
            count = vl_attention_mask.sum(1, keepdim=True).clamp_min(1)
            pooled = (masked_vl.sum(1, dtype=accum_dtype) / count).to(masked_vl.dtype)
        repeat_factor = num_queries // masked_vl.shape[0]
        if repeat_factor > 1:
            pooled = pooled.repeat_interleave(repeat_factor, 0)
        pooled = pooled.unsqueeze(1).repeat(1, self.config.action_horizon, 1)
        cross_kv_cache = self.model.precompute_cross_kv(masked_vl) if precompute_kv else None
        return masked_vl, pooled, vl_attention_mask, cross_kv_cache

    def _decode_actions(
        self, action_features: torch.Tensor, timesteps: torch.Tensor, vl_features: torch.Tensor,
        his_traj_features: torch.Tensor, ego_status_features: torch.Tensor, vl_attention_mask: Optional[torch.Tensor],
        prepared_vl=None,
    ) -> torch.Tensor:
        """Use the same valid image/text tokens for pooling and every cross-attention layer."""
        if prepared_vl is None:
            masked_vl, pooled, vl_attention_mask, cross_kv_cache = self._prepare_vl_context(
                vl_features, his_traj_features.shape[0], vl_attention_mask, precompute_kv=False,
            )
        else:
            masked_vl, pooled, vl_attention_mask, cross_kv_cache = prepared_vl
        fused = self.fusion_projector(torch.cat((his_traj_features, pooled, action_features), dim=2))
        output = self.model(hidden_states=fused, encoder_hidden_states=masked_vl,
                            conditioning_features=ego_status_features, timesteps=timesteps,
                            encoder_attention_mask=vl_attention_mask, cross_kv_cache=cross_kv_cache)
        return self.action_decoder(output)

    def p_mean_variance(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        index: torch.Tensor,
        vl_features: torch.Tensor,
        his_traj_features: torch.Tensor,
        ego_status_features: torch.Tensor,
        deterministic: bool = True,
        vl_attention_mask: Optional[torch.Tensor] = None,
        prepared_vl=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Calculates the mean and log variance of the reverse process p(x_{t-1} | x_t).
        Also returns the predicted x0.
        """
        model_dtype = next(self.model.parameters()).dtype
        x = x.to(model_dtype)
        action_features = self.action_encoder(x, t)
        if hasattr(self, 'position_embedding'):
            action_features = action_features + self.position_embedding.weight[:action_features.shape[1]]

        # Schedule arithmetic stays in fp32: in bf16, alphas close to 1 round to 1 and 1 - alpha becomes 0.
        f32 = torch.float32
        pred_noise = self._decode_actions(action_features, t, vl_features, his_traj_features, ego_status_features,
                                          vl_attention_mask, prepared_vl=prepared_vl).float()
        x = x.float()

        if self.config.sampling_method == 'ddpm':
            x_recon = self.extract(self.ddpm_sqrt_recip_alphas_cumprod, t, x.shape, f32) * x - \
                      self.extract(self.ddpm_sqrt_recipm1_alphas_cumprod, t, x.shape, f32) * pred_noise
        elif self.config.sampling_method == 'ddim':
            alpha_t = self.extract(self.ddim_alphas, index, x.shape, f32)
            sqrt_one_minus_alpha_t = self.extract(self.ddim_sqrt_one_minus_alphas, index, x.shape, f32)
            x_recon = (x - sqrt_one_minus_alpha_t * pred_noise) / (alpha_t**0.5)
        else:
             raise ValueError(f"p_mean_variance not supported for method: {self.config.sampling_method}")

        denoised_clip_value = getattr(self, 'denoised_clip_value', 1.0)
        x_recon.clamp_(-denoised_clip_value, denoised_clip_value)

        if self.config.sampling_method == 'ddpm':
            model_mean = self.extract(self.ddpm_mu_coef1, t, x.shape, f32) * x_recon + \
                         self.extract(self.ddpm_mu_coef2, t, x.shape, f32) * x
            model_log_variance = self.extract(self.ddpm_logvar_clipped, t, x.shape, f32)
        elif self.config.sampling_method == 'ddim':
            alpha_prev = self.extract(self.ddim_alphas_prev, index, x.shape, f32)
            
            pred_noise = (x - (alpha_t**0.5) * x_recon) / sqrt_one_minus_alpha_t

            eps_clip_value = getattr(self, 'eps_clip_value', None)
            if eps_clip_value is not None:
                pred_noise.clamp_(-eps_clip_value, eps_clip_value)

            if deterministic:
                etas = torch.zeros((x.shape[0], 1, 1), device=x.device)
            else:
                etas = self.eta(x).unsqueeze(1).float()

            sigma = (
                etas
                * ((1 - alpha_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_prev)).clamp(min=0) ** 0.5
            ).clamp_(min=1e-10)

            pred_dir_xt = (1.0 - alpha_prev - sigma**2).clamp(min=0).sqrt() * pred_noise
            model_mean = (alpha_prev**0.5) * x_recon + pred_dir_xt
            model_log_variance = torch.log(sigma**2 + 1e-20)

        return model_mean.to(model_dtype), model_log_variance.to(model_dtype), x_recon.to(model_dtype)

    def predict_flow(
        self,
        actions: torch.Tensor,
        t_batch: torch.Tensor,
        vl_features: torch.Tensor,
        his_traj_features: torch.Tensor,
        ego_status_features: torch.Tensor,
        vl_attention_mask: Optional[torch.Tensor] = None,
        prepared_vl=None,
    ) -> torch.Tensor:
        action_features = self.action_encoder(actions, t_batch)
        if hasattr(self, 'position_embedding'):
            action_features = action_features + self.position_embedding.weight[:action_features.shape[1]]

        return self._decode_actions(action_features, t_batch, vl_features, his_traj_features, ego_status_features,
                                    vl_attention_mask, prepared_vl=prepared_vl)

    def flow_sde_step_with_logprob(
        self,
        sample: torch.Tensor,
        pred_flow: torch.Tensor,
        t_cont: torch.Tensor,
        next_t_cont: torch.Tensor,
        next_sample: Optional[torch.Tensor] = None,
        noise_level: Optional[float] = None,
        sde_type: Optional[str] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Flow-GRPO transition from t to t + dt with log-probability."""
        noise_level = self.flow_noise_level if noise_level is None else noise_level
        sde_type = self.flow_sde_type if sde_type is None else sde_type

        sample_f = sample.float()
        pred_flow_f = pred_flow.float()
        if next_sample is not None:
            next_sample = next_sample.float()

        shape = (sample_f.shape[0],) + (1,) * (sample_f.ndim - 1)
        t = t_cont.float().view(shape)
        next_t = next_t_cont.float().view(shape)
        dt = (next_t - t).clamp(min=1e-6)

        if noise_level <= 0:
            mean = sample_f + pred_flow_f * dt
            log_prob = torch.zeros(sample_f.shape[0], device=sample_f.device, dtype=sample_f.dtype)
            return mean.to(sample.dtype), log_prob, mean, torch.zeros_like(dt)

        mean = sample_f + pred_flow_f * dt
        if sde_type == 'sde':
            std_dev_t = noise_level * torch.sqrt((1.0 - next_t).clamp(min=0.0))
            transition_std = (std_dev_t * torch.sqrt(dt)).clamp(min=1e-6)

            if next_sample is None:
                next_sample_out = (mean + transition_std * torch.randn_like(sample_f)).to(sample.dtype)
                next_sample_f = next_sample_out.float()
            else:
                next_sample_out = next_sample.to(sample.dtype)
                next_sample_f = next_sample

            log_prob = (
                -((next_sample_f.detach() - mean) ** 2) / (2.0 * transition_std.square())
                - torch.log(transition_std)
                - 0.5 * math.log(2.0 * math.pi)
            )
        elif sde_type == 'cps':
            std_dev_t = (1.0 - next_t).clamp(min=0.0) * math.sin(noise_level * math.pi / 2.0)
            transition_std = std_dev_t.clamp(min=1e-6)

            if next_sample is None:
                next_sample_out = (mean + transition_std * torch.randn_like(sample_f)).to(sample.dtype)
                next_sample_f = next_sample_out.float()
            else:
                next_sample_out = next_sample.to(sample.dtype)
                next_sample_f = next_sample

            log_prob = (
                -((next_sample_f.detach() - mean) ** 2) / (2.0 * transition_std.square())
                - torch.log(transition_std)
                - 0.5 * math.log(2.0 * math.pi)
            )
        else:
            raise ValueError(f"Unsupported flow_sde_type: {sde_type!r}")

        log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))
        return next_sample_out, log_prob, mean, std_dev_t

    def forward(self, vl_features: torch.Tensor, action_input: BatchFeature) -> BatchFeature:
        """
        Computes the training loss for a given batch.

        Args:
            vl_features (torch.Tensor): The vision-language features from the backbone.
            action_input (BatchFeature): A batch containing ground truth actions and other conditioning.

        Returns:
            BatchFeature: A batch containing the computed loss.
        """
        
        vl_embeds = self.feature_encoder(vl_features)
        his_traj_features = self.his_traj_encoder(
            action_input.his_traj.unsqueeze(1)
        ).repeat(1, self.config.action_horizon, 1)
        ego_status_features = self.ego_status_encoder(action_input.status_feature)
        
        gt_actions = self.norm_odo(action_input.action)
        num_draws = getattr(self.config, "num_noise_draws", 1)
        if isinstance(num_draws, bool) or not isinstance(num_draws, int) or num_draws < 1:
            raise ValueError(f"num_noise_draws must be a positive integer, got {num_draws!r}")
        if num_draws > 1:
            # Reuse the single VLM forward and cross-attention K/V projections across K independent draws.
            gt_actions = gt_actions.repeat_interleave(num_draws, dim=0)
            his_traj_features = his_traj_features.repeat_interleave(num_draws, dim=0)
            ego_status_features = ego_status_features.repeat_interleave(num_draws, dim=0)

        if self.config.sampling_method == 'flow':
            noise = torch.randn_like(gt_actions)
            t_cont = self.sample_time(gt_actions.shape[0], device=gt_actions.device, dtype=gt_actions.dtype)
            t_cont_reshaped = t_cont[:, None, None]
            
            noisy_actions = (1 - t_cont_reshaped) * noise + t_cont_reshaped * gt_actions
            target = gt_actions - noise
            t_discrete = (t_cont * self.num_timestep_buckets).long()
        else: 
            noise = torch.randn_like(gt_actions)
            t_discrete = self.sample_time(gt_actions.shape[0], device=gt_actions.device, dtype=gt_actions.dtype)
            
            noisy_actions = (
                self.extract(self.ddpm_sqrt_alphas_cumprod, t_discrete, gt_actions.shape) * gt_actions +
                self.extract(self.ddpm_sqrt_one_minus_alphas_cumprod, t_discrete, gt_actions.shape) * noise
            )
            
            target = noise

        action_features = self.action_encoder(noisy_actions, t_discrete)
        if hasattr(self, 'position_embedding'):
            action_features = action_features + self.position_embedding.weight[:action_features.shape[1]]
        prediction = self._decode_actions(action_features, t_discrete, vl_embeds, his_traj_features,
                                          ego_status_features, getattr(action_input, "vl_attention_mask", None))
        loss = F.mse_loss(prediction, target, reduction='mean')

        return BatchFeature(data={"loss": loss})

    def get_action(
        self,
        vl_features: torch.Tensor,
        action_input: BatchFeature,
        init_actions: Optional[torch.Tensor] = None,
        deterministic: bool = False
    ) -> BatchFeature:
        """
        Generates action trajectories via the configured sampling method.

        This method strictly preserves the original logic for each sampler,
        including specific clipping and noise handling for DDPM and DDIM.

        Args:
            vl_features (torch.Tensor): Vision-language features from the backbone.
            action_input (BatchFeature): Input containing conditioning features like
                historical trajectory and ego status.
            init_actions (Optional[torch.Tensor]): An initial trajectory to start
                the denoising from. If None, starts from pure noise.
            deterministic (bool): If True, DDIM sampling will be deterministic (eta=0).

        Returns:
            BatchFeature: A batch containing the final predicted trajectory.
        """
        vl_embeds = self.feature_encoder(vl_features)
        vl_attention_mask = getattr(action_input, "vl_attention_mask", None)
        
        history_embeds = self.his_traj_encoder(
            action_input.his_traj.unsqueeze(1)
        ).repeat(1, self.config.action_horizon, 1)

        ego_embeds = self.ego_status_encoder(
            action_input.status_feature
        )

        B, D = vl_embeds.shape[0], self.config.action_dim
        device, dtype = vl_embeds.device, vl_embeds.dtype
        prepared_vl = self._prepare_vl_context(vl_embeds, B, vl_attention_mask, precompute_kv=True)

        if init_actions is not None:
            current_actions = init_actions
        elif self.config.sampling_method == 'flow':
            noise_temp = float(getattr(self.config.flow_cfg, "noise_temperature", 1.0))
            if not math.isfinite(noise_temp) or noise_temp < 0.0:
                raise ValueError(f"flow_cfg.noise_temperature must be finite and >= 0, got {noise_temp!r}")
            if deterministic or noise_temp == 0.0:
                current_actions = torch.zeros((B, self.config.action_horizon, D), device=device, dtype=dtype)
            else:
                current_actions = torch.randn((B, self.config.action_horizon, D), device=device, dtype=dtype)
                if noise_temp != 1.0:
                    current_actions = current_actions * noise_temp
        else:
            if deterministic:
                gen = torch.Generator(device="cpu").manual_seed(0)
                base_noise = torch.randn((1, self.config.action_horizon, D), generator=gen, dtype=torch.float32)
                current_actions = base_noise.to(device=device, dtype=dtype).expand(B, -1, -1).clone()
            else:
                current_actions = torch.randn(
                    (B, self.config.action_horizon, D), device=device, dtype=dtype
                )

        if self.config.sampling_method == 'flow':
            dt = 1.0 / self.config.num_inference_steps
            fp32_ode = bool(getattr(self.config.flow_cfg, "fp32_ode", False))
            if fp32_ode:
                current_actions = current_actions.float()
            for step in range(self.config.num_inference_steps):
                idx = int(step / self.config.num_inference_steps * self.config.flow_cfg.num_timestep_buckets)
                t = torch.full((B,), idx, device=device, dtype=torch.long)
                flow_in = current_actions.to(dtype) if fp32_ode else current_actions
                pred_flow = self.predict_flow(flow_in, t, vl_embeds, history_embeds, ego_embeds,
                                              vl_attention_mask, prepared_vl=prepared_vl)
                if fp32_ode:
                    current_actions = current_actions + dt * pred_flow.float()
                else:
                    current_actions = current_actions + dt * pred_flow

        elif self.config.sampling_method == 'ddpm':
            timesteps_to_iterate = self.ddpm_inference_timesteps()
            for i, t_int in enumerate(timesteps_to_iterate):
                t_batch = self.make_timesteps(B, t_int, device)
                index_batch = self.make_timesteps(B, i, device)

                mean, logvar, _ = self.p_mean_variance(
                    current_actions, t_batch, index_batch, vl_embeds, history_embeds, ego_embeds, deterministic,
                    vl_attention_mask, prepared_vl=prepared_vl,
                )

                noise_sample = torch.randn_like(current_actions)
                std = torch.exp(0.5 * logvar)

                std = std.to(dtype)

                if deterministic or t_int == 0:
                    std.zero_()
                else:
                    std = torch.clamp(std, min=1e-3)

                if hasattr(self, 'eval_randn_clip_value') and self.eval_randn_clip_value is not None:
                    noise_sample.clamp_(-self.eval_randn_clip_value, self.eval_randn_clip_value)

                current_actions = mean + std * noise_sample
                
                if hasattr(self, 'final_action_clip_value') and self.final_action_clip_value is not None and i == len(timesteps_to_iterate) - 1:
                    current_actions.clamp_(-self.final_action_clip_value, self.final_action_clip_value)

        elif self.config.sampling_method == 'ddim':
            eval_min_sampling_denoising_std = getattr(self, 'eval_min_sampling_denoising_std', 0.0001)
            eval_randn_clip_value = getattr(self, 'eval_randn_clip_value', 1.0)
            for i in range(self.ddim_steps):
                t_batch = self.make_timesteps(B, self.ddim_timesteps[i], device)
                index_batch = self.make_timesteps(B, i, device)

                mean, logvar, _ = self.p_mean_variance(
                    current_actions, t_batch, index_batch, vl_embeds, history_embeds, ego_embeds, deterministic,
                    vl_attention_mask, prepared_vl=prepared_vl,
                )

                std = torch.exp(0.5 * logvar)

                std = std.to(dtype)

                noise_sample = torch.randn_like(current_actions)
                
                if deterministic:
                    std.zero_()
                else:
                    std = std.clamp(min=eval_min_sampling_denoising_std)
                
                noise_sample.clamp_(-eval_randn_clip_value, eval_randn_clip_value)
                
                current_actions = mean + std * noise_sample
        else:
            raise ValueError(f"Unsupported sampling method: {self.config.sampling_method}")

        final_action_clip_value = getattr(self, 'final_action_clip_value', 1.0)
        if final_action_clip_value is not None:
            current_actions.clamp_(-final_action_clip_value, final_action_clip_value)

        final_actions = self.denorm_odo(current_actions)

        return BatchFeature(data={"pred_traj": final_actions})

    def sample_chain(
        self,
        vl_features: torch.Tensor,
        his_traj_features: torch.Tensor,
        ego_status_features: torch.Tensor,
        init_actions: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        return_log_probs: bool = False,
        vl_attention_mask: Optional[torch.Tensor] = None,
        group_size: int = 1,
        shared_init_noise: bool = False,
    ):
        """
        Generates the full denoising chain and the final trajectory.
        This method reuses the logic from get_action but stores intermediate steps.

        Args:
            vl_features (torch.Tensor): Vision-language features from the backbone, one row per sample; the
                trajectories (rows of the other inputs) of a sample follow each other.
            his_traj_features (torch.Tensor): Encoded historical trajectory features.
            ego_status_features (torch.Tensor): Encoded ego status features.
            init_actions (Optional[torch.Tensor]): An initial trajectory to start from.
                If None, starts from pure noise.
            deterministic (bool): If True, DDIM sampling will be deterministic.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - The full denoising chain as a tensor of shape (B, K+1, H, D).
                - The final, denormalized trajectory of shape (B, H, D).
        """
        B, D = his_traj_features.shape[0], self.config.action_dim
        device, dtype = vl_features.device, vl_features.dtype
        
        vl_features = self.feature_encoder(vl_features)
        
        his_traj_features = self.his_traj_encoder(
            his_traj_features.unsqueeze(1)               
        ).repeat(1, self.config.action_horizon, 1) 

        ego_status_features = self.ego_status_encoder(
            ego_status_features       
        )
        prepared_vl = self._prepare_vl_context(vl_features, B, vl_attention_mask, precompute_kv=True)

        if init_actions is not None:
            current_actions = init_actions
        elif shared_init_noise and group_size > 1:
            if B % group_size != 0:
                raise ValueError(f"Batch size {B} must be divisible by group_size {group_size} when shared_init_noise=True")
            base_noise = torch.randn((B // group_size, self.config.action_horizon, D), device=device, dtype=dtype)
            current_actions = base_noise.repeat_interleave(group_size, dim=0)
        else:
            current_actions = torch.randn(
                (B, self.config.action_horizon, D), device=device, dtype=dtype
            )
        denoising_chain = [current_actions.clone()]
        log_probs = []

        if self.config.sampling_method == 'flow':
            dt = 1.0 / self.config.num_inference_steps
            for step in range(self.config.num_inference_steps):
                idx = int(step / self.config.num_inference_steps * self.config.flow_cfg.num_timestep_buckets)
                t_batch = torch.full((B,), idx, device=device, dtype=torch.long)
                pred_flow = self.predict_flow(
                    current_actions, t_batch, vl_features, his_traj_features, ego_status_features,
                    vl_attention_mask, prepared_vl=prepared_vl,
                )

                if deterministic:
                    current_actions = current_actions + dt * pred_flow
                    log_prob = torch.zeros(B, device=device, dtype=torch.float32)
                else:
                    t_cont = torch.full((B,), step / self.config.num_inference_steps, device=device, dtype=torch.float32)
                    next_t_cont = torch.full((B,), (step + 1) / self.config.num_inference_steps, device=device, dtype=torch.float32)
                    current_actions, log_prob, _, _ = self.flow_sde_step_with_logprob(
                        current_actions,
                        pred_flow,
                        t_cont,
                        next_t_cont,
                    )
                log_probs.append(log_prob)
                denoising_chain.append(current_actions.clone())

        elif self.config.sampling_method in ['ddpm', 'ddim']:
            if self.config.sampling_method == 'ddpm':
                timesteps = self.ddpm_inference_timesteps()
            else:
                timesteps = self.ddim_timesteps
            
            for i, t_int in enumerate(timesteps):
                t_batch = self.make_timesteps(B, t_int, device)
                index_batch = self.make_timesteps(B, i, device) if self.config.sampling_method == 'ddim' else t_batch

                mean, logvar, _ = self.p_mean_variance(
                    current_actions, t_batch, index_batch, vl_features, his_traj_features, ego_status_features,
                    deterministic, vl_attention_mask, prepared_vl=prepared_vl,
                )

                std = torch.exp(0.5 * logvar).to(dtype)
                noise_sample = torch.randn_like(current_actions)

                if self.config.sampling_method == 'ddim':
                    if deterministic:
                        std.zero_()
                    else:
                        std = std.clamp(min=self.min_sampling_denoising_std)
                else: # ddpm
                    if deterministic and t_int == 0:
                        std = torch.zeros_like(std)
                    elif deterministic:
                        std = std.clamp(min=1e-3)
                    else:
                        std = std.clamp(min=self.min_sampling_denoising_std)
                
                if hasattr(self, 'randn_clip_value') and self.randn_clip_value is not None:
                    noise_sample = noise_sample.clamp_(-self.randn_clip_value, self.randn_clip_value)

                current_actions = mean + std * noise_sample
                
                if i == len(timesteps) - 1 and hasattr(self, 'final_action_clip_value') and self.final_action_clip_value is not None:
                    current_actions = current_actions.clamp_(-self.final_action_clip_value, self.final_action_clip_value)
                
                if return_log_probs:
                    min_std = getattr(self, "min_logprob_denoising_std", 0.1)
                    std_lp = torch.exp(0.5 * logvar).clamp(min=min_std)
                    log_probs.append(Normal(mean, std_lp, validate_args=False).log_prob(current_actions))

                denoising_chain.append(current_actions.clone())
        else:
            raise ValueError(f"Unsupported sampling method: {self.config.sampling_method}")

        final_actions = self.denorm_odo(current_actions)
        chain_tensor = torch.stack(denoising_chain, dim=1)

        if return_log_probs:
            if log_probs:
                log_prob_tensor = torch.stack(log_probs, dim=1)
                if self.config.sampling_method != "flow":
                    log_prob_tensor = log_prob_tensor.reshape(-1, self.config.action_horizon, D)
                log_prob_tensor = log_prob_tensor.detach()
            else:
                log_prob_tensor = None
            return chain_tensor.detach(), final_actions.detach(), log_prob_tensor
        return chain_tensor.detach(), final_actions.detach()

    def get_logprobs(
        self,
        vl_features: torch.Tensor,
        his_traj_features: torch.Tensor,
        ego_status_features: torch.Tensor,
        chains: torch.Tensor,
        deterministic: bool = False,
        vl_attention_mask: Optional[torch.Tensor] = None,
        return_mean: bool = False,
    ):
        """Calculates the log probability of a full denoising chain."""
        B, K1, H, D = chains.shape
        num_denoising_steps = K1 - 1
        
        vl_features = self.feature_encoder(vl_features)

        his_traj_features = self.his_traj_encoder(
            his_traj_features.unsqueeze(1)          
        ).repeat(1, self.config.action_horizon, 1) 

        ego_status_features = self.ego_status_encoder(
            ego_status_features      
        )

        conditioning_embeds = {
            'his_traj_features': his_traj_features,
            'ego_status_features': ego_status_features
        }
        
        batched_conditioning = {}
        for key, value in conditioning_embeds.items():
            batched_conditioning[key] = value.unsqueeze(1).repeat(
                1, num_denoising_steps, *(1,) * (value.ndim - 1)
            ).flatten(0, 1)
        # Not repeated: every denoising step (and trajectory) of a sample shares its keys and values (Attention).
        batched_conditioning['vl_features'] = vl_features

        x_t = chains[:, :-1].reshape(-1, H, D)
        x_t_minus_1 = chains[:, 1:].reshape(-1, H, D)

        if self.config.sampling_method == 'flow':
            t_single = torch.arange(num_denoising_steps, device=chains.device, dtype=torch.float32)
            t_single = t_single / num_denoising_steps
            next_t_single = torch.arange(1, num_denoising_steps + 1, device=chains.device, dtype=torch.float32)
            next_t_single = next_t_single / num_denoising_steps
            t_cont = t_single.repeat(B)
            next_t_cont = next_t_single.repeat(B)
            t_batch = (t_cont * self.config.flow_cfg.num_timestep_buckets).long()

            pred_flow = self.predict_flow(
                x_t,
                t_batch,
                batched_conditioning['vl_features'],
                batched_conditioning['his_traj_features'],
                batched_conditioning['ego_status_features'],
                vl_attention_mask,
            )
            _, log_prob, prev_mean, _ = self.flow_sde_step_with_logprob(
                x_t,
                pred_flow,
                t_cont,
                next_t_cont,
                next_sample=x_t_minus_1,
            )
            log_prob = log_prob.view(B, num_denoising_steps)
            if return_mean:
                return log_prob, prev_mean.view(B, num_denoising_steps, H, D)
            return log_prob

        if self.config.sampling_method == 'ddim':
            t_single = self.ddim_t[-num_denoising_steps:]
            indices_single = torch.arange(
                start=self.ddim_steps - num_denoising_steps,
                end=self.ddim_steps,
                device=chains.device
            )
            indices_batch = indices_single.repeat(B)
        elif self.config.sampling_method == 'ddpm':
            t_list = self.ddpm_inference_timesteps()[-num_denoising_steps:]
            t_single = torch.tensor(t_list, device=chains.device, dtype=torch.long)
            indices_batch = None
        else:
            raise ValueError(f"Unsupported sampling method for logprob: {self.config.sampling_method}")

        t_batch = t_single.repeat(B)

        mean, logvar, _ = self.p_mean_variance(
            x_t, t_batch, indices_batch,
            batched_conditioning['vl_features'],
            batched_conditioning['his_traj_features'],
            batched_conditioning['ego_status_features'],
            deterministic=deterministic, vl_attention_mask=vl_attention_mask,
        )

        std = torch.exp(0.5 * logvar).clamp(min=self.min_logprob_denoising_std)
        dist = Normal(mean, std, validate_args=False)  # validation reads the GPU (a host sync per call)
        log_prob = dist.log_prob(x_t_minus_1)
        if return_mean:
            return log_prob, mean.view(B, num_denoising_steps, H, D)
        return log_prob

    def flat_step_logprob(self, log_probs: torch.Tensor) -> torch.Tensor:
        log_probs = log_probs.clamp(min=-5, max=2)
        if self.config.sampling_method == "flow":
            return log_probs.reshape(-1)
        return log_probs.mean(dim=[1, 2])

    def collect_grpo_rollout(
        self,
        vl_features: torch.Tensor,
        action_input: BatchFeature,
        tokens_list,
        sample_time: Optional[int] = None,
        deterministic: bool = False,
    ) -> GRPORollout:
        """Sample once. Cache old_logprobs as π_old (TRL). Do not copy weights."""
        B = vl_features.shape[0]
        G = int(sample_time or self.sample_time)
        # the G trajectories of a sample follow each other and share its (unrepeated) VLM features
        his_rep = action_input.his_traj.repeat_interleave(G, 0)
        status_rep = action_input.status_feature.repeat_interleave(G, 0)
        vl_attention_mask = getattr(action_input, "vl_attention_mask", None)
        mask_args = {"vl_attention_mask": vl_attention_mask} if vl_attention_mask is not None else {}

        sample_kwargs = dict(mask_args)
        if getattr(self, "shared_init_noise", False):
            sample_kwargs["group_size"] = G
            sample_kwargs["shared_init_noise"] = True

        with torch.no_grad():
            sampled = self.sample_chain(
                vl_features, his_rep, status_rep, deterministic=False, return_log_probs=True, **sample_kwargs
            )
            if len(sampled) == 3 and sampled[2] is not None:
                chains, trajs, raw_old_logprobs = sampled
            else:
                chains, trajs = sampled[:2]
                raw_old_logprobs = self.get_logprobs(
                    vl_features, his_rep, status_rep, chains, deterministic=False, **mask_args
                )
            old_logprobs = self.flat_step_logprob(raw_old_logprobs)

        tokens_rep = [tok for tok in tokens_list for _ in range(G)]
        if self.reward_fn is None:
            raise RuntimeError("GRPO needs planner.reward_fn; the benchmark adapter sets it")
        rewards = self.reward_fn(trajs, tokens_rep).to(device=trajs.device, dtype=trajs.dtype).detach()

        rewards_matrix = rewards.view(B, G).float()
        mean_r = rewards_matrix.mean(dim=1, keepdim=True)
        raw_std = rewards_matrix.std(dim=1, keepdim=True)
        tie_threshold = float(getattr(self, "tie_threshold", 0.0))
        if tie_threshold > 0.0:
            untied = raw_std > tie_threshold
            advantages_matrix = torch.where(
                untied,
                (rewards_matrix - mean_r) / (raw_std + tie_threshold),
                torch.zeros_like(rewards_matrix),
            )
            untied_frac = untied.float().mean().detach()
        else:
            advantages_matrix = (rewards_matrix - mean_r) / (raw_std + 1e-8)
            untied_frac = rewards_matrix.new_ones(())
        advantages = advantages_matrix.view(-1).detach()
        adv_min = torch.quantile(advantages, self.clip_advantage_lower_quantile)
        adv_max = torch.quantile(advantages, self.clip_advantage_upper_quantile)
        advantages = advantages.clamp(min=adv_min, max=adv_max).to(rewards.dtype)

        num_denoising_steps = chains.shape[1] - 1
        denoising_indices = torch.arange(num_denoising_steps, device=advantages.device)
        discount = self.gamma_denoising ** (num_denoising_steps - denoising_indices - 1)
        adv_weighted = (advantages.view(B, G, 1) * discount.view(1, 1, -1)).reshape(-1)

        teacher_chains = None
        if self.bc_coeff > 0:
            with torch.no_grad():
                teacher_chains, _ = self.ref_policy.sample_chain(
                    vl_features, action_input.his_traj, action_input.status_feature, deterministic=False, **mask_args
                )

        anchor_coef = float(getattr(self, "anchor_coef", 0.0))
        ref_logprobs = None
        ref_means = None
        if self.kl_coef > 0 or anchor_coef > 0:
            with torch.no_grad():
                if anchor_coef > 0:
                    raw_ref_lp, ref_means = self.ref_policy.get_logprobs(
                        vl_features, his_rep, status_rep, chains, deterministic=False, return_mean=True, **mask_args
                    )
                else:
                    raw_ref_lp = self.ref_policy.get_logprobs(
                        vl_features, his_rep, status_rep, chains, deterministic=False, **mask_args
                    )
                if self.kl_coef > 0:
                    ref_logprobs = self.flat_step_logprob(raw_ref_lp)

        return GRPORollout(
            his_rep=his_rep.detach(),
            status_rep=status_rep.detach(),
            vl=vl_features.detach(),
            his=action_input.his_traj.detach(),
            status=action_input.status_feature.detach(),
            chains=chains.detach(),
            old_logprobs=old_logprobs.detach(),
            adv_weighted=adv_weighted.detach(),
            teacher_chains=teacher_chains.detach() if teacher_chains is not None else None,
            ref_logprobs=ref_logprobs.detach() if ref_logprobs is not None else None,
            reward_mean=rewards.mean().detach(),
            vl_attention_mask=vl_attention_mask,
            ref_means=ref_means.detach() if ref_means is not None else None,
            untied_frac=untied_frac,
        )

    def grpo_loss_from_rollout(
        self,
        rollout: GRPORollout,
        deterministic: bool = False,
        vl_features: Optional[torch.Tensor] = None,
    ) -> BatchFeature:
        """One inner update on a cached rollout; optionally use this update's live VLM features."""
        policy_vl = rollout.vl if vl_features is None else vl_features
        mask_args = {"vl_attention_mask": rollout.vl_attention_mask} if rollout.vl_attention_mask is not None else {}
        anchor_coef = float(getattr(self, "anchor_coef", 0.0))
        want_mean = anchor_coef > 0 and rollout.ref_means is not None
        if want_mean:
            raw_log_probs, pred_means = self.get_logprobs(
                policy_vl, rollout.his_rep, rollout.status_rep, rollout.chains,
                deterministic=False, return_mean=True, **mask_args,
            )
        else:
            raw_log_probs = self.get_logprobs(
                policy_vl, rollout.his_rep, rollout.status_rep, rollout.chains,
                deterministic=False, **mask_args,
            )
            pred_means = None
        log_probs = self.flat_step_logprob(raw_log_probs)
        if self.grpo_objective == "main":
            policy_loss = -(log_probs * rollout.adv_weighted).mean()
            ratio = (log_probs.detach() - rollout.old_logprobs).exp()
            clip_frac = log_probs.new_zeros(())
        else:
            policy_loss, ratio = clipped_pg_loss(
                log_probs, rollout.old_logprobs, rollout.adv_weighted, self.clip_eps
            )
            clip_frac = ((ratio < 1.0 - self.clip_eps) | (ratio > 1.0 + self.clip_eps)).float().mean()
        total_loss = policy_loss

        bc_loss = log_probs.new_zeros(())
        if self.bc_coeff > 0 and rollout.teacher_chains is not None:
            bc_logp = self.get_logprobs(
                policy_vl, rollout.his, rollout.status, rollout.teacher_chains, deterministic=False, **mask_args
            ).clamp(min=-5, max=2)
            if self.config.sampling_method == "flow":
                bc_logp = bc_logp.mean(dim=1)
            else:
                k_steps = rollout.chains.shape[1] - 1
                bc_logp = bc_logp.view(-1, k_steps, rollout.chains.shape[2], rollout.chains.shape[3]).mean(
                    dim=[1, 2, 3]
                )
            bc_loss = -bc_logp.mean()
            total_loss = total_loss + self.bc_coeff * bc_loss

        kl_loss = log_probs.new_zeros(())
        if self.kl_coef > 0 and rollout.ref_logprobs is not None:
            # Schulman estimator, DeepSeek Eq.4
            log_ratio_ref = rollout.ref_logprobs - log_probs
            kl_loss = (log_ratio_ref.exp() - log_ratio_ref - 1).mean()
            total_loss = total_loss + self.kl_coef * kl_loss

        anchor_loss = log_probs.new_zeros(())
        if want_mean:
            axis_weights = getattr(self, "anchor_axis_weights", [0.2, 1.0, 1.0])
            axis_w = pred_means.new_tensor(axis_weights, dtype=torch.float32)
            axis_w = (axis_w / axis_w.sum()).view(1, 1, 1, -1)
            delta_mean = pred_means.float() - rollout.ref_means.float()
            anchor_val = (delta_mean.pow(2) * axis_w).sum(dim=-1).mean()
            smooth_coef = float(getattr(self, "anchor_smooth_coef", 0.0))
            if smooth_coef > 0.0 and delta_mean.shape[-2] >= 2:
                delta_full = torch.cat([torch.zeros_like(delta_mean[:, :, :1, :]), delta_mean], dim=-2)
                d2 = delta_full[:, :, 2:, :] - 2.0 * delta_full[:, :, 1:-1, :] + delta_full[:, :, :-2, :]
                anchor_val = anchor_val + smooth_coef * d2.pow(2).mean()
            anchor_loss = anchor_val.to(total_loss.dtype)
            total_loss = total_loss + anchor_coef * anchor_loss

        untied_frac = rollout.untied_frac if rollout.untied_frac is not None else log_probs.new_ones(())
        return BatchFeature(
            data={
                "loss": total_loss,
                "reward": rollout.reward_mean,
                "policy_loss": policy_loss,
                "bc_loss": bc_loss,
                "kl_loss": kl_loss,
                "anchor_loss": anchor_loss,
                "untied_frac": untied_frac,
                "clip_frac": clip_frac.detach(),
                "ratio_mean": ratio.detach().mean(),
            }
        )

    def forward_grpo(
        self,
        vl_features: torch.Tensor,
        action_input: BatchFeature,
        tokens_list,
        sample_time: int = 8,
        deterministic=False,
        bc_coeff: float = 0.1,
        use_bc_loss: bool = True,
        rollout: Optional[GRPORollout] = None,
    ) -> BatchFeature:
        """μ=1 path: collect then one clipped update. Trainer owns μ>1."""
        if rollout is None:
            if not use_bc_loss:
                old_bc = self.bc_coeff
                self.bc_coeff = 0.0
            else:
                old_bc = None
                if bc_coeff != self.bc_coeff:
                    self.bc_coeff = bc_coeff
            try:
                rollout = self.collect_grpo_rollout(
                    vl_features, action_input, tokens_list, sample_time=sample_time, deterministic=deterministic
                )
            finally:
                if old_bc is not None:
                    self.bc_coeff = old_bc
        return self.grpo_loss_from_rollout(rollout, deterministic=deterministic, vl_features=vl_features)

    def norm_odo(self, trajectory: torch.Tensor) -> torch.Tensor:
        """Normalizes waypoint or delta actions to the range [-1, 1]."""
        action_min, action_max = self.norm_bounds(trajectory.device, trajectory.dtype)
        return 2 * (trajectory - action_min) / (action_max - action_min) - 1

    def norm_bounds(self, device: torch.device, dtype: torch.dtype):
        config = self.config
        if config.training_target == "waypoint":
            horizon_s = float(config.action_horizon) * float(config.delta_interval_length)
            if horizon_s > 4.0 + 1e-6:
                low, high = WAYPOINT_NORM_MIN_5S, WAYPOINT_NORM_MAX_5S
            else:
                low, high = WAYPOINT_NORM_MIN, WAYPOINT_NORM_MAX
        else:
            low, high = DELTA_NORM_MIN, DELTA_NORM_MAX
        return action_norm_bounds(tuple(config.action_norm_min or low), tuple(config.action_norm_max or high), device, dtype)

    def denorm_odo(self, normalized_trajectory: torch.Tensor) -> torch.Tensor:
        """Denormalizes sampled actions and returns waypoint trajectories."""
        action_min, action_max = self.norm_bounds(normalized_trajectory.device, normalized_trajectory.dtype)
        actions = (normalized_trajectory + 1) / 2 * (action_max - action_min) + action_min
        if self.config.training_target == "delta":
            return delta_to_waypoint(actions, self.config.delta_interval_length)
        return actions

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype

#https://github.com/irom-princeton/dppo/blob/cc7234ad7ff39a8f32de3af903606723a16f0648/model/diffusion/eta.py#L12
class EtaFixed(nn.Module):

    def __init__(
        self,
        base_eta=0.5,
        min_eta=0.1,
        max_eta=1.0,
        **kwargs,
    ):
        super().__init__()
        self.eta_logit = nn.Parameter(torch.ones(1))
        self.min = min_eta
        self.max = max_eta

        self.eta_logit.data = torch.atanh(
            torch.tensor([2 * (base_eta - min_eta) / (max_eta - min_eta) - 1])
        )

    def __call__(self, x):
        """Match input batch size, but do not depend on input"""
        B = len(x)
        eta_normalized = torch.tanh(self.eta_logit)

        eta = 0.5 * (eta_normalized + 1) * (self.max - self.min) + self.min
        return eta.float().expand(B, 1)  # stays on the device: no host sync (CUDA graphs capture this)


def make_recogdrive_config(
    size: str,
    *,
    action_dim: int,
    action_horizon: int,
    input_embedding_dim: int,
    sampling_method: str = 'ddim',
    num_inference_steps: int = 5,
    num_noise_draws: int = 1,
    flow_noise_temperature: float = 1.0,
    flow_fp32_ode: bool = False,
    grpo: bool = False,
    training_target: str = "waypoint",
    delta_interval_length: float = 0.5,
    vlm_hidden_size: Optional[int] = None,
    action_norm_min: Optional[List[float]] = None,
    action_norm_max: Optional[List[float]] = None,
) -> ReCogDriveDiffusionPlannerConfig:
    """
    A factory function to create a ReCogDriveDiffusionPlannerConfig object.

    This function simplifies configuration by using a size preset ("small",
    "large") to define the core DiT architecture, while allowing
    other important planner settings to be specified.

    Args:
        size (str): The size preset for the DiT backbone.
        action_dim (int): The dimension of the action space.
        action_horizon (int): The number of future action steps to predict.
        input_embedding_dim (int): Dimension of the input embeddings to the DiT.
        sampling_method (str): The core training and sampling methodology.
        num_inference_steps (int): Number of steps for inference sampling.
        grpo (bool): If True, enables GRPO-specific logic.
        training_target (str): Train the planner on 'waypoint' poses or 'delta' velocities.

    Returns:
        ReCogDriveDiffusionPlannerConfig: An instantiated and configured planner config object.
    """
    size = size.lower()
    if size == "small":
        diffusion_model_cfg = {"num_heads": 8, "head_dim": 48, "num_layers": 16,"output_dim":512}
    elif size == "large":
        diffusion_model_cfg = {"num_heads": 32, "head_dim": 48, "num_layers": 16,"output_dim":1536}
    else:
        raise ValueError(f"Unknown model size: {size!r}")

    common_params: Dict[str, any] = {
        "dropout": 0.0,
        "attention_bias": True,
        "norm_eps": 1e-5,
        "interleave_attention": True,
        "max_position_embeddings": action_horizon,
    }
    diffusion_model_cfg.update(common_params)

    if isinstance(num_noise_draws, bool) or not isinstance(num_noise_draws, int) or num_noise_draws < 1:
        raise ValueError(f"num_noise_draws must be a positive integer, got {num_noise_draws!r}")
    if not math.isfinite(float(flow_noise_temperature)) or float(flow_noise_temperature) < 0.0:
        raise ValueError(f"flow_noise_temperature must be finite and >= 0, got {flow_noise_temperature!r}")

    config = ReCogDriveDiffusionPlannerConfig(
        diffusion_model_cfg=diffusion_model_cfg,
        action_dim=action_dim,
        action_horizon=action_horizon,
        max_seq_len=action_horizon,
        input_embedding_dim=input_embedding_dim,
        sampling_method=sampling_method,
        num_inference_steps=num_inference_steps,
        num_noise_draws=num_noise_draws,
        grpo=grpo,
        training_target=validate_training_target(training_target),
        delta_interval_length=delta_interval_length,
        vlm_hidden_size=vlm_hidden_size,
        action_norm_min=action_norm_min,
        action_norm_max=action_norm_max,
        flow_cfg=FlowConfig(
            noise_temperature=float(flow_noise_temperature),
            fp32_ode=bool(flow_fp32_ode),
        ),
    )
    
    return config
