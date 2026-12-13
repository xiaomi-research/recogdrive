from dataclasses import dataclass, field, fields
from typing import List, Optional, Union

from omegaconf import DictConfig, OmegaConf


@dataclass
class TrainArgs:
    strategy: str = "fsdp"                                # fsdp | ddp
    precision: str = "bf16"                               # compute dtype: bf16 | fp32, or native (ddp only)
    reshard_after_forward: Union[bool, int] = False
    hsdp_shard_size: Optional[int] = None                 # shard within groups of this size, replicate across them
    fsdp_wrap_modules: List[str] = field(default_factory=list)
    replicate_frozen: List[str] = field(default_factory=list)
    prefetch_distance: int = 1
    compile: bool = True
    activation_checkpointing: List[str] = field(default_factory=list)
    offload_saved_tensors: bool = False                   # move saved forward activations to host RAM until backward
    activation_checkpointing_layers: Optional[int] = None # recompute only the first N matches (None: all)
    ddp_bucket_cap_mb: int = 25
    ddp_find_unused_parameters: bool = False
    ddp_static_graph: bool = False
    ddp_reduce_dtype: str = "auto"                        # auto | native | fp32 | bf16 (DDP communication only)
    ddp_cast_frozen_parameters: bool = False              # DDP precision casting also applies to frozen floating params
    save_frozen_params: bool = False                      # ReCogDrive default: False (skip frozen VLM in export & DCP)
    log_every: int = 10
    save_every_n_steps: int = 0
    resume: bool = False
    exact_resume: bool = False                            # deterministic mid-epoch resume (UniDriveVLA Trainer)
    async_save: bool = True
    top_k: int = 5
    keep_last_n_resume: int = 1                           # retain only the latest N completed DCP resume dirs
    keep_last_n_epoch_ckpts: int = 0                      # > 0 retains the latest N lightweight epoch_XXXX.safetensors
    step_watchdog_timeout_s: float = 0.0                  # > 0 dumps all thread tracebacks if a rank stalls
    global_batch: int = 0                                 # > 0 auto-derives grad_accum = global_batch // (bs * world)
    grad_accum: int = 1
    grad_clip: float = 0.0
    ema_decay: float = 0.0                                # 0: off; e.g. 0.999 validates and exports EMA weights too
    ema_reference_batch: int = 128                        # global batch ema_decay is tuned for
    max_epochs: int = 10
    max_steps: int = 0                                    # 0: no limit; GRPO stops at a complete rollout boundary
    val_every_n_epochs: int = 1
    skip_validation: bool = False
    seed: Optional[int] = None
    nccl_timeout: int = 1800

    @property
    def find_unused_parameters(self) -> bool:
        """Backward-compatible alias for `ddp_find_unused_parameters`."""
        return self.ddp_find_unused_parameters

    @find_unused_parameters.setter
    def find_unused_parameters(self, value: bool) -> None:
        self.ddp_find_unused_parameters = bool(value)

    @classmethod
    def from_cfg(cls, cfg: DictConfig) -> "TrainArgs":
        section = OmegaConf.select(cfg, "train")
        values = OmegaConf.to_container(section, resolve=True) if section is not None else {}
        if "find_unused_parameters" in values:
            legacy_unused = values.pop("find_unused_parameters")
            if "ddp_find_unused_parameters" in values and bool(values["ddp_find_unused_parameters"]) != bool(legacy_unused):
                raise ValueError(
                    "Conflicting train.find_unused_parameters and train.ddp_find_unused_parameters values"
                )
            values.setdefault("ddp_find_unused_parameters", legacy_unused)
        known = {f.name for f in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"unknown train.* keys: {sorted(unknown)}")
        trainer = OmegaConf.select(cfg, "trainer.params")
        trainer = OmegaConf.to_container(trainer, resolve=True) if trainer is not None else {}
        values.setdefault("max_epochs", int(trainer.get("max_epochs", 10)))
        values.setdefault("grad_clip", float(trainer.get("gradient_clip_val") or 0.0))
        values.setdefault("grad_accum", int(trainer.get("accumulate_grad_batches", 1)))
        values.setdefault("val_every_n_epochs", int(trainer.get("check_val_every_n_epoch", 1)))
        for key in ("max_steps", "skip_validation", "seed", "nccl_timeout"):
            value = OmegaConf.select(cfg, key)
            if value is not None:
                values.setdefault(key, value)
        return cls(**values)

    def validate(self, world_size: int) -> None:
        if type(self.offload_saved_tensors) is not bool:
            raise ValueError("train.offload_saved_tensors must be a boolean")
        if type(self.save_frozen_params) is not bool:
            raise ValueError("train.save_frozen_params must be a boolean")
        if self.strategy not in ("fsdp", "ddp"):
            raise ValueError(f"train.strategy must be fsdp or ddp, got {self.strategy!r}")
        if self.precision not in ("bf16", "fp32", "native"):
            raise ValueError(f"train.precision must be bf16, fp32 or native, got {self.precision!r}")
        if self.precision == "native" and self.strategy != "ddp":
            raise ValueError(
                "train.precision=native keeps mixed parameter dtypes which FSDP2 cannot shard; use train.strategy=ddp"
            )
        if type(self.ddp_cast_frozen_parameters) is not bool:
            raise ValueError("train.ddp_cast_frozen_parameters must be a boolean")
        if self.strategy == "ddp" and self.ddp_cast_frozen_parameters and self.precision == "native":
            raise ValueError("train.ddp_cast_frozen_parameters=true requires train.precision=bf16 or fp32")
        if not isinstance(self.ddp_reduce_dtype, str) or self.ddp_reduce_dtype not in ("auto", "native", "fp32", "bf16"):
            raise ValueError("train.ddp_reduce_dtype must be auto, native, fp32 or bf16")
        if not isinstance(self.reshard_after_forward, bool) and self.reshard_after_forward < 1:
            raise ValueError("train.reshard_after_forward must be a bool or a positive shard group size")
        if self.hsdp_shard_size and world_size % self.hsdp_shard_size:
            raise ValueError(f"world size {world_size} is not divisible by train.hsdp_shard_size {self.hsdp_shard_size}")
        if self.grad_accum < 1:
            raise ValueError("gradient accumulation must be >= 1")
        if self.global_batch < 0:
            raise ValueError("train.global_batch must be >= 0")
        if self.max_epochs < 1 or self.max_steps < 0 or self.val_every_n_epochs < 1:
            raise ValueError("train.max_epochs and val_every_n_epochs must be positive, max_steps must be >= 0")
        if self.save_every_n_steps < 0:
            raise ValueError("train.save_every_n_steps must be >= 0")
        if self.activation_checkpointing_layers is not None and self.activation_checkpointing_layers < 1:
            raise ValueError("train.activation_checkpointing_layers must be a positive layer count or null (all)")
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError(f"train.ema_decay must be in [0, 1), got {self.ema_decay}")
        if self.ema_reference_batch < 1:
            raise ValueError("train.ema_reference_batch must be >= 1")
        if self.log_every < 1:
            raise ValueError("train.log_every must be >= 1")
        if isinstance(self.keep_last_n_resume, bool) or not isinstance(self.keep_last_n_resume, int) or self.keep_last_n_resume < 1:
            raise ValueError("train.keep_last_n_resume must be an integer >= 1")
        if isinstance(self.keep_last_n_epoch_ckpts, bool) or not isinstance(self.keep_last_n_epoch_ckpts, int) or self.keep_last_n_epoch_ckpts < 0:
            raise ValueError("train.keep_last_n_epoch_ckpts must be an integer >= 0")
        if (
            isinstance(self.step_watchdog_timeout_s, bool)
            or not isinstance(self.step_watchdog_timeout_s, (int, float))
            or float(self.step_watchdog_timeout_s) < 0.0
            or float(self.step_watchdog_timeout_s) != float(self.step_watchdog_timeout_s)
        ):
            raise ValueError("train.step_watchdog_timeout_s must be a finite number >= 0")


_ORIG_TRAINARGS_INIT = TrainArgs.__init__


def _compat_trainargs_init(self, *args, find_unused_parameters: Optional[bool] = None, **kwargs):
    if find_unused_parameters is not None:
        if "ddp_find_unused_parameters" in kwargs and bool(kwargs["ddp_find_unused_parameters"]) != bool(find_unused_parameters):
            raise ValueError("Conflicting find_unused_parameters and ddp_find_unused_parameters arguments")
        kwargs["ddp_find_unused_parameters"] = bool(find_unused_parameters)
    _ORIG_TRAINARGS_INIT(self, *args, **kwargs)


TrainArgs.__init__ = _compat_trainargs_init
