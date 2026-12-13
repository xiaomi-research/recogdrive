"""Adapters plug a model into the framework through one contract, so data sources and benchmarks never touch it.

A policy adapter is a torch.nn.Module with

    trajectory_sampling    num_poses and interval_length (0.5 s) of the predicted trajectory
    forward(features, targets=None, tokens=None)
                           training: an object with `.loss` or a dict with `loss` (extra metrics are logged);
                           eval: {"pred_traj": (batch, num_poses, 3)} ego-frame poses (x, y, heading)
    compute_loss(features, targets, predictions)   validation loss from the eval forward
    get_optimizers()       an optimizer, or {"optimizer": ..., "lr_scheduler": ...}; the scheduler advances once per epoch,
                           or every optimizer step when given as {"scheduler": ..., "interval": "step"}. A
                           get_optimizers(total_steps, steps_per_epoch) receives the training length in optimizer steps
    get_target_builders()  target transforms data sources apply (may be empty)

and optionally

    worker_transform(image_augment=None)            per-sample preprocessing in the dataloader workers
    initialize()                                    loads weights before parallelization
    get_sensor_config() / get_feature_builders()    NAVSIM scene features (navsim loader, closed-loop evaluation)

Batches reach forward in their own dtype (fp32 targets and poses keep their precision); under FSDP mixed precision
the model casts its inputs to its parameters' compute dtype itself. Data sources emit the sample contract of
drivevla.data.registry and benchmarks read only `pred_traj`, so adding either leaves the model alone. adapters/navsim is ReCogDrive as a NAVSIM agent; adapters/template.py is the minimal
adapter to copy for a new model.
"""

import contextlib
import copy
import random
from typing import Dict, Iterable, Mapping, Optional

import numpy as np
import torch
from torch import nn
import torch.distributed as dist

REQUIRED = ("trajectory_sampling", "forward", "compute_loss", "get_optimizers", "get_target_builders")

_DTYPE_BY_NAME = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}


def check_policy(model) -> None:
    missing = [name for name in REQUIRED if not hasattr(model, name)]
    if missing:
        raise TypeError(f"{type(model).__name__} is not a policy adapter, it lacks {missing} (see drivevla.adapters)")


def collect_compute_parameter_dtypes(
    module: nn.Module,
    *,
    strategy: str = "ddp",
    precision: Optional[str] = None,
    replicated_names: Optional[Iterable[str]] = None,
) -> Dict[str, str]:
    """Record canonical parameter name -> effective forward compute dtype string.

    Under FSDP2, managed parameters live in fp32 master shards while computing in `precision`
    (e.g. bf16) via MixedPrecisionPolicy; recording the effective compute dtype prevents
    diagnostic/opt-in restores from mistakenly upcasting a bf16 VLM to fp32.
    """
    if not isinstance(module, nn.Module):
        return {}
    from drivevla.distributed.checkpoint import canonical

    fsdp_compute: Optional[str] = None
    replicated: set = set()
    if strategy == "fsdp":
        if precision == "bf16":
            fsdp_compute = "bfloat16"
        elif precision == "fp16":
            fsdp_compute = "float16"
        elif precision == "fp32":
            fsdp_compute = "float32"
        if replicated_names is not None:
            replicated = {canonical(n) for n in replicated_names}

    dtypes: Dict[str, str] = {}
    for name, param in module.named_parameters():
        if not param.is_floating_point():
            continue
        key = canonical(name)
        if fsdp_compute is not None and key not in replicated:
            dtypes[key] = fsdp_compute
        else:
            dtype_name = str(param.dtype).replace("torch.", "")
            if dtype_name in _DTYPE_BY_NAME:
                dtypes[key] = dtype_name
    return dtypes


def restore_compute_parameter_dtypes(module: nn.Module, saved: Optional[Mapping[str, str]]) -> None:
    """Restore saved forward dtypes after weight loading (no-op for legacy checkpoints without metadata)."""
    if not saved:
        return
    from drivevla.distributed.checkpoint import canonical

    if not isinstance(saved, Mapping):
        raise TypeError("checkpoint compute_parameter_dtypes must be a string-keyed mapping")
    invalid = {k: v for k, v in saved.items() if not isinstance(v, str) or v not in _DTYPE_BY_NAME}
    if invalid:
        raise ValueError(f"checkpoint has unsupported compute_parameter_dtypes: {invalid}")
    with torch.no_grad():
        for name, param in module.named_parameters():
            if not param.is_floating_point():
                continue
            target_name = saved.get(canonical(name))
            if target_name is None:
                continue
            target_dtype = _DTYPE_BY_NAME[target_name]
            if param.dtype != target_dtype:
                param.data = param.data.to(dtype=target_dtype)


def _snapshot_rng_state():
    cuda_states = None
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        cuda_states = torch.cuda.get_rng_state_all()
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(), cuda_states)


def _restore_rng_state(state) -> None:
    py_state, np_state, cpu_state, cuda_states = state
    random.setstate(py_state)
    np.random.set_state(np_state)
    torch.set_rng_state(cpu_state)
    if cuda_states is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.set_rng_state_all(cuda_states)


@contextlib.contextmanager
def isolated_evaluation_state(model, runtime_policy=None, *, eval_seed: Optional[int] = None):
    """Run in-training evaluation with isolated RNG, module train/eval modes, and optional temporal state."""
    targets = [t for t in (model, runtime_policy) if isinstance(t, nn.Module)]
    seen = set()
    modes = []
    for target in targets:
        for mod in target.modules():
            if id(mod) not in seen:
                seen.add(id(mod))
                modes.append((mod, mod.training))

    policy = runtime_policy if runtime_policy is not None else model
    save_fn = getattr(policy, "training_runtime_state_dict", None)
    load_fn = getattr(policy, "load_training_runtime_state_dict", None)
    runtime_snap = copy.deepcopy(save_fn()) if (callable(save_fn) and callable(load_fn)) else None
    rng_state = _snapshot_rng_state()
    try:
        if eval_seed is not None:
            seed = int(eval_seed)
            random.seed(seed)
            np.random.seed(seed % (2 ** 32))
            torch.manual_seed(seed)
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.manual_seed_all(seed)
        if isinstance(model, nn.Module):
            model.eval()
        yield
    finally:
        if runtime_snap is not None and callable(load_fn):
            load_fn(runtime_snap)
        for mod, was_training in modes:
            mod.train(was_training)
        _restore_rng_state(rng_state)


@torch.no_grad()
def predict(model, loader, ctx) -> Optional[Dict[str, np.ndarray]]:
    """`pred_traj` of every sample of `loader` (each rank runs its shard), gathered into {token: poses} on rank 0;
    None on the other ranks."""
    from drivevla.data import DevicePrefetcher
    from drivevla.distributed.parallelize import check_eval_loader

    check_eval_loader(model, loader, ctx)
    was_training = model.training
    model.eval()
    mine: Dict[str, np.ndarray] = {}
    batch_sampler = getattr(loader, "batch_sampler", None)
    valid_batch_sizes = getattr(batch_sampler, "valid_batch_sizes", None)
    for batch_index, (features, _, tokens) in enumerate(DevicePrefetcher(loader, ctx.device)):
        preds = model(features)["pred_traj"].float().cpu().numpy()
        valid_count = valid_batch_sizes[batch_index] if valid_batch_sizes is not None else len(tokens)
        if valid_count <= 0:
            continue
        mine.update(zip(tokens[:valid_count], preds[:valid_count]))
    model.train(was_training)
    gathered = [None] * ctx.world_size if ctx.is_main else None
    dist.gather_object(mine, gathered, dst=0, group=ctx.gloo_group())
    return {token: poses for part in gathered for token, poses in part.items()} if ctx.is_main else None
