"""Exponential moving average of the trainable parameters, kept in their training layout and in fp32.

Under FSDP2 the average is stored as DTensors with the parameters' sharding: averaging a shard gives the
shard of the average, so an update is one fused lerp per rank with no communication, and resume state is
saved sharded by DCP like the optimizer's. bf16 parameters (DDP) average into fp32 in bounded chunks,
avoiding full-model temporary fp32 copies while preventing decay-sized steps from rounding away.
"""

import contextlib
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.optim.swa_utils import get_ema_multi_avg_fn

try:
    from torch.distributed.fsdp import FSDPModule
except ImportError:  # torch without FSDP2: no module holds gathered parameters
    FSDPModule = ()

EMA_CHUNK_NUMEL = 1 << 24  # 64 MiB temporary fp32 buffer cap for bf16 -> fp32 averaging


def local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def _foreach_copy_grouped(dsts: List[torch.Tensor], srcs: List[torch.Tensor]) -> None:
    buckets: Dict[Tuple[torch.device, torch.dtype, torch.device, torch.dtype], Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}
    for dst, src in zip(dsts, srcs):
        key = (dst.device, dst.dtype, src.device, src.dtype)
        pair = buckets.setdefault(key, ([], []))
        pair[0].append(dst)
        pair[1].append(src)
    for dst_bucket, src_bucket in buckets.values():
        torch._foreach_copy_(dst_bucket, src_bucket)


class EMA:
    def __init__(self, model: nn.Module, decay: float):
        if not 0.0 < decay < 1.0:
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}")
        self.model = model
        self.decay = decay
        named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        self.names: List[str] = [name for name, _ in named]
        self.params: List[torch.Tensor] = [p for _, p in named]
        with torch.no_grad():
            self.shadow: List[torch.Tensor] = [p.detach().float().clone() for p in self.params]
        self.average = get_ema_multi_avg_fn(decay)
        self.held: List[torch.Tensor] = []

    @torch.no_grad()
    def update(self) -> None:
        shadows: List[torch.Tensor] = []
        values: List[torch.Tensor] = []
        numel = 0
        for s, p in zip(self.shadow, self.params):
            lp = local(p)
            if shadows and numel + lp.numel() > EMA_CHUNK_NUMEL:
                self.average(shadows, values, None)
                shadows, values, numel = [], [], 0
            shadows.append(local(s))
            values.append(lp if lp.dtype == torch.float32 else lp.float())
            numel += lp.numel()
        if shadows:
            self.average(shadows, values, None)

    @torch.no_grad()
    def reset(self) -> None:
        if self.params:
            _foreach_copy_grouped([local(s) for s in self.shadow], [local(p) for p in self.params])

    @torch.no_grad()
    def swap(self) -> None:
        """Loads the average into the parameters, holding the trained values; a second call puts them back. The
        average itself is never rewritten, so bf16 parameters do not round it."""
        # FSDP2 keeps gathered parameters after a forward without backward (reshard_after_forward=False);
        # drop them so the next forward gathers the swapped shards.
        for module in self.model.modules():
            if isinstance(module, FSDPModule):
                module.reshard()
        if self.held:
            if self.params:
                _foreach_copy_grouped([local(p) for p in self.params], self.held)
            self.held = []
        else:
            self.held = [local(p).clone() for p in self.params]
            if self.params:
                _foreach_copy_grouped([local(p) for p in self.params], [local(s) for s in self.shadow])

    @contextlib.contextmanager
    def swapped(self):
        """The model holds the averaged weights inside the block."""
        self.swap()
        try:
            yield
        finally:
            self.swap()

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return dict(zip(self.names, self.shadow))
