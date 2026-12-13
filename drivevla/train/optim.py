"""AdamW and Muon optimizers with fp32 master weights for bf16 training under DDP and FSDP2."""

from itertools import chain
import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch.optim import Optimizer
from torch.optim.adamw import adamw

try:
    from torch.distributed.tensor import DTensor, Replicate, Shard
except ImportError:
    DTensor = Replicate = Shard = None

FP32_STATE = ("master", "exp_avg", "exp_avg_sq")
CHUNK_NUMEL = 1 << 27  # elements per fused update: 512 MiB of fp32 gradient copies, few kernel launches


class MasterAdamW(torch.optim.AdamW):
    fp32_master = True

    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        if any(group["amsgrad"] for group in self.param_groups):
            raise ValueError("MasterAdamW does not implement amsgrad")
        self._held = []
        self.register_load_state_dict_pre_hook(MasterAdamW._hold_fp32)
        self.register_load_state_dict_post_hook(MasterAdamW._restore_fp32)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if "step" not in state:
                    state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                if p.dtype != torch.float32 and "master" not in state:
                    state["master"] = p.detach().to(torch.float32, copy=True)
                if state["step"].device != p.device:
                    state["step"] = state["step"].to(p.device)
            params = [p for p in group["params"] if p.grad is not None]
            beta1, beta2 = group["betas"]
            chunks, numel = [[]], 0
            for p in params:
                if numel >= CHUNK_NUMEL:
                    chunks.append([])
                    numel = 0
                chunks[-1].append(p)
                numel += p.numel()
            for chunk in filter(None, chunks):
                states = [self.state[p] for p in chunk]
                masters = [state.get("master", p) for p, state in zip(chunk, states)]
                fused = masters[0].is_cuda
                adamw(masters, [p.grad.float() for p in chunk], [s["exp_avg"] for s in states],
                      [s["exp_avg_sq"] for s in states], [], [s["step"] for s in states], foreach=not fused,
                      fused=fused, amsgrad=False, beta1=beta1, beta2=beta2, lr=group["lr"],
                      weight_decay=group["weight_decay"], eps=group["eps"], maximize=group["maximize"])
                low = [(p, m) for p, m in zip(chunk, masters) if m is not p]
                if low:
                    torch._foreach_copy_([p for p, _ in low], [m for _, m in low])
        return loss

    @staticmethod
    def _hold_fp32(optimizer, state_dict):
        saved = chain.from_iterable(group["params"] for group in state_dict["param_groups"])
        optimizer._held = [{k: v for k, v in state_dict["state"].get(i, {}).items() if k in FP32_STATE} for i in saved]

    @staticmethod
    def _restore_fp32(optimizer):
        current = chain.from_iterable(group["params"] for group in optimizer.param_groups)
        for p, held in zip(current, optimizer._held):
            optimizer.state[p].update({k: v.to(device=p.device, dtype=torch.float32) for k, v in held.items()})
        optimizer._held = []


MUON_EXCHANGE_ELEMENTS = 1 << 26  # 128 MiB in bf16 per gather/scatter round


def orthogonalize_via_newton_schulz(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz orthogonalization of a matrix or batch of matrices in the last two dims."""
    a, b, c = 3.4445, -4.7750, 2.0315
    matrix = grad.to(dtype=torch.bfloat16 if grad.dtype != torch.float64 else grad.dtype)
    transposed = matrix.size(-2) > matrix.size(-1)
    if transposed:
        matrix = matrix.mT
    matrix = matrix / (matrix.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        gram = matrix @ matrix.mT
        matrix = a * matrix + (b * gram + c * gram @ gram) @ matrix
    if transposed:
        matrix = matrix.mT
    return matrix.to(dtype=grad.dtype)


def _orthogonalize_all(matrices: List[torch.Tensor], steps: int) -> List[torch.Tensor]:
    out: List[Optional[torch.Tensor]] = [None] * len(matrices)
    by_shape: Dict[Tuple[int, ...], List[int]] = {}
    for index, matrix in enumerate(matrices):
        by_shape.setdefault(tuple(matrix.shape), []).append(index)
    for indices in by_shape.values():
        results = orthogonalize_via_newton_schulz(torch.stack([matrices[i] for i in indices]), steps)
        for i, result in zip(indices, results):
            out[i] = result
    return out  # type: ignore[return-value]


def _is_sharded(tensor: torch.Tensor) -> bool:
    return DTensor is not None and isinstance(tensor, DTensor)


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if _is_sharded(tensor) else tensor


def muon_update_scale(param: torch.Tensor, matched_adamw_rms: Optional[float]) -> float:
    rows = param.shape[0]
    cols = param.numel() // rows
    if matched_adamw_rms is None:
        return max(1.0, rows / cols) ** 0.5
    return matched_adamw_rms * math.sqrt(max(rows, cols))


class Muon(Optimizer):
    """Muon for >=2D matrices (Newton-Schulz orthogonalized) + AdamW for 1D params, with fp32 masters & FSDP2 support."""

    fp32_master = True

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adamw_betas: Tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        matched_adamw_rms: Optional[float] = 0.2,
    ):
        defaults = dict(
            lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
            ns_steps=ns_steps, adamw_betas=adamw_betas, adamw_eps=adamw_eps,
            matched_adamw_rms=matched_adamw_rms,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            self._adamw_step([p for p in params if p.ndim < 2], group)
            matrices = [p for p in params if p.ndim >= 2]
            decay = 1.0 - group["lr"] * group["weight_decay"]
            for param in matrices:
                if decay != 1.0:
                    self._master(param).mul_(decay)
            updates = [self._momentum_update(param, group) for param in matrices]
            plain = [(p, u) for p, u in zip(matrices, updates) if not _is_sharded(p)]
            sharded = [(p, u) for p, u in zip(matrices, updates) if _is_sharded(p)]
            flat = [u.reshape(u.shape[0], -1) for _, u in plain]
            for (param, _), result in zip(plain, _orthogonalize_all(flat, group["ns_steps"])):
                scale = muon_update_scale(param, group.get("matched_adamw_rms", 0.2))
                self._master(param).add_(result.reshape(param.shape), alpha=-group["lr"] * scale)
            self._sharded_muon_step(sharded, group)
            for param in params:
                self._publish(param)
        return loss

    def _master(self, param: torch.Tensor) -> torch.Tensor:
        if param.dtype == torch.float32:
            return _local(param)
        state = self.state[param]
        if "master" not in state:
            state["master"] = param.detach().float()
        return _local(state["master"])

    def load_state_dict(self, state_dict: dict) -> None:
        saved_ids = [i for group in state_dict["param_groups"] for i in group["params"]]
        wide = {i: {k: v for k, v in state.items() if k != "step" and torch.is_tensor(v) and v.dtype == torch.float32}
                for i, state in state_dict["state"].items()}
        super().load_state_dict(state_dict)
        for i, param in zip(saved_ids, [p for group in self.param_groups for p in group["params"]]):
            if param.dtype != torch.float32:
                for key, value in wide.get(i, {}).items():
                    self.state[param][key] = value.to(device=param.device)

    def _publish(self, param: torch.Tensor) -> None:
        master = self.state[param].get("master")
        if master is not None:
            _local(param).copy_(_local(master))

    def _momentum_update(self, param: torch.Tensor, group: dict) -> torch.Tensor:
        state = self.state[param]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(param.grad, dtype=torch.float32)
        grad, buffer = _local(param.grad).float(), _local(state["momentum_buffer"])
        buffer.lerp_(grad, 1.0 - group["momentum"])
        return grad.lerp(buffer, group["momentum"]) if group["nesterov"] else buffer

    def _sharded_muon_step(self, items: List[Tuple[torch.Tensor, torch.Tensor]], group: dict) -> None:
        if not items:
            return
        mesh = items[0][0].device_mesh
        for param, _ in items:
            placements = param.placements
            if placements[-1] != Shard(0) or not all(isinstance(p, Replicate) for p in placements[:-1]):
                raise NotImplementedError(f"Muon expects FSDP2/HSDP row sharding, got {placements}")
        shard_group = mesh.get_group(mesh.ndim - 1)
        rounds: List[List[Tuple[torch.Tensor, torch.Tensor]]] = [[]]
        size = 0
        for item in items:
            if rounds[-1] and size + item[0].numel() > MUON_EXCHANGE_ELEMENTS:
                rounds.append([])
                size = 0
            rounds[-1].append(item)
            size += item[0].numel()
        for batch in rounds:
            self._exchange_and_orthogonalize(batch, group, shard_group)

    def _exchange_and_orthogonalize(self, items, group: dict, shard_group) -> None:
        rank, world = dist.get_rank(shard_group), dist.get_world_size(shard_group)
        device = _local(items[0][0]).device
        rows = [param.shape[0] for param, _ in items]
        cols = [param.numel() // param.shape[0] for param, _ in items]
        chunks = [math.ceil(r / world) for r in rows]
        widths = [chunk * col for chunk, col in zip(chunks, cols)]
        offsets = [0]
        for width in widths:
            offsets.append(offsets[-1] + width)
        total = offsets[-1]

        send = torch.zeros(total, dtype=torch.bfloat16, device=device)
        for i, (_, update) in enumerate(items):
            send[offsets[i]:offsets[i] + update.numel()] = update.reshape(-1)
        gathered = torch.empty(world * total, dtype=torch.bfloat16, device=device)
        dist.all_gather_into_tensor(gathered, send, group=shard_group)
        gathered = gathered.view(world, total)

        owned = [i for i in range(len(items)) if i % world == rank]
        fulls = [gathered[:, offsets[i]:offsets[i + 1]].reshape(world * chunks[i], cols[i])[:rows[i]] for i in owned]
        scatter = torch.zeros(world, total, dtype=torch.bfloat16, device=device)
        for i, result in zip(owned, _orthogonalize_all(fulls, group["ns_steps"])):
            padded = torch.zeros(world * chunks[i], cols[i], dtype=torch.bfloat16, device=device)
            padded[:rows[i]] = result
            scatter[:, offsets[i]:offsets[i + 1]] = padded.view(world, widths[i])
        mine = torch.empty(total, dtype=torch.bfloat16, device=device)
        dist.reduce_scatter_tensor(mine, scatter.view(-1), op=dist.ReduceOp.SUM, group=shard_group)

        for i, (param, _) in enumerate(items):
            target = self._master(param)
            result = mine[offsets[i]:offsets[i] + target.numel()].view_as(target)
            target.add_(result, alpha=-group["lr"] * muon_update_scale(param, group.get("matched_adamw_rms", 0.2)))

    def _adamw_step(self, params: List[torch.Tensor], group: dict) -> None:
        if not params:
            return
        grads, exp_avgs, exp_avg_sqs, steps = [], [], [], []
        for param in params:
            state = self.state[param]
            if "exp_avg" not in state:
                state["exp_avg"] = torch.zeros_like(param.grad, dtype=torch.float32)
                state["exp_avg_sq"] = torch.zeros_like(param.grad, dtype=torch.float32)
            if not torch.is_tensor(state.get("step")):
                state["step"] = torch.tensor(float(state.get("step", 0)), device=_local(param).device)
            grads.append(_local(param.grad).float())
            exp_avgs.append(_local(state["exp_avg"]))
            exp_avg_sqs.append(_local(state["exp_avg_sq"]))
            steps.append(state["step"])
        beta1, beta2 = group["adamw_betas"]
        adamw(
            [self._master(p) for p in params], grads, exp_avgs, exp_avg_sqs, [], steps,
            fused=grads[0].is_cuda, amsgrad=False, beta1=beta1, beta2=beta2, lr=group["lr"],
            weight_decay=group["weight_decay"], eps=group["adamw_eps"], maximize=False,
        )
