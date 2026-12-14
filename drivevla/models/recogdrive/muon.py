"""Muon for 2D weights (higher-rank weights are flattened to rows x rest); AdamW for 1D. Per-parameter state.
Orthogonalized updates are scaled by 0.2 * sqrt(max(rows, cols)) to AdamW's update RMS (Moonlight, DMuon), so the
learning rate and weight decay tuned for AdamW carry over.

Same-shape matrices are orthogonalized lazily in bounded batches so temporary buffers never scale with the full
model size. FSDP2 parameters are DTensor shards: weight decay, momentum and AdamW run on the local shards
(optimizer state stays DTensor for sharded checkpoints). For multi-rank whole-matrix Newton-Schulz, shards are
computed lazily one exchange round at a time and packed into one bf16 buffer; each rank orthogonalizes the
matrices it owns, and one reduce-scatter returns every rank its rows of every result. Single-rank FSDP2
(world_size == 1) takes a zero-communication local fast path with no gather/scatter buffers.

Parameters kept in a lower precision (bf16 working weights under DDP) get an fp32 master copy in the optimizer
state, as in DMuon: momentum, weight decay and updates are fp32 on the master, which is then written back to the
parameter. fp32 parameters are updated in place with no extra copy.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch.optim import Optimizer
from torch.optim.adamw import adamw

try:
    from torch.distributed.tensor import DTensor, Replicate, Shard
except ImportError:  # torch without public DTensor: no FSDP2 parameters either
    DTensor = Replicate = Shard = None

EXCHANGE_ELEMENTS = 1 << 26  # full matrix elements per gather/scatter round (128 MiB in bf16)
NS_BATCH_ELEMENTS = 1 << 24  # local Newton-Schulz batch cap (32 MiB in bf16; saves >300 MiB on 2B+ full FT)


def _foreach_mul_grouped(tensors: List[torch.Tensor], scalar: float) -> None:
    buckets: Dict[Tuple[torch.device, torch.dtype], List[torch.Tensor]] = {}
    for tensor in tensors:
        buckets.setdefault((tensor.device, tensor.dtype), []).append(tensor)
    for bucket in buckets.values():
        torch._foreach_mul_(bucket, scalar)


def _foreach_copy_grouped(dsts: List[torch.Tensor], srcs: List[torch.Tensor]) -> None:
    buckets: Dict[Tuple[torch.device, torch.dtype, torch.device, torch.dtype], Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}
    for dst, src in zip(dsts, srcs):
        key = (dst.device, dst.dtype, src.device, src.dtype)
        pair = buckets.setdefault(key, ([], []))
        pair[0].append(dst)
        pair[1].append(src)
    for dst_bucket, src_bucket in buckets.values():
        torch._foreach_copy_(dst_bucket, src_bucket)


def orthogonalize_via_newton_schulz(grad: torch.Tensor, steps: int = 5, *, in_place: bool = False) -> torch.Tensor:
    """Newton-Schulz orthogonalization of a matrix, or of a batch of matrices in the last two dims."""
    # Keller Jordan Muon coefficients
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if grad.dtype != torch.float64 else grad.dtype
    matrix = grad.to(dtype=work_dtype)
    if matrix.numel() == 0:
        return matrix if matrix.dtype == grad.dtype else matrix.to(dtype=grad.dtype)
    if not matrix.is_contiguous():
        matrix = matrix.contiguous()
    elif matrix is grad and not in_place:
        matrix = matrix.clone()
    transposed = matrix.size(-2) > matrix.size(-1)
    if transposed:
        matrix = matrix.mT
    norm = matrix.norm(dim=(-2, -1), keepdim=True).add_(1e-7)
    matrix.div_(norm)
    del norm
    if matrix.ndim == 3:
        for _ in range(steps):
            gram = torch.bmm(matrix, matrix.mT)
            poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
            del gram
            matrix = torch.baddbmm(matrix, poly, matrix, beta=a, alpha=1.0)
            del poly
    elif matrix.ndim == 2:
        for _ in range(steps):
            gram = torch.mm(matrix, matrix.mT)
            poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
            del gram
            matrix = torch.addmm(matrix, poly, matrix, beta=a, alpha=1.0)
            del poly
    else:
        for _ in range(steps):
            gram = matrix @ matrix.mT
            matrix = a * matrix + (b * gram + c * gram @ gram) @ matrix
            del gram
    if transposed:
        matrix = matrix.mT
    return matrix if matrix.dtype == grad.dtype else matrix.to(dtype=grad.dtype)


def orthogonalize_all(matrices: List[torch.Tensor], steps: int) -> List[torch.Tensor]:
    """Newton-Schulz with same-shape matrices stacked into bounded batches."""
    out: List[Optional[torch.Tensor]] = [None] * len(matrices)
    by_shape: Dict[Tuple[int, ...], List[int]] = {}
    for index, matrix in enumerate(matrices):
        by_shape.setdefault(tuple(matrix.shape), []).append(index)
    for shape, indices in by_shape.items():
        elems = math.prod(shape) if shape else 1
        chunk_len = max(1, NS_BATCH_ELEMENTS // max(elems, 1))
        for start in range(0, len(indices), chunk_len):
            chunk = indices[start:start + chunk_len]
            if len(chunk) == 1:
                out[chunk[0]] = orthogonalize_via_newton_schulz(matrices[chunk[0]], steps)
            else:
                results = orthogonalize_via_newton_schulz(
                    torch.stack([matrices[i] for i in chunk]), steps, in_place=True
                )
                for i, result in zip(chunk, results):
                    out[i] = result
    return out


def is_sharded(tensor: torch.Tensor) -> bool:
    return DTensor is not None and isinstance(tensor, DTensor)


def local(tensor: torch.Tensor) -> torch.Tensor:
    """The rank's own shard of a DTensor (a view), or the tensor itself."""
    return tensor.to_local() if is_sharded(tensor) else tensor


def update_scale(param: torch.Tensor, matched_adamw_rms: Optional[float]) -> float:
    """Moonlight's 0.2 * sqrt(max(A, B)) (as in DMuon / WALL-OSS): the orthogonalized update, whose element RMS is
    about 1 / sqrt(max(A, B)), gets AdamW's update RMS (~0.2), so Muon reuses AdamW's learning rate and weight
    decay. None keeps Keller Jordan's sqrt(max(1, A / B))."""
    rows = param.shape[0]
    cols = param.numel() // rows
    if matched_adamw_rms is None:
        return max(1.0, rows / cols) ** 0.5
    return matched_adamw_rms * math.sqrt(max(rows, cols))


class Muon(Optimizer):
    fp32_master = True  # updates of bf16 parameters go through fp32 master copies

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
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            matched_adamw_rms=matched_adamw_rms,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[callable] = None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            self.adamw_step([p for p in params if p.ndim < 2], group)
            matrices = [p for p in params if p.ndim >= 2]
            decay = 1.0 - group["lr"] * group["weight_decay"]
            if decay != 1.0 and matrices:
                _foreach_mul_grouped([self.master(param) for param in matrices], decay)
            plain = [p for p in matrices if not is_sharded(p)]
            sharded = [p for p in matrices if is_sharded(p)]
            self._local_muon_step(plain, group)
            self.sharded_muon_step(sharded, group)
            self._publish_all(params)
        return loss

    def master(self, param: torch.Tensor) -> torch.Tensor:
        """The fp32 tensor updates land on: the parameter's local shard, or its fp32 master copy."""
        if param.dtype == torch.float32:
            return local(param)
        state = self.state[param]
        if "master" not in state:
            state["master"] = param.detach().float()  # a DTensor stays a DTensor, for sharded checkpoints
        return local(state["master"])

    def load_state_dict(self, state_dict: dict) -> None:
        """torch casts floating-point state to each parameter's dtype; the fp32 masters and moments of bf16
        parameters are put back as saved."""
        saved_ids = [i for group in state_dict["param_groups"] for i in group["params"]]
        wide = {i: {k: v for k, v in state.items() if k != "step" and torch.is_tensor(v) and v.dtype == torch.float32}
                for i, state in state_dict["state"].items()}
        super().load_state_dict(state_dict)
        for i, param in zip(saved_ids, [p for group in self.param_groups for p in group["params"]]):
            if param.dtype != torch.float32:
                for key, value in wide.get(i, {}).items():
                    self.state[param][key] = value.to(device=param.device)

    def publish(self, param: torch.Tensor) -> None:
        master = self.state[param].get("master")
        if master is not None:
            local(param).copy_(local(master))

    def _publish_all(self, params: List[torch.Tensor]) -> None:
        dsts: List[torch.Tensor] = []
        srcs: List[torch.Tensor] = []
        for param in params:
            master = self.state[param].get("master")
            if master is not None:
                dsts.append(local(param))
                srcs.append(local(master))
        if dsts:
            _foreach_copy_grouped(dsts, srcs)

    def momentum_update(
        self,
        param: torch.Tensor,
        group: dict,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Momentum on the local shard; returns the (Nesterov) update as a local tensor."""
        state = self.state[param]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(param.grad, dtype=torch.float32)
        raw_grad = local(param.grad)
        buffer = local(state["momentum_buffer"])
        if raw_grad.dtype == torch.float32:
            buffer.lerp_(raw_grad, 1.0 - group["momentum"])
            update = raw_grad.lerp(buffer, group["momentum"]) if group["nesterov"] else buffer
        else:
            grad = raw_grad.float()
            buffer.lerp_(grad, 1.0 - group["momentum"])
            if group["nesterov"]:
                grad.lerp_(buffer, group["momentum"])
                update = grad
            else:
                update = buffer
        if out_dtype is not None and update.dtype != out_dtype:
            return update.to(dtype=out_dtype)
        return update

    def _local_muon_step(self, matrices: List[torch.Tensor], group: dict) -> None:
        """Lazy per-shape-bucket momentum + Newton-Schulz + master update for local full matrices."""
        if not matrices:
            return
        by_shape: Dict[Tuple[int, int, torch.dtype, torch.device], List[torch.Tensor]] = {}
        for param in matrices:
            local_p = local(param)
            ns_dtype = torch.float64 if param.dtype == torch.float64 else torch.bfloat16
            rows = local_p.shape[0]
            cols = local_p.numel() // rows
            by_shape.setdefault((rows, cols, ns_dtype, local_p.device), []).append(param)
        lr = group["lr"]
        ns_steps = group["ns_steps"]
        rms = group.get("matched_adamw_rms", 0.2)
        for (rows, cols, ns_dtype, device), bucket in by_shape.items():
            chunk_len = max(1, NS_BATCH_ELEMENTS // max(rows * cols, 1))
            for start in range(0, len(bucket), chunk_len):
                chunk = bucket[start:start + chunk_len]
                if len(chunk) == 1:
                    param = chunk[0]
                    update = self.momentum_update(param, group, out_dtype=ns_dtype).reshape(rows, cols)
                    result = orthogonalize_via_newton_schulz(update, ns_steps, in_place=True)
                    del update
                    scale = update_scale(param, rms)
                    target = self.master(param)
                    target.add_(result.reshape_as(target), alpha=-lr * scale)
                    del result
                else:
                    stacked = torch.empty((len(chunk), rows, cols), dtype=ns_dtype, device=device)
                    for idx, param in enumerate(chunk):
                        update = self.momentum_update(param, group, out_dtype=ns_dtype).reshape(rows, cols)
                        stacked[idx].copy_(update)
                        del update
                    results = orthogonalize_via_newton_schulz(stacked, ns_steps, in_place=True)
                    del stacked
                    scale = update_scale(chunk[0], rms)
                    targets = [self.master(param) for param in chunk]
                    if targets and targets[0].dtype == results.dtype:
                        updates = [results[idx].reshape_as(target) for idx, target in enumerate(targets)]
                        torch._foreach_add_(targets, updates, alpha=-lr * scale)
                    else:
                        for idx, target in enumerate(targets):
                            target.add_(results[idx].reshape_as(target), alpha=-lr * scale)
                    del results

    def sharded_muon_step(self, items: List, group: dict) -> None:
        if not items:
            return
        first = items[0][0] if isinstance(items[0], tuple) else items[0]
        mesh = first.device_mesh
        for item in items:
            param = item[0] if isinstance(item, tuple) else item
            placements = param.placements
            if placements[-1] != Shard(0) or not all(isinstance(p, Replicate) for p in placements[:-1]):
                raise NotImplementedError(f"Muon expects FSDP2/HSDP row sharding, got {placements}")
        shard_group = mesh.get_group(mesh.ndim - 1)
        if dist.get_world_size(shard_group) == 1 and not isinstance(items[0], tuple):
            self._local_muon_step(items, group)
            return
        rounds: List[List] = [[]]
        size = 0
        for item in items:
            param = item[0] if isinstance(item, tuple) else item
            if rounds[-1] and size + param.numel() > EXCHANGE_ELEMENTS:
                rounds.append([])
                size = 0
            rounds[-1].append(item)
            size += param.numel()
        for batch in rounds:
            self.exchange_and_orthogonalize(batch, group, shard_group)

    def exchange_and_orthogonalize(self, items, group: dict, shard_group) -> None:
        rank, world = dist.get_rank(shard_group), dist.get_world_size(shard_group)
        params = [item[0] if isinstance(item, tuple) else item for item in items]
        precomputed = [item[1] if isinstance(item, tuple) else None for item in items]
        device = local(params[0]).device
        rows = [param.shape[0] for param in params]
        cols = [param.numel() // param.shape[0] for param in params]
        chunks = [math.ceil(r / world) for r in rows]  # FSDP2 splits rows like torch.chunk
        widths = [chunk * col for chunk, col in zip(chunks, cols)]
        offsets = [0]
        for width in widths:
            offsets.append(offsets[-1] + width)
        total = offsets[-1]

        send = torch.zeros(total, dtype=torch.bfloat16, device=device)
        for i, (param, maybe_update) in enumerate(zip(params, precomputed)):
            update = maybe_update if maybe_update is not None else self.momentum_update(param, group, out_dtype=torch.bfloat16)
            send[offsets[i]:offsets[i] + update.numel()] = update.reshape(-1)
            del update
        gathered = torch.empty(world * total, dtype=torch.bfloat16, device=device)
        dist.all_gather_into_tensor(gathered, send, group=shard_group)
        del send
        gathered = gathered.view(world, total)

        owned = [i for i in range(len(params)) if i % world == rank]
        fulls = [
            gathered[:, offsets[i]:offsets[i + 1]].reshape(world * chunks[i], cols[i])[:rows[i]].clone()
            for i in owned
        ]
        del gathered
        orth_results = orthogonalize_all(fulls, group["ns_steps"])
        del fulls
        scatter = torch.zeros(world, total, dtype=torch.bfloat16, device=device)
        for i, result in zip(owned, orth_results):
            if rows[i] == world * chunks[i]:
                scatter[:, offsets[i]:offsets[i + 1]] = result.reshape(world, widths[i])
            else:
                padded = torch.zeros(world * chunks[i], cols[i], dtype=torch.bfloat16, device=device)
                padded[:rows[i]] = result
                scatter[:, offsets[i]:offsets[i + 1]] = padded.view(world, widths[i])
        del orth_results
        mine = torch.empty(total, dtype=torch.bfloat16, device=device)
        dist.reduce_scatter_tensor(mine, scatter.view(-1), op=dist.ReduceOp.SUM, group=shard_group)
        del scatter

        lr = group["lr"]
        rms = group.get("matched_adamw_rms", 0.2)
        for i, param in enumerate(params):
            target = self.master(param)
            result = mine[offsets[i]:offsets[i] + target.numel()].view_as(target)
            target.add_(result, alpha=-lr * update_scale(param, rms))

    def adamw_step(self, params: List[torch.Tensor], group: dict) -> None:
        if not params:
            return
        grads, exp_avgs, exp_avg_sqs, steps = [], [], [], []
        for param in params:
            state = self.state[param]
            if "exp_avg" not in state:
                state["exp_avg"] = torch.zeros_like(param.grad, dtype=torch.float32)
                state["exp_avg_sq"] = torch.zeros_like(param.grad, dtype=torch.float32)
            if not torch.is_tensor(state.get("step")):  # also converts int steps of older checkpoints
                state["step"] = torch.tensor(float(state.get("step", 0)), device=local(param).device)
            raw_grad = local(param.grad)
            grads.append(raw_grad if raw_grad.dtype == torch.float32 else raw_grad.float())
            exp_avgs.append(local(state["exp_avg"]))
            exp_avg_sqs.append(local(state["exp_avg_sq"]))
            steps.append(state["step"])
        beta1, beta2 = group["adamw_betas"]
        adamw(
            [self.master(p) for p in params], grads, exp_avgs, exp_avg_sqs, [], steps,
            fused=grads[0].is_cuda, amsgrad=False, beta1=beta1, beta2=beta2, lr=group["lr"],
            weight_decay=group["weight_decay"], eps=group["adamw_eps"], maximize=False,
        )
