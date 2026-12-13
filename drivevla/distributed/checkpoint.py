"""Unified model safetensors export/load and sharded DCP training-state checkpointer."""

from __future__ import annotations

from bisect import bisect_left
import json
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

MODEL_CKPT_EXT = ".safetensors"
LEGACY_MODEL_CKPT_EXTS = (".ckpt", ".pt", ".pth")
META_ENCODING_KEY = "_drivevla_meta_encoding"
META_ENCODING_VALUE = "json"

STEP_DIR = re.compile(r"^step_(\d+)(?:_e(\d+)_b(\d+))?$")
DONE_FILE = "trainer_state.pt"


def canonical(name: str) -> str:
    """Parameter name without DDP and activation-checkpoint wrapper prefixes, as in DCP state dicts."""
    name = name.replace("_checkpoint_wrapped_module.", "")
    return name[len("module."):] if name.startswith("module.") else name


def clear_state_dict_cache() -> None:
    from torch.distributed.checkpoint import state_dict

    # Torch 2.6's name cache holds models, including their FSDP CUDA shards.
    clear = getattr(getattr(state_dict, "_get_fqns", None), "cache_clear", None)
    if callable(clear):
        clear()


def _require_safetensors():
    try:
        import safetensors
        import safetensors.torch
        return safetensors, safetensors.torch
    except ImportError as exc:
        raise ImportError(
            "Model checkpointing requires `safetensors`. Install it with `pip install safetensors`."
        ) from exc


def _prepare_safetensors_state(state_dict: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
    """Detach to contiguous CPU tensors and clone storage-aliasing tensors to satisfy safetensors."""
    clean: Dict[str, torch.Tensor] = {}
    seen_storages: set = set()
    for key, value in state_dict.items():
        if not torch.is_tensor(value):
            raise TypeError(f"safetensors checkpoint entry {key!r} must be a torch.Tensor, got {type(value).__name__}")
        if value.is_complex():
            raise ValueError(f"safetensors does not support complex tensor {key!r} ({value.dtype})")
        tensor = value.detach().cpu().contiguous()
        storage = tensor.untyped_storage()
        if storage.nbytes() > 0:
            ptr = storage.data_ptr()
            if ptr in seen_storages:
                tensor = tensor.clone()
                ptr = tensor.untyped_storage().data_ptr()
            seen_storages.add(ptr)
        clean[str(key)] = tensor
    return clean


def _encode_safetensors_metadata(metadata: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    encoded: Dict[str, str] = {META_ENCODING_KEY: META_ENCODING_VALUE}
    if not metadata:
        return encoded
    for key, value in metadata.items():
        if str(key) == META_ENCODING_KEY:
            continue
        encoded[str(key)] = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return encoded


def _decode_safetensors_metadata(raw_meta: Optional[Mapping[str, str]]) -> Dict[str, Any]:
    if not raw_meta:
        return {}
    is_json = raw_meta.get(META_ENCODING_KEY) == META_ENCODING_VALUE
    out: Dict[str, Any] = {}
    for key, value in raw_meta.items():
        if key == META_ENCODING_KEY:
            continue
        if is_json:
            try:
                out[key] = json.loads(value)
                continue
            except (TypeError, json.JSONDecodeError):
                pass
        out[key] = value
    return out


def _is_safetensors_path(path: Path) -> bool:
    return Path(path).suffix.lower() == MODEL_CKPT_EXT


def save_model_checkpoint(
    path: Path,
    state_dict: Mapping[str, Any],
    *,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Atomically write a model checkpoint (`.safetensors` default; legacy `.ckpt`/`.pt` honored if explicitly requested)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            tmp_path = Path(stream.name)

        if target.suffix.lower() in LEGACY_MODEL_CKPT_EXTS:
            payload: Dict[str, Any] = {"state_dict": dict(state_dict)}
            if metadata:
                for k, v in metadata.items():
                    if k != "state_dict":
                        payload[k] = v
            torch.save(payload, tmp_path)
        else:
            _, st_torch = _require_safetensors()
            clean_tensors = _prepare_safetensors_state(state_dict)
            encoded_meta = _encode_safetensors_metadata(metadata)
            st_torch.save_file(clean_tensors, str(tmp_path), metadata=encoded_meta)
        os.replace(str(tmp_path), str(target))
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return target


def _torch_load_legacy(path: Path, *, mmap: bool = False) -> Any:
    target = str(path)
    kwargs: Dict[str, Any] = {"map_location": "cpu"}
    if mmap:
        kwargs["mmap"] = True
    try:
        return torch.load(target, weights_only=True, **kwargs)
    except Exception:
        kwargs.pop("mmap", None)
        return torch.load(target, weights_only=False, **kwargs)


def read_checkpoint_metadata(path: Path) -> Dict[str, Any]:
    """Read checkpoint metadata with zero tensor loading for `.safetensors` (and legacy `.ckpt`/`.pt` fallback)."""
    ckpt = Path(path)
    if _is_safetensors_path(ckpt):
        safetensors, _ = _require_safetensors()
        with safetensors.safe_open(str(ckpt), framework="numpy") as handle:
            return _decode_safetensors_metadata(handle.metadata())
    loaded = _torch_load_legacy(ckpt, mmap=True)
    if isinstance(loaded, Mapping):
        return {str(k): v for k, v in loaded.items() if k != "state_dict" and not torch.is_tensor(v)}
    return {}


def load_model_checkpoint(
    path: Path,
    *,
    map_location: Any = "cpu",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load `(state_dict, metadata)` transparently from `.safetensors` or legacy `.ckpt`/`.pt`/`.pth`."""
    ckpt = Path(path)
    device = str(map_location) if isinstance(map_location, torch.device) else str(map_location)
    if _is_safetensors_path(ckpt):
        safetensors, _ = _require_safetensors()
        with safetensors.safe_open(str(ckpt), framework="pt", device=device) as handle:
            metadata = _decode_safetensors_metadata(handle.metadata())
            state_dict = {key: handle.get_tensor(key) for key in handle.keys()}
        return state_dict, metadata

    target = str(ckpt)
    try:
        loaded = torch.load(target, map_location=map_location, weights_only=True)
    except Exception:
        loaded = torch.load(target, map_location=map_location, weights_only=False)
    if isinstance(loaded, Mapping) and "state_dict" in loaded and isinstance(loaded["state_dict"], Mapping):
        state_dict = dict(loaded["state_dict"])
        metadata = {str(k): v for k, v in loaded.items() if k != "state_dict"}
        return state_dict, metadata
    if isinstance(loaded, Mapping) and isinstance(loaded.get("module"), Mapping):
        state_dict = dict(loaded["module"])
        metadata = {str(k): v for k, v in loaded.items() if k != "module"}
        return state_dict, metadata
    if isinstance(loaded, Mapping):
        return dict(loaded), {}
    raise TypeError(f"Unsupported checkpoint payload in {ckpt}: {type(loaded).__name__}")


def export_model_state(model: nn.Module, *, save_frozen_params: bool = False) -> Dict[str, torch.Tensor]:
    """Full, unsharded weights on rank 0 (CPU); empty dict elsewhere. Collective."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    return get_model_state_dict(
        model,
        options=StateDictOptions(
            full_state_dict=True,
            cpu_offload=True,
            ignore_frozen_params=not bool(save_frozen_params),
        ),
    )


def training_state(
    model: nn.Module,
    optimizer,
    ema=None,
    *,
    save_frozen_params: bool = False,
    ignore_frozen_params: Optional[bool] = None,
):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict

    ignore_frozen = (not bool(save_frozen_params)) if ignore_frozen_params is None else bool(ignore_frozen_params)
    model_sd, optim_sd = get_state_dict(
        model,
        optimizer,
        options=StateDictOptions(ignore_frozen_params=ignore_frozen),
    )
    state = {"model": model_sd, "optim": optim_sd}
    if ema is not None:
        state["ema"] = ema.state_dict()
    return state


def _prune_optimizer_slots(optimizer_state: dict, checkpoint_keys) -> None:
    """Drop PyTorch 2.6 get_state_dict synthetic zero slots that the saved optimizer never initialized."""
    states = optimizer_state.get("state")
    if not isinstance(states, dict):
        raise TypeError("optimizer state must contain a mapping at 'state'")
    checkpoint_keys = set(checkpoint_keys)
    sorted_keys = sorted(checkpoint_keys)

    def exists(prefix: str) -> bool:
        if prefix in checkpoint_keys:
            return True
        child_prefix = prefix + "."
        index = bisect_left(sorted_keys, child_prefix)
        return index < len(sorted_keys) and sorted_keys[index].startswith(child_prefix)

    def prune(value, prefix: str) -> bool:
        if isinstance(value, dict):
            for name in list(value):
                child_prefix = f"{prefix}.{name}"
                if not exists(child_prefix):
                    del value[name]
                else:
                    prune(value[name], child_prefix)
            return bool(value)
        return prefix in checkpoint_keys

    for name in list(states):
        prune(states[name], f"optim.state.{name}")


class ResumeCheckpointer:
    """Sharded DCP training state; async completion is confirmed and published by foreground wait()."""

    def __init__(
        self,
        root: Path,
        ctx,
        async_save: bool = True,
        keep_last: int = 1,
        legacy_root: Optional[Path] = None,
    ):
        if isinstance(keep_last, bool) or not isinstance(keep_last, int) or keep_last < 1:
            raise ValueError("ResumeCheckpointer keep_last must be an integer >= 1")
        self.root = Path(root)
        self.legacy_root = Path(legacy_root) if legacy_root is not None else (
            self.root.parent / "checkpoints" if self.root.name == "resume" else None
        )
        self.ctx = ctx
        self.async_save = async_save
        self.keep_last = int(keep_last)
        self.pending = None
        self.callback_error = None
        self.process_group = None
        if self.world_size > 1:
            import torch.distributed as dist

            if not dist.is_initialized():
                raise RuntimeError("a dedicated checkpoint group requires an initialized process group")
            self.process_group = dist.new_group(backend="gloo")
        else:
            self.process_group = ctx.gloo_group()

    @property
    def rank(self) -> int:
        return int(getattr(self.ctx, "rank", 0))

    @property
    def world_size(self) -> int:
        return int(getattr(self.ctx, "world_size", 1))

    def barrier(self) -> None:
        if self.world_size > 1:
            import torch.distributed as dist

            dist.barrier(group=self.process_group)

    @staticmethod
    def _atomic_save(value, path: Path) -> None:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
                                             delete=False) as stream:
                temporary = Path(stream.name)
                torch.save(value, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _gather_errors(self, error_msg: Optional[str]):
        if self.world_size <= 1:
            return [error_msg]
        import torch.distributed as dist

        errors = [None] * self.world_size
        dist.all_gather_object(errors, error_msg, group=self.process_group)
        return errors

    def _check_errors(self, stage: str, error: Optional[BaseException]) -> None:
        message = None if error is None else f"{type(error).__name__}: {error}"
        errors = self._gather_errors(message)
        failed = [f"rank {rank}: {value}" for rank, value in enumerate(errors) if value is not None]
        if failed:
            raise RuntimeError(f"checkpoint {stage} failed ({'; '.join(failed)})") from error

    def _finish_async(self, future, event: threading.Event) -> None:
        try:
            future.result()
        except BaseException as exc:
            self.callback_error = exc
        finally:
            event.set()

    def _publish_done(self, path: Path, extra: dict) -> None:
        error = None
        if getattr(self.ctx, "is_main", True):
            try:
                self._atomic_save(extra, path / DONE_FILE)
            except BaseException as exc:
                error = exc
        self._check_errors("completion marker write", error)
        if getattr(self.ctx, "is_main", True):
            self._prune_old()
            logger.info("Resume state written to %s", path)

    def _prune_old(self, *, keep: Optional[int] = None) -> int:
        if not getattr(self.ctx, "is_main", True):
            return 0
        limit = self.keep_last if keep is None else max(1, int(keep))
        done = self.complete()
        if len(done) <= limit:
            return 0
        removed = 0
        for _, old in done[:-limit]:
            shutil.rmtree(old, ignore_errors=True)
            removed += 1
        return removed

    @staticmethod
    def _complete_in(directory: Path):
        if not directory.is_dir():
            return []
        return sorted(
            ((int(m.group(1)), int(m.group(2)) if m.group(2) is not None else -1,
              int(m.group(3)) if m.group(3) is not None else -1), p)
            for p in directory.iterdir()
            if (m := STEP_DIR.match(p.name)) and (p / DONE_FILE).is_file()
        )

    def complete(self):
        return self._complete_in(self.root)

    def latest(self) -> Optional[Path]:
        done = self.complete()
        if done:
            return done[-1][1]
        if self.legacy_root is not None and self.legacy_root.is_dir():
            legacy_done = self._complete_in(self.legacy_root)
            if legacy_done:
                return legacy_done[-1][1]
        return None

    def save(
        self,
        step: int,
        model: nn.Module,
        optimizer,
        extra: dict,
        ema=None,
        *,
        rank_state=None,
        position=None,
        save_frozen_params: bool = False,
    ) -> None:
        import torch.distributed.checkpoint as dcp

        self.wait()
        suffix = "" if position is None else f"_e{int(position[0]):04d}_b{int(position[1]):08d}"
        path = self.root / f"step_{step:08d}{suffix}"
        self.root.mkdir(parents=True, exist_ok=True)
        if path.exists() and (path / DONE_FILE).is_file():
            raise FileExistsError(f"refusing to replace completed resume state {path}")
        if getattr(self.ctx, "is_main", True):
            self._prune_old(keep=max(1, self.keep_last))
            shutil.rmtree(path, ignore_errors=True)
            path.mkdir(parents=True, exist_ok=True)
        self.barrier()
        extra = dict(extra)
        if rank_state is None:
            rank_state = extra.pop("rank_state", None)
        else:
            extra.pop("rank_state", None)
        if rank_state is not None:
            self._atomic_save(rank_state, path / f"rank_{self.rank:05d}.pt")
            self.barrier()
        extra = {
            **extra,
            "ema": ema is not None,
            "model_state_complete": bool(save_frozen_params),
            "rank_state_complete": rank_state is not None,
            "world_size": self.world_size,
        }
        state = training_state(model, optimizer, ema, save_frozen_params=save_frozen_params)

        # DCP only exchanges plan metadata between ranks; gloo does that on the CPU (object gathers over NCCL
        # have crashed with SIGSEGV here).
        if self.async_save:
            from concurrent.futures import Future

            try:
                future = dcp.async_save(state, checkpoint_id=str(path), process_group=self.process_group)
            except BaseException as exc:
                future = Future()
                future.set_exception(exc)
            event = threading.Event()
            self.pending = (future, event, path, extra)
            self.callback_error = None
            future.add_done_callback(lambda done: self._finish_async(done, event))
        else:
            error = None
            try:
                dcp.save(state, checkpoint_id=str(path), process_group=self.process_group)
            except BaseException as exc:
                error = exc
            self._check_errors("data write", error)
            self.barrier()
            self._publish_done(path, extra)

    def load(
        self,
        path: Path,
        model: nn.Module,
        optimizer,
        ema=None,
        *,
        require_rank_state: bool = False,
    ) -> dict:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.filesystem import FileSystemReader
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict, set_state_dict

        extra = torch.load(path / DONE_FILE, map_location="cpu", weights_only=False)
        rank_path = path / f"rank_{self.rank:05d}.pt"
        legacy_rank_path = path / f"rank_state_{self.rank:05d}.pt"
        selected_rank_path = rank_path if rank_path.is_file() else (legacy_rank_path if legacy_rank_path.is_file() else None)

        if require_rank_state:
            if not extra.get("rank_state_complete"):
                raise RuntimeError(f"checkpoint {path} has no per-rank state; exact resume needs a new checkpoint")
            if int(extra.get("world_size", -1)) != self.world_size:
                raise RuntimeError(
                    f"exact resume requires saved world size {extra.get('world_size')} to match current {self.world_size}"
                )
            if selected_rank_path is None:
                raise RuntimeError(f"checkpoint {path} is missing rank state for rank {self.rank}")
        if selected_rank_path is not None:
            loaded_rank = torch.load(selected_rank_path, map_location="cpu", weights_only=False)
            extra["rank_state"] = loaded_rank
            extra["_rank_state"] = loaded_rank

        saved_ema = ema if extra.get("ema") else None
        save_frozen = bool(extra.get("model_state_complete", False))
        ignore_frozen = not save_frozen
        state = training_state(model, optimizer, saved_ema, save_frozen_params=save_frozen)
        if "optim" in state:
            try:
                metadata = FileSystemReader(str(path)).read_metadata()
                _prune_optimizer_slots(state["optim"], metadata.state_dict_metadata)
            except Exception as exc:
                logger.debug("Skipping optimizer slot pruning for %s: %s", path, exc)
        dcp.load(state, checkpoint_id=str(path), process_group=self.process_group)
        if ignore_frozen:
            # Frozen parameters were skipped in resume state; populate current initialized values for DDP set_state_dict.
            for key, value in get_model_state_dict(model).items():
                state["model"].setdefault(key, value)
        result = set_state_dict(
            model,
            optimizer,
            model_state_dict=state["model"],
            optim_state_dict=state["optim"],
            options=StateDictOptions(ignore_frozen_params=ignore_frozen, strict=False),
        )
        clear_state_dict_cache()
        for parameter, value in list(optimizer.state.items()):
            if isinstance(value, dict) and not value:
                optimizer.state.pop(parameter, None)
        frozen = {canonical(name) for name, p in model.named_parameters() if not p.requires_grad}
        missing = [key for key in result.missing_keys if canonical(key) not in frozen]
        if missing or result.unexpected_keys:
            raise RuntimeError(f"resume state {path} does not match the model: missing {missing[:8]}, "
                               f"unexpected {list(result.unexpected_keys)[:8]}")
        if ema is not None and saved_ema is None:
            logger.info("resume state %s has no EMA; the average restarts from the loaded weights", path)
            ema.reset()
        return extra

    def wait(self) -> None:
        if self.pending is not None:
            future, event, path, extra = self.pending
            local_error = None
            try:
                future.result()
            except BaseException as exc:
                local_error = exc
            event.wait()
            local_error = local_error or self.callback_error
            self.pending = None
            self.callback_error = None
            clear_state_dict_cache()
            self._check_errors("asynchronous data write", local_error)
            self._publish_done(path, extra)
