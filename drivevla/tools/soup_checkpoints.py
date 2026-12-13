#!/usr/bin/env python3
"""Model Soup utility: architecture-verified uniform/weighted averaging of model checkpoints.

Reads both `.safetensors` and legacy `.ckpt`/`.pt` checkpoints; writes `.safetensors` by default.

Usage:
    python -m drivevla.tools.soup_checkpoints \\
        --inputs exp/epoch_0008.safetensors exp/epoch_0009.safetensors exp/epoch_0010.safetensors \\
        --output exp/soup_last3.safetensors
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, Mapping, Optional, Sequence

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drivevla.distributed.checkpoint import load_model_checkpoint, save_model_checkpoint

COMPAT_META_KEYS = (
    "vlm_type",
    "dit_type",
    "cam_type",
    "lora_rank",
    "sampling_method",
    "training_target",
    "horizon_s",
    "action_norm_min",
    "action_norm_max",
)


def _extract_meta_sig(metadata: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(metadata, Mapping):
        return None
    meta = metadata.get("meta")
    if isinstance(meta, Mapping):
        return {k: meta.get(k) for k in COMPAT_META_KEYS if k in meta}
    agent_cfg = metadata.get("agent_config")
    if isinstance(agent_cfg, Mapping):
        return dict(agent_cfg)
    return None


def soup_checkpoints(
    checkpoint_paths: Sequence[Path],
    output_path: Path,
    *,
    weights: Optional[Sequence[float]] = None,
    check_meta: bool = True,
    overwrite: bool = False,
) -> Path:
    """Average `>= 2` model checkpoints in FP64 after strict architecture/key/shape verification."""
    paths = [Path(p) for p in checkpoint_paths]
    if len(paths) < 2:
        raise ValueError(f"model soup requires at least 2 checkpoints, got {len(paths)}")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")

    out = Path(output_path)
    if out.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing output checkpoint {out} without overwrite=True")

    if weights is None:
        norm_weights = [1.0 / len(paths)] * len(paths)
    else:
        raw = [float(w) for w in weights]
        if len(raw) != len(paths) or any(not math.isfinite(w) or w <= 0.0 for w in raw):
            raise ValueError(f"soup weights must be {len(paths)} finite positive numbers, got {raw}")
        total = sum(raw)
        norm_weights = [w / total for w in raw]

    base_state, base_meta = load_model_checkpoint(paths[0])
    if not base_state:
        raise ValueError(f"checkpoint {paths[0]} has an empty state_dict")
    base_keys = set(base_state.keys())
    base_sig = _extract_meta_sig(base_meta)

    accum: Dict[str, Any] = {}
    orig_dtypes: Dict[str, torch.dtype] = {}
    for key, tensor in base_state.items():
        if not torch.is_tensor(tensor):
            raise TypeError(f"state_dict entry {key!r} in {paths[0]} is not a Tensor")
        orig_dtypes[key] = tensor.dtype
        accum[key] = tensor.detach().to(torch.float64) * norm_weights[0] if tensor.is_floating_point() else tensor.detach().clone()

    for path, weight in zip(paths[1:], norm_weights[1:]):
        state, meta = load_model_checkpoint(path)
        if check_meta:
            other_sig = _extract_meta_sig(meta)
            if (base_sig is None) != (other_sig is None) or base_sig != other_sig:
                raise ValueError(f"checkpoint meta mismatch between {paths[0]} and {path}: {base_sig} vs {other_sig}")
        if set(state.keys()) != base_keys:
            missing = sorted(base_keys - set(state.keys()))
            extra = sorted(set(state.keys()) - base_keys)
            raise ValueError(f"state_dict key mismatch in {path}: missing={missing[:5]}, extra={extra[:5]}")
        for key, tensor in state.items():
            if not torch.is_tensor(tensor):
                raise TypeError(f"state_dict entry {key!r} in {path} is not a Tensor")
            if tensor.shape != accum[key].shape or tensor.dtype != orig_dtypes[key]:
                raise ValueError(
                    f"tensor mismatch for {key!r} in {path}: expected {tuple(accum[key].shape)}/{orig_dtypes[key]}, "
                    f"got {tuple(tensor.shape)}/{tensor.dtype}"
                )
            if tensor.is_floating_point():
                accum[key].add_(tensor.detach().to(torch.float64), alpha=weight)
            else:
                accum[key] = tensor.detach().clone()

    souped_state = {k: (v.to(orig_dtypes[k]) if v.is_floating_point() else v) for k, v in accum.items()}
    out_meta: Dict[str, Any] = {}
    if isinstance(base_meta, Mapping):
        for meta_key in ("meta", "agent_config", "vlm_export", "compute_parameter_dtypes"):
            if meta_key in base_meta:
                out_meta[meta_key] = base_meta[meta_key]
    out_meta["soup_metadata"] = {"inputs": [str(p) for p in paths], "weights": norm_weights}

    save_model_checkpoint(out, souped_state, metadata=out_meta)

    # Preserve adjacent config.yaml when writing into a new directory for seamless replay.
    src_cfg = paths[0].parent / "config.yaml"
    dst_cfg = out.parent / "config.yaml"
    if src_cfg.is_file() and not dst_cfg.exists():
        shutil.copy2(src_cfg, dst_cfg)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True, help="two or more model checkpoint files to average")
    parser.add_argument("--output", required=True, help="output path for the averaged checkpoint (.safetensors)")
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="optional positive weights per input")
    parser.add_argument("--no-meta-check", action="store_true", help="skip checkpoint metadata compatibility check")
    parser.add_argument("--overwrite", action="store_true", help="allow replacing an existing output file")
    args = parser.parse_args(list(argv) if argv is not None else None)
    out = soup_checkpoints(
        [Path(p) for p in args.inputs],
        Path(args.output),
        weights=args.weights,
        check_meta=not args.no_meta_check,
        overwrite=args.overwrite,
    )
    print(f"wrote souped checkpoint from {len(args.inputs)} inputs -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
