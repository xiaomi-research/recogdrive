#!/usr/bin/env python3
"""4-Gate Zero-Drift Numerical Parity Verifier (`python -m drivevla.tools.verify`).

Consolidates numerical equivalence checks as a standalone developer utility:
  1. lmdb-vs-gz      Sharded LMDB vs legacy `.gz` + JPEG cache parity (CPU-only, no torch needed).
  2. batch-parity    Compare two batch feature/target dicts tensor-by-tensor.
  3. fwd-bwd-parity  Compare forward loss & per-module gradient cosine similarity (>= 0.9999).
  4. compile-parity  Eager vs torch.compile forward & optional backward parity.
  5. export-reload   Checkpoint + config.yaml save -> reload via replay.py zero-drift check.
  6. cache-vs-online Cached hidden-state forward vs live online VLM forward parity.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass, field
import gzip
import json
import math
from pathlib import Path
import pickle
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass
class ParityCheckResult:
    name: str
    passed: bool
    max_abs_diff: float
    max_rel_diff: float
    tolerance: float
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _to_numpy(value: Any) -> Optional[np.ndarray]:
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        return value.detach().cpu().numpy()
    if isinstance(value, Image.Image):
        return np.asarray(value.convert("RGB"), dtype=np.float64)
    return None


def _compare_arrays(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    if a.size == 0:
        return 0.0, 0.0
    if a.dtype == bool or b.dtype == bool:
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        max_abs = float(diff.max())
        return max_abs, max_abs
    af = a.astype(np.float64, copy=False)
    bf = b.astype(np.float64, copy=False)
    if not (np.isfinite(af).all() and np.isfinite(bf).all()):
        return float("inf"), float("inf")
    abs_diff = np.abs(af - bf)
    max_abs = float(abs_diff.max())
    denom = np.maximum(np.abs(af), 1e-8)
    max_rel = float((abs_diff / denom).max())
    return max_abs, max_rel


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64, copy=False).reshape(-1)
    bf = b.astype(np.float64, copy=False).reshape(-1)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _compare_structures(ref: Any, cand: Any, prefix: str = "") -> Tuple[float, float, List[str]]:
    notes: List[str] = []
    ref_arr = _to_numpy(ref)
    cand_arr = _to_numpy(cand)
    if ref_arr is not None or cand_arr is not None:
        if ref_arr is None or cand_arr is None:
            return float("inf"), float("inf"), [f"{prefix}: type mismatch ({type(ref).__name__} vs {type(cand).__name__})"]
        try:
            a, r = _compare_arrays(ref_arr, cand_arr)
            return a, r, notes
        except ValueError as exc:
            return float("inf"), float("inf"), [f"{prefix}: {exc}"]

    if isinstance(ref, Mapping) and isinstance(cand, Mapping):
        max_abs, max_rel = 0.0, 0.0
        ref_keys = set(ref.keys())
        cand_keys = set(cand.keys())
        for missing in sorted(ref_keys - cand_keys):
            notes.append(f"{prefix}.{missing}: missing in candidate")
            max_abs = float("inf")
        for extra_key in sorted(cand_keys - ref_keys):
            notes.append(f"{prefix}.{extra_key}: unexpected extra key in candidate")
            max_abs = float("inf")
        for key in sorted(ref_keys & cand_keys):
            sub_prefix = f"{prefix}.{key}" if prefix else str(key)
            a, r, sub_notes = _compare_structures(ref[key], cand[key], sub_prefix)
            max_abs = max(max_abs, a)
            max_rel = max(max_rel, r)
            notes.extend(sub_notes)
        return max_abs, max_rel, notes

    if isinstance(ref, (list, tuple)) and isinstance(cand, (list, tuple)):
        if len(ref) != len(cand):
            return float("inf"), float("inf"), [f"{prefix}: length mismatch ({len(ref)} vs {len(cand)})"]
        max_abs, max_rel = 0.0, 0.0
        for idx, (rv, cv) in enumerate(zip(ref, cand)):
            a, r, sub_notes = _compare_structures(rv, cv, f"{prefix}[{idx}]")
            max_abs = max(max_abs, a)
            max_rel = max(max_rel, r)
            notes.extend(sub_notes)
        return max_abs, max_rel, notes

    if isinstance(ref, (int, float)) and isinstance(cand, (int, float)):
        a = abs(float(ref) - float(cand))
        r = a / max(abs(float(ref)), 1e-8)
        return a, r, notes

    if ref != cand:
        return float("inf"), float("inf"), [f"{prefix}: value mismatch ({ref!r} vs {cand!r})"]
    return 0.0, 0.0, notes


def check_batch_parity(ref_batch: Mapping[str, Any], cand_batch: Mapping[str, Any], *, atol: float = 0.0) -> ParityCheckResult:
    """Gate 1: verify two feature/target batch dictionaries match tensor-for-tensor."""
    max_abs, max_rel, notes = _compare_structures(ref_batch, cand_batch, prefix="batch")
    passed = not notes and math.isfinite(max_abs) and max_abs <= atol
    return ParityCheckResult(
        name="batch-parity",
        passed=passed,
        max_abs_diff=max_abs,
        max_rel_diff=max_rel,
        tolerance=atol,
        details={"mismatches": notes[:20]},
    )


def _load_gz_sample(sample_dir: Path, decode_images: bool) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]]:
    with gzip.open(sample_dir / "features.gz", "rb") as stream:
        features = pickle.load(stream)
    with gzip.open(sample_dir / "targets.gz", "rb") as stream:
        targets = pickle.load(stream)
    eval_path = sample_dir / "eval.gz"
    eval_info = None
    if eval_path.is_file():
        with gzip.open(eval_path, "rb") as stream:
            eval_info = pickle.load(stream)
    if decode_images and isinstance(features, dict) and "camera_paths" in features:
        decoded_views = []
        for view, path_or_img in features["camera_paths"]:
            if isinstance(path_or_img, Image.Image):
                decoded_views.append((view, path_or_img.convert("RGB")))
            else:
                img_path = Path(str(path_or_img))
                if not img_path.is_absolute():
                    img_path = sample_dir / img_path
                with Image.open(img_path) as img:
                    decoded_views.append((view, img.convert("RGB").copy()))
        features = dict(features)
        features["camera_paths"] = decoded_views
    return features, targets, eval_info


def check_lmdb_vs_gz(
    gz_split: Path,
    lmdb_split: Path,
    *,
    max_samples: int = 32,
    decode_images: bool = True,
    atol: float = 0.0,
) -> ParityCheckResult:
    """Verify sharded LMDB split matches legacy `.gz` + JPEG split sample-for-sample."""
    from drivevla.data.lmdb_store import LMDBShardReader, is_lmdb_split

    gz_root = Path(gz_split).expanduser().resolve()
    lmdb_root = Path(lmdb_split).expanduser().resolve()
    if not gz_root.is_dir():
        raise FileNotFoundError(f"Legacy .gz split directory not found: {gz_root}")
    if not is_lmdb_split(lmdb_root):
        raise FileNotFoundError(f"LMDB split directory is missing index/shards: {lmdb_root}")

    gz_tokens = sorted(
        entry.name
        for entry in gz_root.iterdir()
        if entry.is_dir() and (entry / "features.gz").is_file() and (entry / "targets.gz").is_file()
    )
    reader = LMDBShardReader(lmdb_root)
    try:
        lmdb_tokens = sorted(reader.tokens)
        missing_in_lmdb = sorted(set(gz_tokens) - set(lmdb_tokens))
        extra_in_lmdb = sorted(set(lmdb_tokens) - set(gz_tokens))
        common = sorted(set(gz_tokens) & set(lmdb_tokens))
        selected = common[: max(1, int(max_samples))] if max_samples > 0 else common

        max_abs = 0.0
        max_rel = 0.0
        notes: List[str] = []
        if missing_in_lmdb:
            notes.append(f"{len(missing_in_lmdb)} tokens missing in LMDB")
        if extra_in_lmdb:
            notes.append(f"{len(extra_in_lmdb)} extra tokens in LMDB")

        for token in selected:
            gz_feat, gz_tgt, gz_eval = _load_gz_sample(gz_root / token, decode_images=decode_images)
            lm_feat, lm_tgt, lm_eval, lm_images = reader.read_sample(token, decode_images=decode_images, include_eval=True)
            if decode_images and lm_images:
                lm_feat = dict(lm_feat)
                lm_feat["camera_paths"] = list(lm_images.items())
            if not decode_images:
                gz_feat = {k: v for k, v in gz_feat.items() if k != "camera_paths"}
                lm_feat = {k: v for k, v in lm_feat.items() if k != "camera_paths"}
            elif "camera_paths" in lm_feat:
                lm_feat = dict(lm_feat)
                lm_feat["camera_paths"] = [
                    (v, img.convert("RGB") if isinstance(img, Image.Image) else img)
                    for v, img in lm_feat["camera_paths"]
                ]
            for section_name, ref_obj, cand_obj in (
                ("features", gz_feat, lm_feat),
                ("targets", gz_tgt, lm_tgt),
                ("eval", gz_eval, lm_eval),
            ):
                a, r, sub_notes = _compare_structures(ref_obj, cand_obj, prefix=f"{token}.{section_name}")
                max_abs = max(max_abs, a)
                max_rel = max(max_rel, r)
                notes.extend(sub_notes)

        passed = not missing_in_lmdb and not extra_in_lmdb and not notes and math.isfinite(max_abs) and max_abs <= atol
        return ParityCheckResult(
            name="lmdb-vs-gz",
            passed=passed,
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
            tolerance=atol,
            details={
                "gz_token_count": len(gz_tokens),
                "lmdb_token_count": len(lmdb_tokens),
                "checked_samples": len(selected),
                "decode_images": decode_images,
                "mismatches": notes[:20],
            },
        )
    finally:
        reader.close()


def _clone_batch(obj: Any) -> Any:
    import torch

    if torch.is_tensor(obj):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: _clone_batch(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_batch(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_batch(v) for v in obj)
    return copy.deepcopy(obj)


def _seed_all(seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _extract_primary_tensor(output: Any):
    import torch

    if torch.is_tensor(output):
        return output
    if isinstance(output, Mapping):
        for key in ("pred_traj", "trajectory", "loss"):
            if key in output and torch.is_tensor(output[key]):
                return output[key]
        for val in output.values():
            if torch.is_tensor(val):
                return val
    if hasattr(output, "loss") and torch.is_tensor(output.loss):
        return output.loss
    raise TypeError(f"Unsupported model output type: {type(output).__name__}")


def check_fwd_bwd_parity(
    ref_model: Any,
    cand_model: Any,
    features: Mapping[str, Any],
    targets: Mapping[str, Any],
    *,
    seed: int = 0,
    loss_atol: float = 1e-3,
    min_grad_cosine: float = 0.9999,
) -> ParityCheckResult:
    """Gate 2: compare forward loss and per-parameter gradient cosine similarity."""
    import torch

    def _run(model):
        model.train(True)
        model.zero_grad(set_to_none=True)
        _seed_all(seed)
        f = _clone_batch(features)
        t = _clone_batch(targets)
        out = model(f, t)
        if hasattr(out, "loss") and out.loss is not None:
            loss = out.loss
        elif isinstance(out, Mapping) and "loss" in out and out["loss"] is not None:
            loss = out["loss"]
        elif hasattr(model, "compute_loss"):
            loss = model.compute_loss(f, t, out)
        else:
            loss = _extract_primary_tensor(out)
        if loss.ndim > 0:
            loss = loss.mean()
        loss.backward()
        grads = {
            n.replace("_orig_mod.", ""): p.grad.detach().cpu().numpy()
            for n, p in model.named_parameters()
            if p.requires_grad and p.grad is not None
        }
        return float(loss.detach().cpu().item()), grads

    ref_loss, ref_grads = _run(ref_model)
    cand_loss, cand_grads = _run(cand_model)
    loss_diff = abs(ref_loss - cand_loss)
    loss_rel = loss_diff / max(abs(ref_loss), 1e-8)

    min_cos = 1.0
    worst_param: Optional[str] = None
    for name, rg in ref_grads.items():
        if name not in cand_grads:
            min_cos = -1.0
            worst_param = name
            continue
        cos = _cosine_similarity(rg, cand_grads[name])
        if cos < min_cos:
            min_cos = cos
            worst_param = name

    passed = math.isfinite(loss_diff) and loss_diff <= loss_atol and min_cos >= min_grad_cosine
    return ParityCheckResult(
        name="fwd-bwd-parity",
        passed=passed,
        max_abs_diff=loss_diff,
        max_rel_diff=loss_rel,
        tolerance=loss_atol,
        details={
            "ref_loss": ref_loss,
            "cand_loss": cand_loss,
            "min_grad_cosine": min_cos,
            "min_grad_cosine_threshold": min_grad_cosine,
            "worst_grad_param": worst_param,
        },
    )


def check_compile_parity(
    agent: Any,
    features: Mapping[str, Any],
    targets: Optional[Mapping[str, Any]] = None,
    *,
    seed: int = 0,
    atol: Optional[float] = None,
    min_grad_cosine: float = 0.999,
    check_backward: bool = True,
    backend: str = "inductor",
) -> ParityCheckResult:
    """Verify eager vs torch.compile forward output and optional backward gradient cosine."""
    import torch

    if not hasattr(torch, "compile"):
        return ParityCheckResult("compile-parity", False, float("inf"), float("inf"), float(atol or 0.0),
                                 {"error": "torch.compile unavailable"})
    eager_model = copy.deepcopy(agent)
    compiled_model = torch.compile(copy.deepcopy(agent), backend=backend)
    first_param = next(eager_model.parameters(), None)
    dtype = first_param.dtype if first_param is not None else torch.float32
    eff_atol = (2e-2 if dtype == torch.bfloat16 else 1e-2 if dtype == torch.float16 else 1e-5) if atol is None else float(atol)

    if check_backward and targets is not None:
        res = check_fwd_bwd_parity(
            eager_model, compiled_model, features, targets, seed=seed, loss_atol=eff_atol, min_grad_cosine=min_grad_cosine
        )
        res.name = "compile-parity"
        res.details["backend"] = backend
        return res

    eager_model.eval()
    compiled_model.eval()
    _seed_all(seed)
    with torch.no_grad():
        ref_out = _extract_primary_tensor(eager_model(_clone_batch(features))).detach().cpu().numpy()
    _seed_all(seed)
    with torch.no_grad():
        cand_out = _extract_primary_tensor(compiled_model(_clone_batch(features))).detach().cpu().numpy()
    max_abs, max_rel = _compare_arrays(ref_out, cand_out)
    return ParityCheckResult(
        name="compile-parity",
        passed=math.isfinite(max_abs) and max_abs <= eff_atol,
        max_abs_diff=max_abs,
        max_rel_diff=max_rel,
        tolerance=eff_atol,
        details={"backend": backend, "checked_backward": False},
    )


def verify_agent_export_reload_parity(
    agent: Any,
    cfg: Any,
    sample_batch: Mapping[str, Any],
    *,
    tmp_dir: Optional[Path] = None,
    seed: int = 0,
    atol: float = 0.0,
) -> ParityCheckResult:
    """Gate 4: export agent (.safetensors) + config.yaml, reload via replay.py, verify zero-drift output."""
    import torch
    from drivevla.config.replay import save_run_config
    from drivevla.distributed.checkpoint import save_model_checkpoint
    from drivevla.infer import load_agent_from_checkpoint

    device = next(agent.parameters()).device if any(True for _ in agent.parameters()) else torch.device("cpu")
    agent.eval()
    _seed_all(seed)
    with torch.no_grad():
        ref_out = _extract_primary_tensor(agent(_clone_batch(sample_batch))).detach().cpu().numpy()

    def _run_in(work_dir: Path) -> ParityCheckResult:
        save_run_config(cfg, work_dir)
        ckpt_path = work_dir / "parity_export.safetensors"
        save_model_checkpoint(
            ckpt_path,
            {k: v.detach().cpu() for k, v in agent.state_dict().items()},
            metadata={"vlm_export": False},
        )
        reloaded, _ = load_agent_from_checkpoint(ckpt_path, device=device)
        reloaded.eval()
        _seed_all(seed)
        with torch.no_grad():
            cand_out = _extract_primary_tensor(reloaded(_clone_batch(sample_batch))).detach().cpu().numpy()
        max_abs, max_rel = _compare_arrays(ref_out, cand_out)
        return ParityCheckResult(
            name="export-reload",
            passed=math.isfinite(max_abs) and max_abs <= atol,
            max_abs_diff=max_abs,
            max_rel_diff=max_rel,
            tolerance=atol,
            details={"checkpoint": str(ckpt_path), "shape": list(ref_out.shape)},
        )

    if tmp_dir is not None:
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)
        return _run_in(Path(tmp_dir))
    with tempfile.TemporaryDirectory(prefix="drivevla_export_parity_") as td:
        return _run_in(Path(td))


def check_cache_vs_online(
    cached_agent: Any,
    online_agent: Any,
    cached_batch: Mapping[str, Any],
    online_batch: Mapping[str, Any],
    *,
    seed: int = 0,
    atol: float = 2e-2,
) -> ParityCheckResult:
    """Compare cached hidden-state forward against live online VLM forward."""
    import torch

    cached_agent.eval()
    online_agent.eval()
    _seed_all(seed)
    with torch.no_grad():
        cached_out = _extract_primary_tensor(cached_agent(_clone_batch(cached_batch))).detach().cpu().numpy()
    _seed_all(seed)
    with torch.no_grad():
        online_out = _extract_primary_tensor(online_agent(_clone_batch(online_batch))).detach().cpu().numpy()
    max_abs, max_rel = _compare_arrays(cached_out, online_out)
    return ParityCheckResult(
        name="cache-vs-online",
        passed=math.isfinite(max_abs) and max_abs <= atol,
        max_abs_diff=max_abs,
        max_rel_diff=max_rel,
        tolerance=atol,
        details={"shape": list(cached_out.shape)},
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", required=True, choices=("lmdb-vs-gz",))
    parser.add_argument("--gz-split", type=Path, required=True)
    parser.add_argument("--lmdb-split", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=32)
    parser.add_argument("--no-decode-images", action="store_true")
    parser.add_argument("--atol", type=float, default=0.0)
    args = parser.parse_args(list(argv) if argv is not None else None)
    res = check_lmdb_vs_gz(
        args.gz_split,
        args.lmdb_split,
        max_samples=args.max_samples,
        decode_images=not args.no_decode_images,
        atol=args.atol,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
