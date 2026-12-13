"""Unified standalone evaluation runner sharing the exact evaluator implementations used during training.

Supports:
  - Automatic checkpoint-adjacent `config.yaml` replay (zero manual `TRAINING_CONFIG` / `CAM_TYPE` flags)
  - Running one or many benchmarks in one invocation (`nuscenes`, `waymoe2e`, `physicalai`, `navsim`,
    `drivelm`, `lingoqa`, `drivebench`, `alpasim`, `hugsim`, `neuroncap`, `odyssey`, `navsafe`)
  - Sharing one `DistributedContext` and one loaded GPU policy per seed across all in-process open-loop
    evaluators, then explicitly releasing GPU memory and closing the process group once before launching
    subprocess evaluators (NAVSIM / VQA / closed-loop simulators) on rank 0
  - Multi-seed evaluation (`--checkpoint seed0.safetensors seed1.safetensors seed2.safetensors`) -> automatic `mean ± std`
  - Trajectory ensembling (`--ensemble`) for open-loop & NAVSIM benchmarks (exact circular mean on heading)
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch

from drivevla.config.replay import load_replay_config
from drivevla.eval import EVALUATORS, build_evaluators
from drivevla.eval.navsim import NavsimEvaluator
from drivevla.eval.openloop import OpenLoopEvaluator
from drivevla.eval.registry import EvalRuntime, fresh_eval_dir
from drivevla.infer import load_agent

logger = logging.getLogger("drivevla.eval")


def average_trajectories(per_model: Sequence[Mapping[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Average `(num_poses, 3)` `(x, y, heading)` trajectories across models with exact circular mean on heading."""
    if not per_model:
        raise ValueError("Cannot ensemble zero prediction dictionaries")
    common_tokens = sorted(set.intersection(*(set(m.keys()) for m in per_model)))
    if not common_tokens:
        raise ValueError("Ensemble checkpoints produced no common sample tokens")
    averaged: Dict[str, np.ndarray] = {}
    for token in common_tokens:
        stacked = np.stack([np.asarray(m[token], dtype=np.float64) for m in per_model], axis=0)
        mean_xy = stacked[..., :2].mean(axis=0)
        headings = stacked[..., 2]
        mean_heading = np.arctan2(np.sin(headings).mean(axis=0), np.cos(headings).mean(axis=0))
        averaged[token] = np.concatenate([mean_xy, mean_heading[..., None]], axis=-1).astype(np.float32)
    return averaged


def aggregate_seed_metrics(per_seed: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Compute per-benchmark, per-metric `mean` and sample `std` across seeds."""
    grouped: Dict[str, Dict[str, List[float]]] = {}
    for seed_results in per_seed.values():
        for bench, metrics in seed_results.items():
            if not isinstance(metrics, Mapping) or "error" in metrics:
                continue
            for key, value in metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
                    grouped.setdefault(bench, {}).setdefault(key, []).append(float(value))

    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for bench, metric_map in grouped.items():
        summary[bench] = {}
        for key, values in metric_map.items():
            arr = np.asarray(values, dtype=np.float64)
            mean = float(arr.mean())
            std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            summary[bench][key] = {"mean": mean, "std": std, "n": int(len(arr))}
    return summary


def format_summary_markdown(summary: Mapping[str, Any]) -> str:
    """Render a compact GitHub-flavored Markdown summary table for `summary.md`."""
    lines = [
        "# DriveVLA Evaluation Summary",
        "",
        f"- **Mode**: `{summary.get('mode', 'standalone')}`",
        f"- **Benchmarks**: `{', '.join(summary.get('benchmarks', []))}`",
        f"- **Checkpoints**: {len(summary.get('checkpoints', []))}",
        "",
    ]
    aggregate = summary.get("aggregate_mean_std") or {}
    if aggregate:
        lines += [
            "| Benchmark | Metric | Score |",
            "| :--- | :--- | ---: |",
        ]
        for bench, metric_map in aggregate.items():
            for key, stats in metric_map.items():
                if stats["n"] > 1:
                    cell = f"{stats['mean']:.4f} ± {stats['std']:.4f} (n={stats['n']})"
                else:
                    cell = f"{stats['mean']:.4f}"
                lines.append(f"| `{bench}` | `{key}` | {cell} |")
        lines.append("")
    errors = summary.get("errors") or []
    if errors:
        lines += ["## Errors", ""]
        for err in errors:
            lines.append(f"- `{err.get('seed', '')}` / `{err.get('benchmark', '')}`: {err.get('error', '')}")
        lines.append("")
    return "\n".join(lines)


def _release_model(agent: Optional[torch.nn.Module]) -> None:
    if agent is not None:
        for tensor in [*agent.parameters(), *agent.buffers()]:
            if tensor.device.type == "cuda" and not hasattr(tensor, "to_local"):
                tensor.data = torch.empty(0, dtype=tensor.dtype, device=tensor.device)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _make_runtime_cfg(base_cfg: DictConfig, ckpt: Path) -> DictConfig:
    cfg = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=False))
    OmegaConf.set_struct(cfg, False)
    if "infer" not in cfg or cfg.infer is None:
        cfg.infer = OmegaConf.create({})
    cfg.infer.checkpoint = str(ckpt.expanduser().resolve())
    return cfg


def _is_in_process_benchmark(name: str, *, ensemble: bool, cfg: Optional[DictConfig] = None) -> bool:
    cls = EVALUATORS.get(name)
    if cls is None:
        return False
    if issubclass(cls, OpenLoopEvaluator):
        return True
    if issubclass(cls, NavsimEvaluator):
        if ensemble:
            return True
        if cfg is not None:
            if bool(
                OmegaConf.select(cfg, "evaluator.navsim.final_in_process", default=False)
                or OmegaConf.select(cfg, "evaluator.final_in_process", default=False)
            ):
                return True
            if not bool(OmegaConf.select(cfg, "agent.cache_hidden_state", default=False)):
                target = str(OmegaConf.select(cfg, "agent._target_", default="") or "")
                if not torch.cuda.is_available() or target.endswith(".EgoMLPPolicy"):
                    return True
    return False


def _run_seeds(
    cfg: DictConfig,
    checkpoints: Sequence[Path],
    benchmarks: Sequence[str],
    out_root: Path,
) -> tuple[Dict[str, Dict[str, Any]], List[Dict[str, str]], bool]:
    from drivevla.distributed import DistributedContext

    seed_specs = [
        (
            "standalone" if len(checkpoints) == 1 else f"seed_{idx:02d}",
            out_root if len(checkpoints) == 1 else (out_root / f"seed_{idx:02d}"),
            ckpt,
        )
        for idx, ckpt in enumerate(checkpoints)
    ]
    per_seed: Dict[str, Dict[str, Any]] = {tag: {} for tag, _, _ in seed_specs}
    errors: List[Dict[str, str]] = []

    in_proc_names = [b for b in benchmarks if _is_in_process_benchmark(b, ensemble=False, cfg=cfg)]
    subproc_names = [b for b in benchmarks if b not in in_proc_names]

    is_main = int(os.environ.get("RANK", "0")) == 0
    pending_navsim: List[tuple[str, NavsimEvaluator, Path, Path]] = []

    # Phase A: run all in-process open-loop / NAVSIM-generate evaluators across all seeds under ONE DistributedContext.
    if in_proc_names:
        ctx = DistributedContext()
        is_main = ctx.is_main
        try:
            for tag, seed_dir, ckpt in seed_specs:
                seed_cfg = _make_runtime_cfg(cfg, ckpt)
                seed_cfg.evaluator.name = in_proc_names
                if is_main:
                    seed_dir.mkdir(parents=True, exist_ok=True)
                evaluators = build_evaluators(seed_cfg, seed_dir)
                agent = None
                try:
                    agent = load_agent(seed_cfg, ctx.device)
                    runtime = EvalRuntime(cfg=seed_cfg, agent=agent, model=agent, ctx=ctx)
                    for evaluator in evaluators:
                        try:
                            if isinstance(evaluator, NavsimEvaluator):
                                out_dir = fresh_eval_dir(evaluator.root, tag) if is_main else (evaluator.root / tag)
                                traj_path = evaluator.generate(runtime, out_dir)
                                if is_main:
                                    pending_navsim.append((tag, evaluator, traj_path, out_dir))
                            else:
                                metrics = evaluator.predict_and_score(runtime, tag)
                                if is_main and metrics is not None:
                                    per_seed[tag][evaluator.benchmark] = metrics
                        except Exception as exc:
                            logger.exception("in-process evaluator %s failed on %s", evaluator.benchmark, ckpt)
                            err = f"{type(exc).__name__}: {exc}"
                            if is_main:
                                per_seed[tag][evaluator.benchmark] = {"error": err}
                                errors.append({"seed": tag, "benchmark": evaluator.benchmark, "error": err})
                finally:
                    for evaluator in evaluators:
                        evaluator.release()
                    _release_model(agent)
                    ctx.barrier()
        finally:
            ctx.close()

    # Phase A2: after GPU memory and distributed context are released, score in-process NAVSIM trajectories on CPU.
    if pending_navsim and is_main:
        for tag, evaluator, traj_path, out_dir in pending_navsim:
            try:
                env = {**evaluator.child_env(), "CUDA_VISIBLE_DEVICES": ""}
                evaluator.launch(evaluator.replay_command(traj_path, out_dir, tag), out_dir, tag, env)
                collected = evaluator.collect(block=True)
                if not collected:
                    raise RuntimeError(f"evaluator {evaluator.benchmark} finished without results")
                _, metrics = collected[-1]
                per_seed[tag][evaluator.benchmark] = metrics
                if isinstance(metrics, Mapping) and "error" in metrics:
                    errors.append({
                        "seed": tag,
                        "benchmark": evaluator.benchmark,
                        "error": str(metrics["error"]),
                    })
            except Exception as exc:
                evaluator.cancel()
                logger.exception("in-process NAVSIM replay %s failed on %s", evaluator.benchmark, tag)
                err = f"{type(exc).__name__}: {exc}"
                per_seed[tag][evaluator.benchmark] = {"error": err}
                errors.append({"seed": tag, "benchmark": evaluator.benchmark, "error": err})

    # Phase B: after GPU memory and distributed context are released, run subprocess evaluators on rank 0.
    if subproc_names and is_main:
        for tag, seed_dir, ckpt in seed_specs:
            seed_cfg = _make_runtime_cfg(cfg, ckpt)
            seed_cfg.evaluator.name = subproc_names
            seed_dir.mkdir(parents=True, exist_ok=True)
            evaluators = build_evaluators(seed_cfg, seed_dir)
            for evaluator in evaluators:
                try:
                    evaluator.submit(ckpt, tag)
                    collected = evaluator.collect(block=True)
                    if not collected:
                        raise RuntimeError(f"evaluator {evaluator.benchmark} finished without results")
                    _, metrics = collected[-1]
                    per_seed[tag][evaluator.benchmark] = metrics
                    if isinstance(metrics, Mapping) and "error" in metrics:
                        errors.append({
                            "seed": tag,
                            "benchmark": evaluator.benchmark,
                            "error": str(metrics["error"]),
                        })
                except Exception as exc:
                    evaluator.cancel()
                    logger.exception("subprocess evaluator %s failed on %s", evaluator.benchmark, ckpt)
                    err = f"{type(exc).__name__}: {exc}"
                    per_seed[tag][evaluator.benchmark] = {"error": err}
                    errors.append({"seed": tag, "benchmark": evaluator.benchmark, "error": err})

    return per_seed, errors, is_main


def _run_ensemble(
    cfg: DictConfig,
    checkpoints: Sequence[Path],
    benchmarks: Sequence[str],
    out_dir: Path,
) -> tuple[Dict[str, Any], List[Dict[str, str]], bool]:
    from drivevla.adapters import predict
    from drivevla.distributed import DistributedContext

    ens_cfg = _make_runtime_cfg(cfg, checkpoints[0])
    ens_cfg.evaluator.name = list(benchmarks)
    evaluators = build_evaluators(ens_cfg, out_dir)

    unsupported = [e.benchmark for e in evaluators if not isinstance(e, (OpenLoopEvaluator, NavsimEvaluator))]
    if unsupported:
        raise ValueError(
            f"--ensemble averages planned trajectories and supports open-loop / navsim evaluators only; "
            f"unsupported benchmarks: {unsupported}"
        )

    per_bench_preds: Dict[str, List[Dict[str, np.ndarray]]] = {e.benchmark: [] for e in evaluators}
    results: Dict[str, Any] = {}
    errors: List[Dict[str, str]] = []
    ctx = DistributedContext()
    is_main = ctx.is_main
    last_agent_sampling = None
    try:
        if is_main:
            out_dir.mkdir(parents=True, exist_ok=True)
        for idx, ckpt in enumerate(checkpoints):
            ckpt_cfg = _make_runtime_cfg(cfg, ckpt)
            agent = load_agent(ckpt_cfg, ctx.device)
            last_agent_sampling = agent.trajectory_sampling
            runtime = EvalRuntime(cfg=ckpt_cfg, agent=agent, model=agent, ctx=ctx)
            try:
                for evaluator in evaluators:
                    preds = predict(runtime.model, evaluator.eval_loader(runtime), ctx)
                    if is_main and preds is not None:
                        per_bench_preds[evaluator.benchmark].append(preds)
            finally:
                for evaluator in evaluators:
                    evaluator.release()
                _release_model(agent)
                ctx.barrier()
                logger.info("ensemble member %d/%d finished (%s)", idx + 1, len(checkpoints), ckpt.name)

        if is_main:
            for evaluator in evaluators:
                if isinstance(evaluator, OpenLoopEvaluator):
                    try:
                        from drivevla.data import LOADERS

                        source_cfg = OmegaConf.merge(
                            evaluator.cfg,
                            OmegaConf.select(evaluator.section, "data_overrides") or {},
                        )
                        agent_stub = type(
                            "_DatasetAgentStub",
                            (),
                            {
                                "trajectory_sampling": last_agent_sampling,
                                "get_target_builders": staticmethod(lambda: []),
                            },
                        )()
                        evaluator.dataset = LOADERS[evaluator.source](source_cfg, agent_stub, "val")
                        averaged = average_trajectories(per_bench_preds[evaluator.benchmark])
                        metrics = evaluator.score(
                            evaluator.dataset,
                            averaged,
                            float(last_agent_sampling.num_poses * last_agent_sampling.interval_length),
                        )
                        if evaluator.metric_prefix:
                            metrics = {evaluator.metric_prefix + k: v for k, v in metrics.items()}
                        bench_dir = evaluator.root / "ensemble"
                        bench_dir.mkdir(parents=True, exist_ok=True)
                        (bench_dir / f"{evaluator.source}_{evaluator.metric_prefix}metrics.json").write_text(
                            json.dumps(metrics, indent=2),
                            encoding="utf-8",
                        )
                        results[evaluator.benchmark] = metrics
                    except Exception as exc:
                        err = f"{type(exc).__name__}: {exc}"
                        results[evaluator.benchmark] = {"error": err}
                        errors.append({"seed": "ensemble", "benchmark": evaluator.benchmark, "error": err})
    finally:
        ctx.close()

    if is_main:
        for evaluator in evaluators:
            if isinstance(evaluator, NavsimEvaluator):
                try:
                    averaged = average_trajectories(per_bench_preds[evaluator.benchmark])
                    bench_dir = evaluator.root / "ensemble"
                    traj_path = evaluator.write_trajectories(averaged, bench_dir)
                    env = {**evaluator.child_env(), "CUDA_VISIBLE_DEVICES": ""}
                    evaluator.launch(evaluator.replay_command(traj_path, bench_dir, "ensemble"), bench_dir, "ensemble", env)
                    collected = evaluator.collect(block=True)
                    _, metrics = collected[-1]
                    results[evaluator.benchmark] = metrics
                    if isinstance(metrics, Mapping) and "error" in metrics:
                        errors.append({"seed": "ensemble", "benchmark": evaluator.benchmark, "error": str(metrics["error"])})
                except Exception as exc:
                    evaluator.cancel()
                    err = f"{type(exc).__name__}: {exc}"
                    results[evaluator.benchmark] = {"error": err}
                    errors.append({"seed": "ensemble", "benchmark": evaluator.benchmark, "error": err})

    return results, errors, is_main


def run_evaluation(
    checkpoints: Sequence[Path],
    benchmarks: Sequence[str],
    output_dir: Path,
    *,
    training_config: Optional[Path] = None,
    explicit_config: Optional[Path] = None,
    overrides: Sequence[str] = (),
    ensemble: bool = False,
    strict_contract: bool = True,
    require_cache_manifest: bool = False,
    vlm_path: Optional[str] = None,
    html_report: bool = False,
    navsim_tree: Optional[str] = None,
    allow_agent_overrides: Iterable[str] = (),
) -> Dict[str, Any]:
    """Run one or more registered benchmarks on one or more checkpoints with automatic config replay."""
    from drivevla.contract import verify_eval_contract
    from drivevla.config.replay import ensure_devkit_on_path

    ensure_devkit_on_path(navsim_tree)
    ckpt_paths = [Path(p).expanduser().resolve() for p in checkpoints]
    bench_list = [str(b).strip() for b in benchmarks if str(b).strip()]
    if not ckpt_paths:
        raise ValueError("At least one checkpoint is required")
    if not bench_list:
        raise ValueError("At least one benchmark is required")

    resolved_explicit = explicit_config if explicit_config is not None else training_config
    effective_overrides = list(overrides)
    if vlm_path:
        effective_overrides.append(f"agent.vlm_path={Path(vlm_path).expanduser().resolve()}")

    cfg, discovered_configs = load_replay_config(
        ckpt_paths,
        explicit_config=resolved_explicit,
        overrides=effective_overrides,
        allow_agent_overrides=allow_agent_overrides,
    )
    OmegaConf.set_struct(cfg, False)
    if "evaluator" not in cfg or cfg.evaluator is None:
        cfg.evaluator = OmegaConf.create({})
    cfg.evaluator.name = bench_list

    contract_report = verify_eval_contract(
        cfg,
        bench_list,
        ckpt_paths,
        strict=strict_contract,
        require_cache_manifest=require_cache_manifest,
    )

    out_root = Path(output_dir).expanduser().resolve()
    mode = "ensemble" if (ensemble and len(ckpt_paths) > 1) else ("multi_seed" if len(ckpt_paths) > 1 else "single")

    if ensemble and len(ckpt_paths) > 1:
        ens_results, all_errors, is_main = _run_ensemble(cfg, ckpt_paths, bench_list, out_root / "ensemble")
        per_seed: Dict[str, Dict[str, Any]] = {"ensemble": ens_results}
    else:
        per_seed, all_errors, is_main = _run_seeds(cfg, ckpt_paths, bench_list, out_root)

    summary = {
        "mode": mode,
        "checkpoints": [str(p) for p in ckpt_paths],
        "discovered_configs": [str(p) for p in discovered_configs],
        "benchmarks": bench_list,
        "contract_warnings": contract_report.get("warnings", []),
        "per_seed": per_seed,
        "aggregate_mean_std": aggregate_seed_metrics(per_seed),
        "errors": all_errors,
    }
    if is_main:
        out_root.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, out_root / "replayed_config.yaml")
        (out_root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (out_root / "summary.md").write_text(format_summary_markdown(summary), encoding="utf-8")
        if html_report:
            from drivevla.vis.report import generate_eval_report

            generate_eval_report(out_root, out_root / "report.html")
    return summary
