"""Thin top-level CLI: `python -m drivevla {train,eval,infer,serve,cache}`."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import subprocess
import sys
from typing import List, Optional, Sequence

logger = logging.getLogger("drivevla")

SUBCOMMANDS = ("train", "eval", "infer", "serve", "cache")


def _parse_benchmarks(values: Sequence[str]) -> List[str]:
    out: List[str] = []
    for item in values:
        for part in str(item).split(","):
            name = part.strip()
            if name and name not in out:
                out.append(name)
    return out


def _activate_navsim_tree(navsim_tree: Optional[str]) -> Path:
    import os
    from drivevla.config.replay import ensure_devkit_on_path

    if navsim_tree is not None:
        os.environ["NAVSIM_TREE"] = str(navsim_tree).strip()
    return ensure_devkit_on_path(navsim_tree)


_NON_NAVSIM_LOADERS = {"waymoe2e", "nuscenes", "physicalai", "vqa"}


def _with_default_split_for_non_navsim(overrides: Sequence[str]) -> List[str]:
    """Supply a dummy NAVSIM split when composing non-NAVSIM data loaders without `train_test_split=`."""
    items = list(overrides)
    if any(item.lstrip("+").split("=", 1)[0].strip() == "train_test_split" for item in items):
        return items
    loader: Optional[str] = None
    waymoe2e_flag = False
    for item in items:
        key, sep, val = item.lstrip("+").partition("=")
        if not sep:
            continue
        key = key.strip()
        val_norm = val.strip().strip("'\"").lower()
        if key == "data_loader":
            loader = val_norm
        elif key == "waymoe2e" and val_norm in ("true", "1", "yes"):
            waymoe2e_flag = True
    if loader in _NON_NAVSIM_LOADERS or (loader in (None, "", "null", "none") and waymoe2e_flag):
        return ["train_test_split=mini", *items]
    return items


def _compose_training_cfg(config_name: str, navsim_tree: Optional[str], overrides: Sequence[str]):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from drivevla.config.replay import resolve_hydra_config_dir

    _activate_navsim_tree(navsim_tree)
    config_dir = resolve_hydra_config_dir(navsim_tree, kind="training")
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        return compose(config_name=config_name, overrides=_with_default_split_for_non_navsim(overrides))


def _cmd_train(args: argparse.Namespace, extra: List[str]) -> int:
    from omegaconf import OmegaConf
    from drivevla.contract import verify_training_contract
    from drivevla.train import Trainer

    if args.config is not None:
        from drivevla.config.replay import normalize_legacy_config

        cfg = normalize_legacy_config(OmegaConf.load(Path(args.config)))
        if extra:
            cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist([o.lstrip("+") for o in extra]))
    else:
        cfg = _compose_training_cfg(args.config_name, args.navsim_tree, extra)
    if args.print_config:
        print(OmegaConf.to_yaml(cfg, resolve=False))
        return 0
    if OmegaConf.select(cfg, "preflight.enabled"):
        from drivevla.navsim_preflight import run_preflight

        splits = ["train"] if cfg.skip_validation else ["train", "val"]
        run_preflight(cfg, splits, OmegaConf.select(cfg, "agent.checkpoint_path"))
        return 0
    report = verify_training_contract(
        cfg,
        strict=not args.no_strict_contract,
        require_cache_manifest=args.require_cache_manifest,
    )
    if args.check_only:
        print(json.dumps(report, indent=2, default=str))
        return 0
    Trainer(cfg).fit()
    return 0


def _cmd_eval(args: argparse.Namespace, extra: List[str]) -> int:
    from drivevla.eval.runner import run_evaluation

    _activate_navsim_tree(args.navsim_tree)
    benchmarks = _parse_benchmarks(args.benchmarks)
    if not benchmarks:
        raise SystemExit("--benchmarks must name at least one registered evaluator")
    summary = run_evaluation(
        checkpoints=[Path(p) for p in args.checkpoint],
        benchmarks=benchmarks,
        output_dir=Path(args.output_dir),
        training_config=Path(args.config) if args.config else None,
        overrides=extra,
        ensemble=args.ensemble,
        strict_contract=not args.no_strict_contract,
        require_cache_manifest=args.require_cache_manifest,
        vlm_path=args.vlm_path,
        html_report=bool(args.html_report),
        navsim_tree=args.navsim_tree,
        allow_agent_overrides=args.allow_agent_override or (),
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 1 if summary.get("errors") else 0


def _cmd_infer_or_serve(args: argparse.Namespace, extra: List[str], *, serve: bool) -> int:
    from omegaconf import OmegaConf
    from drivevla.config.replay import load_replay_config
    from drivevla.infer import run

    _activate_navsim_tree(args.navsim_tree)
    cfg, _ = load_replay_config(
        Path(args.checkpoint),
        explicit_config=Path(args.config) if args.config else None,
        overrides=extra,
        allow_agent_overrides=args.allow_agent_override or (),
    )
    OmegaConf.set_struct(cfg, False)
    if "infer" not in cfg or cfg.infer is None:
        cfg.infer = OmegaConf.create({})
    cfg.infer.checkpoint = str(Path(args.checkpoint).expanduser().resolve())
    if serve:
        cfg.infer.serve = args.protocol
        cfg.infer.host = args.host
        cfg.infer.port = args.port
        if args.rectify_config:
            cfg.infer.camera_rectification = str(Path(args.rectify_config).expanduser().resolve())
        if args.output_dir:
            cfg.output_dir = str(Path(args.output_dir).expanduser().resolve())
    else:
        cfg.infer.split = args.split
        cfg.infer.visualize = int(args.visualize)
        if args.data_loader:
            cfg.infer.data_loader = args.data_loader
        cfg.output_dir = str(Path(args.output_dir).expanduser().resolve())
    run(cfg)
    return 0


def _cmd_cache(args: argparse.Namespace, extra: List[str]) -> int:
    if args.source in ("pack", "pack-lmdb"):
        from drivevla.data.lmdb_store import (
            pack_gz_cache_to_lmdb,
            pack_navsim_cache_to_lmdb,
            pack_nuscenes_to_lmdb,
        )

        p = argparse.ArgumentParser(prog="drivevla cache pack")
        p.add_argument("--source", dest="pack_source", default="gz",
                       choices=("gz", "waymoe2e", "physicalai", "navsim", "nuscenes"))
        p.add_argument("--src", required=True, type=Path)
        p.add_argument("--dst", "--out", dest="dst", required=True, type=Path)
        p.add_argument("--splits", nargs="*", default=None)
        p.add_argument("--split", default="train")
        p.add_argument("--version", default="v1.0-mini")
        p.add_argument("--future", type=int, default=8)
        p.add_argument("--shard-size", type=int, default=4096)
        p.add_argument("--embed-images", dest="embed_images", action="store_true", default=None)
        p.add_argument("--no-embed-images", dest="embed_images", action="store_false")
        pack_args = p.parse_args(extra)
        if pack_args.pack_source == "navsim":
            embed = False if pack_args.embed_images is None else bool(pack_args.embed_images)
            n = pack_navsim_cache_to_lmdb(
                pack_args.src,
                pack_args.dst,
                split=pack_args.split,
                shard_size=pack_args.shard_size,
                embed_images=embed,
            )
            print(json.dumps({"packed_splits": {pack_args.split: n}, "dst": str(pack_args.dst)}, indent=2))
            return 0
        if pack_args.pack_source == "nuscenes":
            embed = False if pack_args.embed_images is None else bool(pack_args.embed_images)
            counts = pack_nuscenes_to_lmdb(
                pack_args.src,
                pack_args.dst,
                version=pack_args.version,
                splits=tuple(pack_args.splits) if pack_args.splits else ("train", "val"),
                future=pack_args.future,
                shard_size=pack_args.shard_size,
                embed_images=embed,
            )
            print(json.dumps({"packed_splits": counts, "dst": str(pack_args.dst)}, indent=2))
            return 0
        embed = True if pack_args.embed_images is None else bool(pack_args.embed_images)
        counts = pack_gz_cache_to_lmdb(
            pack_args.src,
            pack_args.dst,
            splits=pack_args.splits,
            shard_size=pack_args.shard_size,
            embed_images=embed,
        )
        print(json.dumps({"packed_splits": counts, "dst": str(pack_args.dst)}, indent=2))
        return 0
    from drivevla.config.replay import resolve_navsim_tree

    devkit = _activate_navsim_tree(resolve_navsim_tree(args.navsim_tree))
    if args.source == "navsim":
        cmd = [sys.executable, str(devkit / "navsim/planning/script/run_dataset_caching.py"), *extra]
    elif args.source == "waymoe2e":
        cmd = [sys.executable, "-m", "drivevla.data.waymoe2e", *extra]
    elif args.source == "physicalai":
        cmd = [sys.executable, "-m", "drivevla.data.physicalai", *extra]
    else:
        raise ValueError(f"Unsupported cache source: {args.source!r}")
    return subprocess.call(cmd)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="drivevla", description="DriveVLA CLI (YAML + Hydra overrides).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Run training from YAML/Hydra config + dotlist overrides")
    p_train.add_argument("--config", type=Path, default=None, help="Optional standalone YAML config file")
    p_train.add_argument("--config-name", default="default_training", help="Hydra training config name")
    p_train.add_argument("--navsim-tree", default=None, choices=("1.1", "2.0"))
    p_train.add_argument("--print-config", action="store_true")
    p_train.add_argument("--check-only", action="store_true")
    p_train.add_argument("--no-strict-contract", action="store_true")
    p_train.add_argument("--require-cache-manifest", action="store_true")
    p_train.set_defaults(handler=_cmd_train)

    p_eval = sub.add_parser("eval", help="Run unified standalone evaluation across benchmarks")
    p_eval.add_argument("--checkpoint", "-c", nargs="+", required=True)
    p_eval.add_argument("--benchmarks", "-b", nargs="+", required=True)
    p_eval.add_argument("--output-dir", "-o", required=True)
    p_eval.add_argument("--config", "--training-config", dest="config", default=None)
    p_eval.add_argument("--vlm-path", default=None)
    p_eval.add_argument("--navsim-tree", default=None, choices=("1.1", "2.0"))
    p_eval.add_argument("--ensemble", action="store_true")
    p_eval.add_argument("--html-report", action="store_true")
    p_eval.add_argument("--no-strict-contract", action="store_true")
    p_eval.add_argument("--require-cache-manifest", action="store_true")
    p_eval.add_argument("--allow-agent-override", action="append", default=[])
    p_eval.set_defaults(handler=_cmd_eval)

    p_infer = sub.add_parser("infer", help="Run trajectory inference with automatic config replay")
    p_infer.add_argument("--checkpoint", "-c", required=True)
    p_infer.add_argument("--output-dir", "-o", required=True)
    p_infer.add_argument("--config", "--training-config", dest="config", default=None)
    p_infer.add_argument("--data-loader", default=None)
    p_infer.add_argument("--split", default="val")
    p_infer.add_argument("--visualize", type=int, default=0)
    p_infer.add_argument("--navsim-tree", default=None, choices=("1.1", "2.0"))
    p_infer.add_argument("--allow-agent-override", action="append", default=[])
    p_infer.set_defaults(handler=lambda a, e: _cmd_infer_or_serve(a, e, serve=False))

    p_serve = sub.add_parser("serve", help="Serve a checkpoint to a closed-loop simulator")
    p_serve.add_argument("--checkpoint", "-c", required=True)
    p_serve.add_argument("--protocol", required=True, choices=("alpasim", "hugsim", "neuroncap"))
    p_serve.add_argument("--config", "--training-config", dest="config", default=None)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--rectify-config", default=None)
    p_serve.add_argument("--output-dir", default=None)
    p_serve.add_argument("--navsim-tree", default=None, choices=("1.1", "2.0"))
    p_serve.add_argument("--allow-agent-override", action="append", default=[])
    p_serve.set_defaults(handler=lambda a, e: _cmd_infer_or_serve(a, e, serve=True))

    p_cache = sub.add_parser("cache", help="Build sealed caches or pack caches into unified drivevla.lmdb")
    p_cache.add_argument("source", choices=("navsim", "waymoe2e", "physicalai", "pack", "pack-lmdb"))
    p_cache.add_argument("--navsim-tree", default=None, choices=("1.1", "2.0"))
    p_cache.set_defaults(handler=_cmd_cache)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s - %(message)s", level=logging.INFO)
    args, extra = build_parser().parse_known_args(list(argv) if argv is not None else None)
    if extra and extra[0] == "--":
        extra = extra[1:]
    return int(args.handler(args, extra))


if __name__ == "__main__":
    raise SystemExit(main())
