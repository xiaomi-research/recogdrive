"""Score a saved checkpoint with its training agent configuration."""

import argparse
import json
import signal
import sys
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drivevla.eval.navsim import NavsimEvaluator


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "metric-cache", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--training-config", type=Path, default=None,
                        help="Saved training config.yaml (auto-discovered next to --checkpoint when omitted)")
    parser.add_argument("--split", default="navhard_two_stage")
    parser.add_argument("--nproc", type=int, default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)

    from drivevla.config.replay import discover_run_config, normalize_legacy_config, relocate_missing_assets

    locked = {"agent", "hydra.searchpath", "train_test_split", "metric_cache_path", "output_dir"}
    for override in args.overrides:
        key = override.lstrip("+~").partition("=")[0]
        if key in locked or key.startswith(("agent.", "train_test_split.")):
            parser.error(f"{key} is fixed by the saved config or this launcher's options")
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    metric_cache = args.metric_cache.expanduser().resolve(strict=True)
    if not checkpoint.is_file() or not metric_cache.is_dir():
        parser.error("--checkpoint must be a file and --metric-cache a directory")
    output = args.output_dir.expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--output-dir must be a fresh or empty directory")
    resolved_config = discover_run_config(checkpoint, args.training_config)
    cfg = normalize_legacy_config(OmegaConf.load(resolved_config))
    if not OmegaConf.is_dict(OmegaConf.select(cfg, "agent")):
        parser.error("--training-config must contain the saved Hydra agent configuration")
    relocate_missing_assets(cfg.agent)

    section_data = {
        "split": args.split, "metric_cache_path": str(metric_cache), "overrides": args.overrides,
    }
    if args.nproc is not None:
        if args.nproc < 1:
            parser.error("--nproc must be a positive integer")
        section_data["nproc"] = args.nproc
    section = OmegaConf.create(section_data)
    evaluator = NavsimEvaluator(cfg, section, output)
    try:
        evaluator.submit(checkpoint, "standalone")
        (_, metrics), = evaluator.collect(block=True)
    except BaseException:
        evaluator.cancel()
        raise
    payload = {"split": args.split, "checkpoint": str(checkpoint), "metrics": metrics}
    result = json.dumps(payload, indent=2, allow_nan=False)
    (output / "standalone_result.json").write_text(result + "\n", encoding="utf-8")
    print(result)
    return int("error" in metrics)


def _interrupt(signum, _frame):
    raise InterruptedError(f"NAVSIM evaluation interrupted by signal {signum}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _interrupt)
    raise SystemExit(main())
