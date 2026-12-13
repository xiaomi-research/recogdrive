# -*- coding: utf-8 -*-
"""Hydra entry for the recogdrive trainer."""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import hydra
from omegaconf import DictConfig, OmegaConf

CONFIG_PATH = "config/training"
CONFIG_NAME = "default_training"


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    if OmegaConf.select(cfg, "preflight.enabled"):
        from drivevla.navsim_preflight import run_preflight

        splits = ["train"] if cfg.skip_validation else ["train", "val"]
        return run_preflight(cfg, splits, OmegaConf.select(cfg, "agent.checkpoint_path"))

    from drivevla.contract import verify_training_contract
    from drivevla.train import Trainer

    verify_training_contract(
        cfg,
        strict=bool(OmegaConf.select(cfg, "contract.strict", default=True)),
        require_cache_manifest=bool(OmegaConf.select(cfg, "contract.require_cache_manifest", default=False)),
    )
    Trainer(cfg).fit()


if __name__ == "__main__":
    main()
