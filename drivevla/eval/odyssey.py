"""Odyssey 3DGS closed-loop evaluator (reuses ReCogDrive's NAVSIM AbstractAgent config)."""

from __future__ import annotations

import csv
import glob
import json
import math
from pathlib import Path
import re
from typing import Dict, List, Mapping

from omegaconf import OmegaConf

from drivevla.config.replay import _rewrite_legacy_targets
from drivevla.eval.registry import SubprocessEvaluator, register
from drivevla.infer import vlm_export_path

DEFAULT_ODYSSEY_METRICS = {
    "route_ds": "RouteDS",
    "sdc": "SDC",
    "plca": "PLCA",
    "plcs": "PLCS",
    "efficiency": "Eff",
    "comfort": "Comf",
}

_PLACEHOLDER = re.compile(r"\{(output_dir|checkpoint|agent_config_dir|agent_yaml)\}")


def _expand(value: str, mapping: Mapping[str, str]) -> str:
    def _sub(match):
        key = match.group(1)
        if key not in mapping:
            raise ValueError(f"Unknown Odyssey placeholder {{{key}}}")
        return mapping[key]

    return _PLACEHOLDER.sub(_sub, value)


def _lookup_field(payload: Mapping, dotted: str):
    if dotted in payload:
        return payload[dotted]
    cur = payload
    for part in dotted.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


@register("odyssey")
class OdysseyEvaluator(SubprocessEvaluator):
    """Run the official Odyssey closed-loop evaluator using a replayed NAVSIM agent YAML."""

    def _write_agent_yaml(self, ckpt: Path, out_dir: Path) -> tuple[Path, Path]:
        agent = _rewrite_legacy_targets(OmegaConf.to_container(self.cfg.agent, resolve=True))
        if not isinstance(agent, dict):
            raise ValueError("cfg.agent must be a mapping for Odyssey evaluation")
        agent["checkpoint_path"] = str(ckpt.resolve())
        agent["grpo"] = False
        agent["cache_mode"] = False
        agent["cache_hidden_state"] = False
        agent["train_backbone"] = False
        vlm = vlm_export_path(ckpt)
        if vlm is not None:
            agent["vlm_path"] = str(vlm)
        config_dir = out_dir / "config"
        agent_yaml = config_dir / "agent" / "trained_agent.yaml"
        agent_yaml.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create(agent), agent_yaml)
        return config_dir, agent_yaml

    def command(self, ckpt: Path, out_dir: Path, tag: str) -> List[str]:
        raw_cmd = OmegaConf.select(self.section, "simulator_command")
        cmd = OmegaConf.to_container(raw_cmd, resolve=True) if OmegaConf.is_config(raw_cmd) else raw_cmd
        if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) and x for x in cmd):
            raise ValueError(
                "evaluator.odyssey.simulator_command must be a non-empty argv list invoking the official Odyssey runner "
                "(placeholders: {output_dir}, {checkpoint}, {agent_config_dir}, {agent_yaml})"
            )
        config_dir, agent_yaml = self._write_agent_yaml(ckpt, out_dir)
        mapping = {
            "output_dir": str(out_dir.resolve()),
            "checkpoint": str(ckpt.resolve()),
            "agent_config_dir": str(config_dir.resolve()),
            "agent_yaml": str(agent_yaml.resolve()),
        }
        return [_expand(arg, mapping) for arg in cmd]

    def child_env(self) -> Dict[str, str]:
        env = super().child_env()
        extra = OmegaConf.select(self.section, "simulator_env")
        extra_dict = OmegaConf.to_container(extra, resolve=True) if OmegaConf.is_config(extra) else (extra or {})
        if isinstance(extra_dict, Mapping):
            for k, v in extra_dict.items():
                if v is not None:
                    env[str(k)] = str(v)
        return env

    def read_result(self, out_dir: Path) -> Dict[str, float]:
        pattern = str(OmegaConf.select(self.section, "result_file") or "metrics.json")
        target = Path(pattern) if Path(pattern).is_absolute() else out_dir / pattern
        matches = sorted(Path(p) for p in glob.glob(str(target), recursive=True) if Path(p).is_file())
        if not matches:
            raise ValueError(f"Odyssey result artifact not found: {target}")
        artifact = matches[-1]

        configured = OmegaConf.select(self.section, "metrics")
        metrics_map = OmegaConf.to_container(configured, resolve=True) if OmegaConf.is_config(configured) else configured
        if not metrics_map:
            metrics_map = DEFAULT_ODYSSEY_METRICS

        if artifact.suffix.lower() == ".csv":
            with open(artifact, newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            if not rows:
                raise ValueError(f"Empty Odyssey CSV artifact: {artifact}")
            payload = rows[-1]
        else:
            payload = json.loads(artifact.read_text(encoding="utf-8"))
            if not isinstance(payload, Mapping):
                raise ValueError(f"Expected JSON object in Odyssey artifact: {artifact}")

        out: Dict[str, float] = {}
        for out_key, field in metrics_map.items():
            raw = _lookup_field(payload, str(field))
            if raw is None:
                continue
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite Odyssey metric {out_key}={val}")
            out[str(out_key)] = val
        if not out:
            raise ValueError(f"No configured Odyssey metrics {list(metrics_map.values())} found in {artifact}")
        return out
