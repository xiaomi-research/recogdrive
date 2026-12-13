import ast
import importlib.util
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

from setuptools import Distribution
from setuptools.command.build_py import build_py
import yaml


ROOT = Path(__file__).resolve().parents[1]


def setup_options(path, tree):
    previous = Path.cwd()
    try:
        with patch.dict(os.environ, {"NAVSIM_TREE": tree}), patch("setuptools.setup") as setup:
            runpy.run_path(str(path), run_name="__main__")
            return setup.call_args.kwargs
    finally:
        os.chdir(previous)


class PackageLayoutTests(unittest.TestCase):
    def test_both_install_entries_include_shared_models_and_hydra_configs(self):
        for tree in ("1.1", "2.0"):
            for entry in (ROOT / "setup.py", ROOT / ("navsim" + tree) / "setup.py"):
                with self.subTest(tree=tree, entry=entry):
                    cfg = setup_options(entry, tree)
                    self.assertIn("drivevla.models.recogdrive", cfg["packages"])
                    self.assertIn("drivevla.data", cfg["packages"])
                    self.assertIn("navsim.agents.recogdrive", cfg["packages"])
                    self.assertEqual(cfg["version"], tree + ".0")
                    command = build_py(Distribution(cfg))
                    command.ensure_finalized()
                    command.get_data_files()
                    self.assertTrue(any("planning/script/config/training/default_training.yaml" == Path(name).as_posix()
                                        for _, _, _, files in command.data_files for name in files))
                    self.assertTrue(any("drivevla_base.yaml" == Path(name).name
                                        for _, _, _, files in command.data_files for name in files))

    def test_python39_syntax_model_import_isolation_and_hydra_dedup(self):
        self.assertTrue((ROOT / "drivevla").is_dir())
        self.assertFalse((ROOT / "recogdrive").exists())
        forbidden_model_prefixes = ("navsim", "drivevla.eval", "drivevla.train", "drivevla.cli", "scripts", "tools")
        for sub in ("drivevla", "tools", "scripts", "tests"):
            base = ROOT / sub
            if not base.is_dir():
                continue
            for path in sorted(base.rglob("*.py")):
                if "__pycache__" in path.parts:
                    continue
                rel = path.relative_to(ROOT).as_posix()
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel, feature_version=(3, 9))
                if rel.startswith("drivevla/models/"):
                    for node in ast.walk(tree):
                        mods = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                            [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else []
                        )
                        for mod in mods:
                            for prefix in forbidden_model_prefixes:
                                self.assertFalse(
                                    mod == prefix or mod.startswith(prefix + "."),
                                    f"{rel}:{node.lineno} imports forbidden module {mod!r}",
                                )
        for rel in (
            "drivevla/cache_io.py",
            "drivevla/data/anti_leakage.py",
            "drivevla/data/camera_rectification.py",
            "drivevla/data/lmdb_store.py",
            "drivevla/data/local_mirror.py",
            "drivevla/data/plausibility.py",
            "drivevla/eval/sharding.py",
            "drivevla/train/runtime_ops.py",
            "drivevla/vis/report.py",
        ):
            tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"), filename=rel)
            for node in tree.body:
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                    [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else []
                )
                for mod in mods:
                    self.assertFalse(mod == "torch" or mod.startswith("torch."), f"{rel} has top-level torch import")
        for tree in ("navsim1.1", "navsim2.0"):
            data = yaml.safe_load((ROOT / tree / "navsim/planning/script/config/training/default_training.yaml").read_text(encoding="utf-8"))
            self.assertIn("pkg://drivevla.config.hydra", (data.get("hydra") or {}).get("searchpath") or [])
            self.assertIn("drivevla_base", data.get("defaults") or [])

    def test_package_payload_contains_drivebench_runtime_resources(self):
        cfg = setup_options(ROOT / "setup.py", "1.1")
        with tempfile.TemporaryDirectory() as output:
            distribution = Distribution(cfg)
            distribution.script_name = str(ROOT / "setup.py")
            command = build_py(distribution)
            command.build_lib = output
            command.ensure_finalized()
            command.run()
            package = Path(output) / "drivevla/eval/vqa/drivebench"
            for name in ("system_prompt.txt", "visual_description.json"):
                with self.subTest(resource=name):
                    self.assertEqual((package / name).read_bytes(),
                                     (ROOT / "drivevla/eval/vqa/drivebench" / name).read_bytes())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "tensor dependencies are unavailable")
    def test_legacy_imports_share_the_canonical_model_class(self):
        from drivevla.models.recogdrive.diffusion_planner import ReCogDriveDiffusionPlanner

        for tree in ("navsim1.1", "navsim2.0"):
            path = ROOT / tree / "navsim/agents/recogdrive/recogdrive_diffusion_planner.py"
            spec = importlib.util.spec_from_file_location("legacy_" + tree.replace(".", "_"), path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.assertIs(module.ReCogDriveDiffusionPlanner, ReCogDriveDiffusionPlanner)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "tensor dependencies are unavailable")
    def test_active_navsim_adapter_runs_cached_policy_on_cpu(self):
        import torch
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
        from drivevla.adapters.navsim.agent import ReCogDriveAgent

        policy = ReCogDriveAgent(TrajectorySampling(num_poses=8, interval_length=0.5),
                                 cache_hidden_state=True).cpu().eval()
        features = {"last_hidden_state": torch.zeros(1, 2, 1536),
                    "history_trajectory": torch.zeros(1, 4, 3),
                    "status_feature": torch.zeros(1, 8),
                    "high_command_one_hot": torch.tensor([[0., 1., 0., 0.]])}
        with torch.no_grad():
            predicted = policy(features)["pred_traj"]
        self.assertEqual(tuple(predicted.shape), (1, 8, 3))
        self.assertTrue(torch.isfinite(predicted).all())


if __name__ == "__main__":
    unittest.main()
