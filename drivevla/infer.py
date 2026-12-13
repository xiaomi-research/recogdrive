"""Inference with a trained checkpoint on any registered planning data source: `run_recogdrive_infer.py` (Hydra, the training
config) with

    infer.checkpoint=/path/to/epoch_xxx.ckpt   weights exported by the trainer (its `_vlm` export is used if present)
    infer.split=val                            train | val | test (NAVSIM test: every scene of train_test_split)
    infer.visualize=16                         the first N samples drawn to <output_dir>/vis/<token>.png
    data_loader=nuscenes ...                   the data source, configured as for training (or infer.data_loader)

It writes <output_dir>/predictions.json, {token: [[x, y, heading], ...]} in the ego frame at 0.5 s spacing. Launched
with torchrun, the samples are sharded over the GPUs. `infer.serve=<protocol>` serves the checkpoint to a closed-loop
simulator instead (drivevla.closedloop).
"""

import itertools
import json
import logging
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

logger = logging.getLogger("drivevla.infer")

EVAL_AGENT = {"checkpoint_path": None, "grpo": False, "cache_mode": False, "train_backbone": False}


def vlm_export_path(ckpt: Path, checkpoint=None):
    """Honor safetensors/legacy checkpoint metadata; retain the `_vlm` directory convention for old checkpoints."""
    from drivevla.distributed.checkpoint import read_checkpoint_metadata

    metadata = read_checkpoint_metadata(ckpt) if checkpoint is None else checkpoint
    expected = metadata.get("vlm_export") if isinstance(metadata, dict) else None
    if expected is not None and not isinstance(expected, bool):
        raise ValueError(f"{ckpt} has invalid vlm_export metadata")
    directory = ckpt.with_name(ckpt.stem + "_vlm")
    if expected is True and not directory.is_dir():
        raise FileNotFoundError(f"{ckpt} requires its full VLM export: {directory}")
    return directory if expected is not False and directory.is_dir() else None


def load_weights(agent, ckpt: Path, state=None) -> None:
    from drivevla.distributed.checkpoint import canonical, load_model_checkpoint

    if state is None:
        state, _ = load_model_checkpoint(ckpt)
    state = {canonical(k): v for k, v in state.items()}
    state = {k[len("agent."):] if k.startswith("agent.") else k: v for k, v in state.items()}
    if any(cls.__module__ in ("drivevla.adapters.navsim.agent", "recogdrive.adapters.navsim.agent") and cls.__name__ == "ReCogDriveAgent"
           for cls in type(agent).__mro__):
        state = {key: value for key, value in state.items()
                 if not key.startswith(("action_head.old_policy.", "action_head.ref_policy."))}
    missing, unexpected = agent.load_state_dict(state, strict=False)
    # checkpoints hold the trained parameters; frozen ones (the VLM from vlm_path, fixed planner parts) keep their values
    trainable = {name for name, p in agent.named_parameters() if p.requires_grad}
    missing = [k for k in missing if k in trainable]
    if missing or unexpected:
        raise ValueError(f"{ckpt} does not match the model: missing {missing[:5]}, unexpected {unexpected[:5]}")


def load_agent(cfg, device, *, restore_compute_dtypes: bool = False):
    """The policy of `cfg.agent` with the weights of infer.checkpoint (and its `_vlm` export), in eval mode.

    Matches original ReCogDrive HEAD and NavsimEvaluator (`ReCogDriveAgent.initialize`) precision by
    default; set `restore_compute_dtypes=True` explicitly to cast loaded weights to recorded training
    compute dtypes.
    """
    from drivevla.adapters import check_policy, restore_compute_parameter_dtypes
    from drivevla.distributed.checkpoint import load_model_checkpoint

    ckpt = Path(str(OmegaConf.select(cfg, "infer.checkpoint") or ""))
    if not ckpt.is_file():
        raise FileNotFoundError(f"infer.checkpoint={ckpt} is not a file")
    agent_cfg = OmegaConf.to_container(cfg.agent, resolve=True)
    agent_cfg.update({key: value for key, value in EVAL_AGENT.items() if key in agent_cfg})
    state_dict, metadata = load_model_checkpoint(ckpt)
    vlm = vlm_export_path(ckpt, metadata)
    if vlm is not None:
        agent_cfg["vlm_path"] = str(vlm)
    agent = instantiate(agent_cfg)
    check_policy(agent)
    load_weights(agent, ckpt, state_dict)
    if restore_compute_dtypes:
        restore_compute_parameter_dtypes(agent, metadata.get("compute_parameter_dtypes"))
    return agent.to(device).eval()


def load_agent_from_checkpoint(
    ckpt: Path,
    device,
    *,
    explicit_config: Path = None,
    overrides=(),
    allow_agent_overrides=(),
):
    """Replay the training config saved next to `ckpt` and load the policy in eval mode."""
    from drivevla.config.replay import load_replay_config

    cfg, _ = load_replay_config(
        Path(ckpt),
        explicit_config=explicit_config,
        overrides=overrides,
        allow_agent_overrides=allow_agent_overrides,
    )
    OmegaConf.set_struct(cfg, False)
    if "infer" not in cfg or cfg.infer is None:
        cfg.infer = OmegaConf.create({})
    cfg.infer.checkpoint = str(Path(ckpt).expanduser().resolve())
    return load_agent(cfg, device), cfg


def run(cfg) -> None:
    if OmegaConf.select(cfg, "preflight.enabled"):
        from drivevla.navsim_preflight import run_preflight

        if OmegaConf.select(cfg, "infer.serve"):
            raise ValueError("NAVSIM preflight checks open-loop inference inputs")
        checkpoint = OmegaConf.select(cfg, "infer.checkpoint")
        if not checkpoint:
            raise ValueError("Set infer.checkpoint to check inference inputs")
        split = str(OmegaConf.select(cfg, "infer.split") or "val")
        return run_preflight(cfg, [split], checkpoint, loader=OmegaConf.select(cfg, "infer.data_loader"))

    from drivevla.adapters import predict
    from drivevla.data import LOADERS, dataset_of, import_plugins, loader_name, make_loader
    from drivevla.data.registry import with_worker_transform
    from drivevla.distributed import DistributedContext

    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s - %(message)s", level=logging.INFO)
    import_plugins(cfg)
    protocol = OmegaConf.select(cfg, "infer.serve")
    if protocol:
        from drivevla.closedloop import serve

        return serve(cfg, str(protocol))
    name = str(OmegaConf.select(cfg, "infer.data_loader") or loader_name(cfg))
    if name == "vqa":
        raise ValueError("VQA answer generation uses drivevla.eval.vqa; this entry writes planning trajectories")
    ctx = DistributedContext()
    ckpt = Path(str(OmegaConf.select(cfg, "infer.checkpoint")))
    agent = load_agent(cfg, ctx.device)

    split = str(OmegaConf.select(cfg, "infer.split") or "val")
    dataset = with_worker_transform(LOADERS[name](cfg, agent, split), agent)
    predictions = predict(agent, make_loader(dataset, cfg.dataloader.params, False, ctx.rank, ctx.world_size), ctx)
    if ctx.is_main:
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "predictions.json").write_text(
            json.dumps({token: np.round(poses, 4).tolist() for token, poses in predictions.items()}))
        logger.info("%d %s/%s predictions from %s -> %s", len(predictions), name, split, ckpt, out_dir / "predictions.json")
        count = int(OmegaConf.select(cfg, "infer.visualize") or 0)
        if count:
            visualize(dataset_of(dataset), predictions, out_dir / "vis", count, getattr(agent, "target_to_waypoint", None))
    ctx.close()


def front_image(features: dict):
    for view, path in features.get("camera_paths", []):
        if view == "front":
            return path
    tensor = features.get("image_path_tensor")
    return "".join(map(chr, itertools.takewhile(bool, tensor.tolist()))) if tensor is not None else None


def visualize(dataset, predictions, out_dir: Path, count: int, to_waypoint=None) -> None:
    """Front camera next to a bird's-eye view (x forward up, y left) of history, ground truth and prediction."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    for index in range(min(count, len(dataset))):
        features, targets, token = dataset[index]
        if token not in predictions:
            continue
        fig, bev = plt.subplots(figsize=(5, 5))
        tracks = [("history", features["history_trajectory"], "gray")]
        if "trajectory" in targets:
            truth = targets["trajectory"]
            tracks.append(("ground truth", to_waypoint(truth) if to_waypoint else truth, "tab:green"))
        tracks.append(("prediction", predictions[token], "tab:red"))
        for label, poses, color in tracks:
            poses = np.asarray(poses, dtype=np.float64)
            bev.plot(-poses[:, 1], poses[:, 0], "o-", ms=3, color=color, label=label)
        bev.set_aspect("equal", adjustable="datalim")  # a straight drive keeps a square panel
        bev.set_title(token, fontsize=8)
        bev.set_xlabel("right (m)")
        bev.set_ylabel("forward (m)")
        bev.grid(alpha=0.3)
        bev.legend()
        fig.tight_layout()
        fig.canvas.draw()
        plot = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
        plt.close(fig)
        path = front_image(features)
        panels = [plot]
        if path:  # pasted with PIL: matplotlib's imshow is not needed for a photo
            camera = path.convert("RGB") if isinstance(path, Image.Image) else Image.open(path).convert("RGB")
            panels.insert(0, camera.resize((round(camera.width * plot.height / camera.height), plot.height)))
        canvas = Image.new("RGB", (sum(p.width for p in panels), plot.height), "white")
        x = 0
        for panel in panels:
            canvas.paste(panel, (x, 0))
            x += panel.width
        canvas.save(out_dir / f"{token}.png")
    logger.info("visualized %d samples -> %s", min(count, len(dataset)), out_dir)
