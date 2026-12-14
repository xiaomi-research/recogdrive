"""NVIDIA PhysicalAI Autonomous Vehicles (Hugging Face nvidia/PhysicalAI-Autonomous-Vehicles). The data is gated
by the NVIDIA AV dataset license, which forbids distributing derived data: converted caches stay on your machines.

`python -m drivevla.data.physicalai --src <download> --out <cache_path>` converts the clips of a download in the
Hugging Face layout (clip_index.parquet, labels/egomotion/egomotion.chunk_*.zip, camera/<camera>/<camera>.chunk_*.zip):
2 Hz keyframes from the 30 fps videos saved as JPEG (front only, or every mapped camera with --views all), the ~100 Hz
egomotion interpolated at 0.5 s steps (history t = -1.5..0 s, target t = 0.5..5 s) in the current ego frame (the rig:
rear axle on the ground, x forward, y left), velocity and acceleration rotated from the clip's anchor frame into it.
The data has no route, so the command is the turn of the 4 s future path (the nuScenes / UniAD rule). Clips go to the
split clip_index.parquet gives them. The cache has the waymoe2e layout and loads with data_loader=physicalai
(physicalai.root=<cache_path>); every sample is scored by evaluator.name=physicalai (L2 / ADE / FDE).
"""

import argparse
import io
import os
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from drivevla.data.nuscenes import command_one_hot, quaternion_yaw, rotate_to, to_local
from drivevla.data.registry import POSE_INTERVAL_S, horizon, register
from drivevla.data.waymoe2e import WaymoE2ECacheOnlyDataset

CAMERAS = {  # camera_front_tele_30fov has no canonical view
    "camera_front_wide_120fov": "front", "camera_cross_left_120fov": "left", "camera_cross_right_120fov": "right",
    "camera_rear_left_70fov": "back_left", "camera_rear_right_70fov": "back_right", "camera_rear_tele_30fov": "back",
}
HISTORY, FUTURE, COMMAND_POSES = 3, 10, 8


def read_egomotion(frame) -> dict:
    """Arrays over time (s): x, y, yaw (unwrapped) and the anchor-frame velocity / acceleration."""
    frame = frame.sort_values("timestamp")
    yaw = [quaternion_yaw(q) for q in frame[["qw", "qx", "qy", "qz"]].to_numpy()]
    return {"t": frame["timestamp"].to_numpy() * 1e-6, "x": frame["x"].to_numpy(), "y": frame["y"].to_numpy(),
            "yaw": np.unwrap(yaw), **{k: frame[k].to_numpy() for k in ("vx", "vy", "ax", "ay")}}


def keyframe_samples(ego: dict, frame_times: np.ndarray):
    """(time, history (4, 3), target (FUTURE, 3), command, status) at every 0.5 s keyframe the egomotion covers from
    1.5 s before to 5 s after and a video frame lies within half a frame interval of."""
    half_frame = 0.5 * float(np.median(np.diff(frame_times)))
    first = max(ego["t"][0] + HISTORY * POSE_INTERVAL_S, frame_times[0] - half_frame)
    last = min(ego["t"][-1] - FUTURE * POSE_INTERVAL_S, frame_times[-1] + half_frame)
    for now in np.arange(np.ceil(first / POSE_INTERVAL_S), np.floor(last / POSE_INTERVAL_S) + 1) * POSE_INTERVAL_S:
        times = now + POSE_INTERVAL_S * np.arange(-HISTORY, FUTURE + 1)
        poses = np.stack([np.interp(times, ego["t"], ego[k]) for k in ("x", "y", "yaw")], axis=1)
        local = to_local(poses, poses[HISTORY])
        heading = poses[HISTORY, 2]
        velocity = rotate_to([np.interp(now, ego["t"], ego[k]) for k in ("vx", "vy")], heading)
        acceleration = rotate_to([np.interp(now, ego["t"], ego[k]) for k in ("ax", "ay")], heading)
        command = command_one_hot(local[HISTORY + 1 : HISTORY + 1 + COMMAND_POSES])
        status = np.concatenate([command, velocity, acceleration]).astype(np.float32)
        yield now, local[: HISTORY + 1], local[HISTORY + 1 :], command, status


def video_frames(data: bytes, timestamps_us: np.ndarray, times: np.ndarray):
    """RGB frames of an mp4 nearest to `times` (s)."""
    import decord

    nearest = np.abs(timestamps_us[None, :] * 1e-6 - times[:, None]).argmin(axis=1)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(data)
            tmp_path = f.name
        return decord.VideoReader(tmp_path).get_batch(nearest.tolist()).asnumpy()
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def convert(
    src: Path,
    out: Path,
    all_views: bool = False,
    stride: int = 1,
    max_clips: int = 0,
    *,
    exclude_clips=None,
    exclude_clips_file: Path = None,
    nurec_root: Path = None,
    nurec_splits=None,
    rectify: bool = False,
    rectify_hfov_deg: float = 60.0,
    rectify_size=None,
    rectify_config: Path = None,
    storage_format: str = "lmdb",
    shard_size: int = 4096,
    embed_images: bool = True,
) -> int:
    import logging
    import pandas as pd
    from navsim.planning.training.dataset import dump_feature_target_to_pickle as dump
    from drivevla.data.cache_manifest import seal_cache_manifest, unseal_cache_manifest
    from drivevla.data.anti_leakage import resolve_excluded_clips

    log = logging.getLogger("drivevla.data.physicalai")
    if storage_format not in ("gz", "lmdb"):
        raise ValueError(f"storage_format must be 'gz' or 'lmdb', got {storage_format!r}")

    excluded_ids, leakage_sources = resolve_excluded_clips(
        exclude_clips=exclude_clips,
        exclude_clips_file=exclude_clips_file,
        nurec_root=nurec_root,
        nurec_splits=nurec_splits,
    )

    static_rectifiers = None
    calibrations = None
    rectifier_registry = None
    if rectify_config is not None:
        from drivevla.data.camera_rectification import load_rectification_config

        static_rectifiers = load_rectification_config(Path(rectify_config))
    elif rectify:
        from drivevla.data.camera_rectification import RectifierRegistry, VirtualCameraTarget, load_physicalai_calibrations

        calibrations = load_physicalai_calibrations(src)
        rectifier_registry = RectifierRegistry()

    unseal_cache_manifest(out)
    index = pd.read_parquet(src / "clip_index.parquet")
    written = clips = excluded_skipped = 0
    done = False
    lmdb_writers = {}
    write_disk_images = storage_format == "gz" or not embed_images

    base_signature = {
        "source": "physicalai",
        "dataset": "physicalai",
        "all_views": bool(all_views),
        "views": list(CAMERAS.values()) if all_views else ["front"],
        "stride": int(stride),
        "horizon_s": 5.0,
        "storage_format": storage_format,
        "embed_images": bool(embed_images) if storage_format == "lmdb" else False,
        "rectified": bool(rectify or rectify_config is not None),
    }

    def _get_lmdb_writer(split_name: str):
        writer = lmdb_writers.get(split_name)
        if writer is None:
            from drivevla.data.lmdb_store import LMDBShardWriter

            writer = LMDBShardWriter(
                out / split_name,
                source="physicalai",
                split=split_name,
                shard_size=shard_size,
                cache_signature=base_signature,
                cache_metadata={"embed_images": bool(embed_images)},
            )
            lmdb_writers[split_name] = writer
        return writer

    try:
        for ego_zip in sorted((src / "labels" / "egomotion").glob("egomotion.chunk_*.zip")):
            if done:
                break
            chunk = ego_zip.name[len("egomotion."):-len(".zip")]
            cameras = {}
            for name, view in CAMERAS.items():
                path = src / "camera" / name / f"{name}.{chunk}.zip"
                if (view == "front" or all_views) and path.is_file():
                    cameras[name] = path
            if "camera_front_wide_120fov" not in cameras:
                continue
            with zipfile.ZipFile(ego_zip) as zf:
                members = sorted(n for n in zf.namelist() if n.endswith(".egomotion.parquet"))
                for member in members:
                    if max_clips and clips >= max_clips:
                        done = True
                        break
                    clip = member[: -len(".egomotion.parquet")]
                    if clip in excluded_ids or clip.lower() in excluded_ids:
                        excluded_skipped += 1
                        continue
                    if clip not in index.index:
                        continue
                    split = str(index.at[clip, "split"])
                    ego = read_egomotion(pd.read_parquet(io.BytesIO(zf.read(member))))
                    videos = {}
                    for name, path in cameras.items():
                        with zipfile.ZipFile(path) as cz:
                            stamps = pd.read_parquet(io.BytesIO(cz.read(f"{clip}.{name}.timestamps.parquet")))
                            videos[name] = (cz.read(f"{clip}.{name}.mp4"), stamps.sort_values("frame_index")["timestamp"].to_numpy())
                    samples = list(keyframe_samples(ego, videos["camera_front_wide_120fov"][1] * 1e-6))[::stride]
                    if not samples:
                        continue
                    times = np.array([s[0] for s in samples])
                    frames = {name: video_frames(data, stamps, times) for name, (data, stamps) in videos.items()}

                    clip_rectifiers = {}
                    if static_rectifiers is not None:
                        for name in cameras:
                            view = CAMERAS[name]
                            rect = static_rectifiers.get(name) or static_rectifiers.get(view)
                            if rect is not None:
                                clip_rectifiers[name] = rect
                    elif rectify and calibrations is not None and rectifier_registry is not None:
                        for name in cameras:
                            intr = calibrations.get((clip, name))
                            if intr is not None:
                                tgt_w, tgt_h = (int(rectify_size[0]), int(rectify_size[1])) if rectify_size else (intr.width, intr.height)
                                target = VirtualCameraTarget.from_fov(tgt_w, tgt_h, hfov_deg=rectify_hfov_deg)
                                clip_rectifiers[name] = rectifier_registry.get(intr, target)

                    image_dir = (out / "images" / split).resolve()
                    if write_disk_images:
                        image_dir.mkdir(parents=True, exist_ok=True)
                    for k, (now, history, target_traj, command, status) in enumerate(samples):
                        token = f"{re.sub(r'[^A-Za-z0-9_-]', '_', clip)}-{round(now * 1e3):06d}"
                        camera_paths = []
                        embedded_bytes = {} if (storage_format == "lmdb" and embed_images) else None
                        for name in cameras:
                            view = CAMERAS[name]
                            frame_arr = frames[name][k]
                            if name in clip_rectifiers:
                                frame_arr = clip_rectifiers[name].rectify_array(frame_arr)
                            pil_img = Image.fromarray(frame_arr)
                            if embedded_bytes is not None:
                                buf = io.BytesIO()
                                pil_img.save(buf, format="JPEG", quality=95)
                                embedded_bytes[view] = buf.getvalue()
                            else:
                                path = image_dir / (f"{token}.jpg" if view == "front" else f"{token}_{view}.jpg")
                                pil_img.save(path, quality=95)
                                camera_paths.append((view, str(path)))
                        features = {
                            "history_trajectory": torch.tensor(history, dtype=torch.float32),
                            "high_command_one_hot": torch.tensor(command),
                            "status_feature": torch.tensor(status),
                        }
                        if embedded_bytes is None:
                            features["camera_paths"] = camera_paths
                        trajectory = torch.tensor(target_traj, dtype=torch.float32)
                        targets = {"trajectory": trajectory}
                        eval_data = {"trajectory": trajectory}
                        if storage_format == "lmdb":
                            _get_lmdb_writer(split).write_sample(
                                token,
                                features,
                                targets,
                                eval_data=eval_data,
                                image_bytes=embedded_bytes,
                                clip_id=clip,
                                frame_idx=k,
                                timestamp_us=int(round(float(now) * 1e6)),
                            )
                        else:
                            sample_dir = out / split / token
                            sample_dir.mkdir(parents=True, exist_ok=True)
                            dump(sample_dir / "features.gz", features)
                            dump(sample_dir / "targets.gz", targets)
                            dump(sample_dir / "eval.gz", eval_data)
                        written += 1
                    clips += 1
        for writer in lmdb_writers.values():
            writer.finalize()
        lmdb_writers.clear()
    finally:
        for writer in lmdb_writers.values():
            writer._close_current_shard()

    if excluded_skipped:
        log.info("PhysicalAI anti-leakage excluded %d overlapping clips (%s)", excluded_skipped, ", ".join(leakage_sources))
    if written > 0:
        seal_cache_manifest(
            out,
            signature=base_signature,
            metadata={
                "num_samples": written,
                "num_clips": clips,
                "excluded_clips_skipped": excluded_skipped,
                "anti_leakage_sources": leakage_sources,
                "embed_images": bool(embed_images) if storage_format == "lmdb" else False,
            },
        )
    return written


@register("physicalai")
def physicalai_loader(cfg, agent, split: str):
    if split not in ("train", "val"):
        raise ValueError(f"PhysicalAI loader supports train/val splits, got {split!r}")
    root = OmegaConf.select(cfg, "physicalai.root")
    if not root:
        raise ValueError("set physicalai.root to a cache built by python -m drivevla.data.physicalai")
    from drivevla.data.lmdb_store import agent_lmdb_image_options

    decode_images, views, fallback_first = agent_lmdb_image_options(agent)
    return WaymoE2ECacheOnlyDataset(
        root,
        "train" if split == "train" else "val",
        horizon(agent),
        agent.get_target_builders(),
        local_cache_dir=OmegaConf.select(cfg, "local_cache_dir", default=None),
        decode_images=decode_images,
        views=views,
        fallback_first_view=fallback_first,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PhysicalAI-AV download (Hugging Face layout) -> recogdrive cache")
    parser.add_argument("--src", required=True, type=Path, help="holds clip_index.parquet, labels/ and camera/")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--views", choices=["front", "all"], default="front", help="all: every mapped camera")
    parser.add_argument("--stride", type=int, default=1, help="keep every n-th 2 Hz keyframe")
    parser.add_argument("--max-clips", type=int, default=0, help="stop after this many clips (0: all)")
    parser.add_argument("--exclude-clips-file", type=Path, default=None,
                        help="anti-leakage blacklist (.txt/.json/.yaml/.csv/.parquet) of clip IDs to skip")
    parser.add_argument("--nurec-root", type=Path, default=None,
                        help="NuRec / AlpaSim dataset directory whose reconstructed clips are excluded from training")
    parser.add_argument("--rectify", action="store_true",
                        help="rectify PhysicalAI f-theta fisheye cameras using downloaded calibration parquets")
    parser.add_argument("--rectify-hfov", type=float, default=60.0, help="target virtual pinhole horizontal FOV (deg)")
    parser.add_argument("--rectify-config", type=Path, default=None, help="explicit camera rectification YAML/JSON")
    parser.add_argument("--format", dest="storage_format", choices=["lmdb", "gz"], default="lmdb",
                        help="storage backend: lmdb (default unified drivevla.lmdb) or gz (legacy per-sample files)")
    parser.add_argument("--shard-size", type=int, default=4096, help="samples per LMDB shard")
    parser.add_argument("--no-embed-images", action="store_true", help="keep JPEGs as disk files in LMDB mode")
    args = parser.parse_args()
    written = convert(
        args.src,
        args.out,
        args.views == "all",
        args.stride,
        args.max_clips,
        exclude_clips_file=args.exclude_clips_file,
        nurec_root=args.nurec_root,
        rectify=args.rectify,
        rectify_hfov_deg=args.rectify_hfov,
        rectify_config=args.rectify_config,
        storage_format=args.storage_format,
        shard_size=args.shard_size,
        embed_images=not args.no_embed_images,
    )
    print(f"wrote {written} samples to {args.out} (format={args.storage_format})")
    if written > 0:
        from drivevla.data.action_norm import compute_action_norm_stats

        for split_name in ("train", "val"):
            if (args.out / split_name).is_dir():
                stats = compute_action_norm_stats(args.out, split=split_name)
                print(f"{split_name} action_norm overrides:", " ".join(stats["hydra_overrides"]))
