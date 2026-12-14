"""Unified sharded LMDB storage backend (`drivevla.lmdb`) with page-aligned `madvise`,
fork-safe LRU handles, lazy view decoding, clip-contiguous sharding, and local SSD staging.

Directory layout per split:
  <cache_root>/<split>/
    cache_manifest.json      # schema="drivevla.cache_manifest", schema_version=1
    index.json               # dict: schema="drivevla.lmdb", schema_version=1, samples=[...]
    index.parquet            # columnar metadata index (written when pyarrow is available)
    shards/
      shard_00000.lmdb/
        data.mdb

Key protocol inside each shard:
  {token}/features           # pickled dict (never mutates camera_paths / cameras)
  {token}/targets            # pickled dict
  {token}/eval               # optional pickled dict
  {token}/img/{view}         # optional raw JPEG/PNG bytes
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gzip
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import pickle
import shutil
import sys
from tempfile import NamedTemporaryFile
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from drivevla.data.cache_manifest import (
    build_cache_signature,
    read_cache_manifest,
    seal_cache_manifest,
    unseal_cache_manifest,
    write_cache_manifest,
)
from drivevla.data.local_mirror import mirror_to_local

logger = logging.getLogger("drivevla.lmdb_store")

INDEX_FILENAME = "index.json"
PARQUET_INDEX_FILENAME = "index.parquet"
SHARDS_DIRNAME = "shards"
LMDB_SCHEMA = "drivevla.lmdb"
LMDB_SCHEMA_VERSION = 1

EMBEDDED_VIEWS_KEY = "_drivevla_embedded_views"
LEGACY_EMBEDDED_VIEWS_KEYS = ("_lmdb_image_views", "_embedded_views")

LOCAL_CACHE_ENV = "DRIVEVLA_LOCAL_CACHE_DIR"
LEGACY_LOCAL_CACHE_ENVS = ("RECOGDRIVE_LOCAL_CACHE_DIR", "UNIDRIVE_LOCAL_CACHE_DIR")

DEFAULT_MAX_OPEN_ENVS = 128
DEFAULT_SHARD_SIZE = 4096

_MADV_WILLNEED = 3
_LIBC = None
_PAGE_SIZE = 4096
if sys.platform.startswith("linux") and hasattr(os, "sysconf"):
    try:
        _PAGE_SIZE = int(os.sysconf("SC_PAGE_SIZE"))
        _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
        _LIBC.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        _LIBC.madvise.restype = ctypes.c_int
    except (OSError, AttributeError):
        _LIBC = None


def _require_lmdb():
    try:
        import lmdb
    except ImportError as exc:
        raise ImportError(
            "Sharded LMDB cache requires `lmdb`. Install it with `pip install lmdb`."
        ) from exc
    return lmdb


def advise_will_need(buffer: Any) -> bool:
    """Ask the Linux kernel to asynchronously fault page-aligned mapped LMDB pages into page cache."""
    if _LIBC is None or not buffer:
        return False
    try:
        arr = np.frombuffer(buffer, dtype=np.uint8)
    except (TypeError, ValueError, BufferError):
        return False
    if arr.size == 0:
        return False
    addr = int(arr.ctypes.data)
    start = addr - (addr % _PAGE_SIZE)
    length = (addr + int(arr.size)) - start
    return _LIBC.madvise(ctypes.c_void_p(start), ctypes.c_size_t(length), ctypes.c_int(_MADV_WILLNEED)) == 0


def is_lmdb_split(split_root: Path) -> bool:
    root = Path(split_root)
    return (root / INDEX_FILENAME).is_file() and (root / SHARDS_DIRNAME).is_dir()


def resolve_local_cache_dir(explicit: Optional[Union[str, Path]] = None) -> Optional[Path]:
    raw = explicit
    if raw is None:
        raw = os.environ.get(LOCAL_CACHE_ENV)
        if not raw:
            for legacy_env in LEGACY_LOCAL_CACHE_ENVS:
                raw = os.environ.get(legacy_env)
                if raw:
                    break
    if not raw:
        return None
    text = str(raw).strip()
    return Path(text).expanduser().resolve() if text else None


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(path))
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _write_index_parquet(path: Path, records: Sequence[Mapping[str, Any]]) -> Optional[Path]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        return None
    cols = {
        "token": [str(r["token"]) for r in records],
        "shard": [str(r["shard"]) for r in records],
        "clip_id": [str(r.get("clip_id") or "") for r in records],
        "frame_idx": [int(r.get("frame_idx") or 0) for r in records],
        "timestamp_us": [int(r.get("timestamp_us") or 0) for r in records],
        "visual_token_cost": [float(r.get("visual_token_cost") or 0.0) for r in records],
        "scenario_tags": [",".join(r.get("scenario_tags") or ()) for r in records],
        "has_eval": [bool(r.get("has_eval", False)) for r in records],
    }
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        pq.write_table(pa.table(cols), tmp)
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return path


_TURBOJPEG_LOCK = threading.Lock()
_TURBOJPEG_INSTANCE = None
_TURBOJPEG_PID: Optional[int] = None


def _get_turbojpeg():
    global _TURBOJPEG_INSTANCE, _TURBOJPEG_PID
    pid = os.getpid()
    if _TURBOJPEG_INSTANCE is not None and _TURBOJPEG_PID == pid:
        return _TURBOJPEG_INSTANCE
    with _TURBOJPEG_LOCK:
        if _TURBOJPEG_INSTANCE is None or _TURBOJPEG_PID != pid:
            from turbojpeg import TurboJPEG

            _TURBOJPEG_INSTANCE = TurboJPEG()
            _TURBOJPEG_PID = pid
        return _TURBOJPEG_INSTANCE


def agent_lmdb_image_options(agent) -> Tuple[bool, Optional[Tuple[str, ...]], bool]:
    """Return `(decode_images, views, fallback_first_view)` requested by `agent` for lazy LMDB decoding."""
    if getattr(agent, "cache_hidden_state", False):
        return False, None, False
    cameras = getattr(agent, "cameras", None)
    if cameras:
        return True, tuple(str(v) for v in cameras), False
    if getattr(agent, "cam_type", None) == "single":
        return True, ("front",), True
    return True, None, False


def decode_image_bytes(
    raw: bytes,
    *,
    decoder: str = "pil",
    output: str = "pil",
) -> Any:
    """Decode embedded JPEG/PNG bytes with explicit backend and strictly normalized output type.

    `output="bytes"` returns raw bytes without decoding; `"pil"` always returns RGB `PIL.Image`;
    `"numpy"` always returns a contiguous RGB `uint8` `np.ndarray`.
    """
    out_mode = str(output).lower()
    if out_mode not in ("pil", "numpy", "bytes"):
        raise ValueError(f"Unsupported image_output {output!r}; expected 'pil', 'numpy', or 'bytes'")
    if out_mode == "bytes":
        return bytes(raw)

    dec_mode = str(decoder).lower()
    if dec_mode == "pil":
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return img if out_mode == "pil" else np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
    if dec_mode == "cv2":
        import cv2

        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return decode_image_bytes(raw, decoder="pil", output=out_mode)
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return Image.fromarray(rgb, mode="RGB") if out_mode == "pil" else rgb
    if dec_mode == "turbojpeg":
        try:
            from turbojpeg import TJPF_RGB

            rgb = np.ascontiguousarray(_get_turbojpeg().decode(raw, pixel_format=TJPF_RGB))
            return Image.fromarray(rgb, mode="RGB") if out_mode == "pil" else rgb
        except ImportError:
            return decode_image_bytes(raw, decoder="pil", output=out_mode)
    raise ValueError(f"Unsupported image_decoder {decoder!r}; expected 'pil', 'cv2', or 'turbojpeg'")


decode_jpeg_bytes = decode_image_bytes


def _decode_image_bytes(raw: bytes, backend: str = "pil") -> Image.Image:
    return decode_image_bytes(raw, decoder=backend, output="pil")


def _stage_shard_to_local(src_shard_dir: Path, mirror_root: Path) -> Path:
    """Lazily mirror a read-only LMDB shard to node-local SSD with cross-process locking."""
    return mirror_to_local(src_shard_dir, mirror_root)


class LMDBShardWriter:
    """Writes `(features, targets, eval, image_bytes)` samples into bounded-size, clip-contiguous LMDB shards."""

    def __init__(
        self,
        split_root: Path,
        *,
        source: str = "dataset",
        split: Optional[str] = None,
        shard_size: int = DEFAULT_SHARD_SIZE,
        initial_map_size: Optional[int] = None,
        commit_interval: int = 256,
        keep_clips_contiguous: bool = True,
        overwrite: bool = True,
        cache_signature: Optional[Mapping[str, Any]] = None,
        cache_metadata: Optional[Mapping[str, Any]] = None,
        write_manifest: bool = True,
    ) -> None:
        self._lmdb = _require_lmdb()
        self.split_root = Path(split_root)
        self.source = str(source)
        self.split = str(split) if split is not None else self.split_root.name
        self.shards_dir = self.split_root / SHARDS_DIRNAME
        self.shard_size = max(1, int(shard_size))
        self.keep_clips_contiguous = bool(keep_clips_contiguous)
        self._max_shard_size = max(self.shard_size + 1, int(self.shard_size * 1.5))
        self.cache_signature = dict(cache_signature) if cache_signature is not None else None
        self.cache_metadata = dict(cache_metadata) if cache_metadata is not None else None
        self.write_manifest = bool(write_manifest)

        if not overwrite and ((self.split_root / INDEX_FILENAME).exists() or self.shards_dir.exists()):
            raise FileExistsError(f"LMDB split already exists: {self.split_root}")

        self.split_root.mkdir(parents=True, exist_ok=True)
        unseal_cache_manifest(self.split_root)
        (self.split_root / INDEX_FILENAME).unlink(missing_ok=True)
        (self.split_root / PARQUET_INDEX_FILENAME).unlink(missing_ok=True)
        if self.shards_dir.exists():
            shutil.rmtree(self.shards_dir)
        self.shards_dir.mkdir(parents=True, exist_ok=True)

        if initial_map_size is None:
            # Linux uses sparse mmap (virtual); Windows allocates full map_size on disk.
            initial_map_size = 64 * 1024 * 1024 if os.name == "nt" else 1024 * 1024 * 1024
        self._initial_map_size = int(initial_map_size)
        self._commit_interval = max(1, int(commit_interval))

        self._records: List[Dict[str, Any]] = []
        self._seen_tokens: set = set()
        self._shard_index = -1
        self._in_current_shard = 0
        self._current_clip_id: str = ""
        self._pending_in_txn = 0
        self._pending_pairs: List[Tuple[bytes, bytes]] = []
        self._current_shard_name: Optional[str] = None
        self._env = None
        self._txn = None

    def _open_next_shard(self) -> None:
        self._close_current_shard()
        self._shard_index += 1
        self._in_current_shard = 0
        self._current_shard_name = f"shard_{self._shard_index:05d}.lmdb"
        shard_dir = self.shards_dir / self._current_shard_name
        if shard_dir.exists():
            shutil.rmtree(shard_dir)
        shard_dir.mkdir(parents=True, exist_ok=True)
        self._env = self._lmdb.open(
            str(shard_dir),
            map_size=self._initial_map_size,
            subdir=True,
            lock=True,
            sync=False,
            metasync=False,
            writemap=False,
            max_readers=128,
        )
        self._txn = self._env.begin(write=True)
        self._pending_in_txn = 0
        self._pending_pairs = []

    def _close_current_shard(self) -> None:
        if self._txn is not None:
            self._txn.commit()
            self._txn = None
        if self._env is not None:
            self._env.sync()
            self._env.close()
            self._env = None
        self._pending_in_txn = 0
        self._pending_pairs = []

    def _put_pairs(self, pairs: Sequence[Tuple[bytes, bytes]]) -> None:
        batch = list(pairs)
        to_write = batch
        while True:
            try:
                for key, val in to_write:
                    self._txn.put(key, val)
                self._pending_pairs.extend(batch)
                self._pending_in_txn += 1
                if self._pending_in_txn >= self._commit_interval:
                    self._txn.commit()
                    self._txn = self._env.begin(write=True)
                    self._pending_in_txn = 0
                    self._pending_pairs = []
                return
            except self._lmdb.MapFullError:
                self._txn.abort()
                replay = [*self._pending_pairs, *batch]
                cur_size = int(self._env.info()["map_size"])
                needed = sum(len(k) + len(v) for k, v in replay) * 4
                new_size = max(cur_size * 2, cur_size + needed)
                self._env.set_mapsize(new_size)
                self._txn = self._env.begin(write=True)
                to_write = replay

    def _should_roll_shard(self, clip_str: str) -> bool:
        if self._env is None:
            return True
        if self._in_current_shard < self.shard_size:
            return False
        if not self.keep_clips_contiguous or not clip_str:
            return True
        if clip_str != self._current_clip_id:
            return True
        return self._in_current_shard >= self._max_shard_size

    def write_sample(
        self,
        token: str,
        features: Mapping[str, Any],
        targets: Mapping[str, Any],
        *,
        eval_data: Optional[Mapping[str, Any]] = None,
        image_bytes: Optional[Mapping[str, bytes]] = None,
        clip_id: str = "",
        frame_idx: int = 0,
        timestamp_us: int = 0,
        visual_token_cost: float = 0.0,
        scenario_tags: Sequence[str] = (),
    ) -> None:
        token = str(token)
        clip_str = str(clip_id or "")
        if token in self._seen_tokens:
            raise ValueError(f"Duplicate token written to LMDB shard store: {token!r}")
        if self._should_roll_shard(clip_str):
            self._open_next_shard()

        feat_dict = dict(features)
        pairs: List[Tuple[bytes, bytes]] = []
        if image_bytes:
            views = [str(v) for v in image_bytes.keys()]
            feat_dict[EMBEDDED_VIEWS_KEY] = views
            for view, raw in image_bytes.items():
                pairs.append((f"{token}/img/{view}".encode("utf-8"), bytes(raw)))

        pairs.append((f"{token}/features".encode("utf-8"), pickle.dumps(feat_dict, protocol=pickle.HIGHEST_PROTOCOL)))
        pairs.append((f"{token}/targets".encode("utf-8"), pickle.dumps(dict(targets), protocol=pickle.HIGHEST_PROTOCOL)))
        has_eval = eval_data is not None
        if has_eval:
            pairs.append((f"{token}/eval".encode("utf-8"), pickle.dumps(dict(eval_data), protocol=pickle.HIGHEST_PROTOCOL)))

        self._put_pairs(pairs)
        self._seen_tokens.add(token)
        self._records.append({
            "token": token,
            "shard": self._current_shard_name,
            "clip_id": clip_str,
            "frame_idx": int(frame_idx),
            "timestamp_us": int(timestamp_us),
            "visual_token_cost": float(visual_token_cost),
            "scenario_tags": [str(t) for t in scenario_tags],
            "has_eval": has_eval,
        })
        self._in_current_shard += 1
        self._current_clip_id = clip_str

    def finalize(self) -> int:
        self._close_current_shard()
        if any(r["clip_id"] for r in self._records):
            self._records.sort(key=lambda r: (r["clip_id"], r["frame_idx"], r["timestamp_us"], r["token"]))
        else:
            self._records.sort(key=lambda r: r["token"])
        _atomic_write_json(self.split_root / INDEX_FILENAME, {
            "schema": LMDB_SCHEMA,
            "schema_version": LMDB_SCHEMA_VERSION,
            "source": self.source,
            "split": self.split,
            "num_samples": len(self._records),
            "num_shards": self._shard_index + 1,
            "samples": self._records,
        })
        _write_index_parquet(self.split_root / PARQUET_INDEX_FILENAME, self._records)
        if self.write_manifest:
            extra_sig = dict(self.cache_signature or {})
            extra_sig.setdefault("storage_format", "lmdb")
            sig = build_cache_signature(
                source=self.source,
                split=self.split,
                schema=LMDB_SCHEMA,
                extra=extra_sig,
            )
            meta = {
                "num_samples": len(self._records),
                "num_shards": self._shard_index + 1,
                "shard_size": self.shard_size,
                **(self.cache_metadata or {}),
            }
            write_cache_manifest(self.split_root, sig, metadata=meta, overwrite=True)
        return len(self._records)

    def __enter__(self) -> "LMDBShardWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.finalize()
        else:
            if self._txn is not None:
                self._txn.abort()
                self._txn = None
            if self._env is not None:
                self._env.close()
                self._env = None


class LMDBShardReader:
    """Fork-safe, LRU-bounded reader for `drivevla.lmdb` splits with lazy view decoding and local SSD staging."""

    def __init__(
        self,
        split_root: Path,
        *,
        mirror_root: Optional[Union[str, Path]] = None,
        local_mirror_root: Optional[Union[str, Path]] = None,
        max_open_envs: int = DEFAULT_MAX_OPEN_ENVS,
        image_decoder: str = "pil",
        image_output: str = "pil",
        views: Optional[Sequence[str]] = None,
        fallback_first_view: bool = False,
    ) -> None:
        _require_lmdb()
        self.split_root = Path(split_root).expanduser().resolve()
        self.shards_dir = self.split_root / SHARDS_DIRNAME
        resolved_mirror = mirror_root if mirror_root is not None else local_mirror_root
        self.mirror_root = resolve_local_cache_dir(resolved_mirror)
        self._max_open_envs = max(1, int(max_open_envs))
        self.image_decoder = str(image_decoder).lower()
        self.image_output = str(image_output).lower()
        self.views = tuple(str(v) for v in views) if views is not None else None
        self.fallback_first_view = bool(fallback_first_view)

        index_path = self.split_root / INDEX_FILENAME
        if not index_path.is_file():
            raise FileNotFoundError(f"LMDB split index not found: {index_path}")
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            samples = payload
            self.schema = LMDB_SCHEMA
            self.source = ""
            self.split = self.split_root.name
        elif isinstance(payload, dict):
            samples = list(payload.get("samples", []))
            self.schema = str(payload.get("schema", LMDB_SCHEMA))
            accepted = {LMDB_SCHEMA, "unidrivevla.lmdb.v2", "recogdrive.lmdb.v1"}
            if self.schema not in accepted:
                raise ValueError(f"Unsupported LMDB schema {self.schema!r} in {index_path}; expected {sorted(accepted)}")
            self.source = str(payload.get("source", ""))
            self.split = str(payload.get("split", self.split_root.name))
        else:
            raise ValueError(f"Unsupported LMDB index format in {index_path}")

        self.records: List[Dict[str, Any]] = samples
        self.tokens: List[str] = [str(r["token"]) for r in self.records]
        self._token_to_shard: Dict[str, str] = {str(r["token"]): str(r["shard"]) for r in self.records}
        self._eval_tokens: set = {str(r["token"]) for r in self.records if r.get("has_eval")}
        self._mirror_key = hashlib.sha256(str(self.split_root).encode("utf-8")).hexdigest()[:16]

        self._owner_pid: Optional[int] = None
        self._envs: Optional[OrderedDict[str, Any]] = None
        self._lock = threading.RLock()

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_owner_pid"] = None
        state["_envs"] = None
        state["_lock"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._lock = threading.RLock()

    def _env_lock(self) -> threading.RLock:
        lock = getattr(self, "_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._lock = lock
        return lock

    def has_eval(self, token: str) -> bool:
        return token in self._eval_tokens

    def sequences(self) -> List[List[int]]:
        """Group sample indices into clip sequences ordered by `(frame_idx, timestamp_us, token)`.

        Samples with empty `clip_id` are never merged together and each form a singleton `[idx]`.
        """
        grouped: Dict[str, List[Tuple[int, int, str, int]]] = {}
        order: List[Tuple[str, Optional[int]]] = []
        for idx, rec in enumerate(self.records):
            clip = str(rec.get("clip_id") or "")
            if not clip:
                order.append(("", idx))
                continue
            if clip not in grouped:
                grouped[clip] = []
                order.append((clip, None))
            grouped[clip].append((
                int(rec.get("frame_idx") or 0),
                int(rec.get("timestamp_us") or 0),
                str(rec["token"]),
                idx,
            ))
        out: List[List[int]] = []
        for clip, single_idx in order:
            if not clip:
                out.append([int(single_idx)])
            else:
                members = sorted(grouped[clip], key=lambda item: (item[0], item[1], item[2]))
                out.append([item[3] for item in members])
        return out

    def _ensure_env_pool(self) -> OrderedDict:
        pid = os.getpid()
        if self._envs is None or self._owner_pid != pid:
            if self._envs is not None:
                for env in self._envs.values():
                    try:
                        env.close()
                    except Exception:
                        pass
            self._envs = OrderedDict()
            self._owner_pid = pid
        return self._envs

    def _resolve_shard_path(self, shard_name: str) -> Path:
        src = self.shards_dir / shard_name
        if self.mirror_root is not None:
            return _stage_shard_to_local(src, self.mirror_root / self._mirror_key)
        return src

    def _open_shard(self, shard_name: str):
        with self._env_lock():
            envs = self._ensure_env_pool()
            env = envs.get(shard_name)
            if env is not None:
                envs.move_to_end(shard_name)
                return env

            lmdb = _require_lmdb()
            shard_path = self._resolve_shard_path(shard_name)
            env = lmdb.open(
                str(shard_path),
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                subdir=True,
                max_readers=512,
            )
            envs[shard_name] = env
            while len(envs) > self._max_open_envs:
                _, evicted = envs.popitem(last=False)
                evicted.close()
            return env

    @staticmethod
    def _pop_embedded_views(features: Dict[str, Any]) -> Optional[List[str]]:
        for key in (EMBEDDED_VIEWS_KEY, *LEGACY_EMBEDDED_VIEWS_KEYS):
            if key in features:
                raw_views = features.pop(key)
                if raw_views is not None:
                    return [str(v) for v in raw_views]
        return None

    def read_sample(
        self,
        token: str,
        *,
        decode_images: bool = True,
        views: Optional[Sequence[str]] = None,
        selected_views: Optional[Sequence[str]] = None,
        include_eval: bool = False,
        image_decoder: Optional[str] = None,
        image_output: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]], Dict[str, Any]]:
        """Read one sample and return `(features, targets, eval_data, images)`.

        Never mutates `features["camera_paths"]` or `features["cameras"]`; callers inject
        `images` (dict `{view: decoded}`) into whichever schema their model expects.
        """
        shard = self._token_to_shard[token]
        decoder = self.image_decoder if image_decoder is None else str(image_decoder).lower()
        out_mode = self.image_output if image_output is None else str(image_output).lower()
        active_views = views if views is not None else (selected_views if selected_views is not None else self.views)
        wanted_views = {str(v) for v in active_views} if active_views is not None else None
        raw_images: List[Tuple[str, bytes]] = []
        eval_raw = None

        with self._env_lock():
            env = self._open_shard(shard)
            with env.begin(write=False) as txn:
                feat_raw = txn.get(f"{token}/features".encode("utf-8"))
                tgt_raw = txn.get(f"{token}/targets".encode("utf-8"))
                if feat_raw is None or tgt_raw is None:
                    raise KeyError(f"Incomplete LMDB record for token {token!r} in {shard}")
                features = pickle.loads(feat_raw)
                targets = pickle.loads(tgt_raw)

                stored_views = self._pop_embedded_views(features)
                if stored_views is not None and decode_images:
                    if wanted_views is not None:
                        selected = [view for view in stored_views if view in wanted_views]
                        if not selected and self.fallback_first_view and stored_views:
                            selected = stored_views[:1]
                    else:
                        selected = stored_views
                    for view in selected:
                        img_raw = txn.get(f"{token}/img/{view}".encode("utf-8"))
                        if img_raw is None:
                            raise KeyError(f"Missing embedded image {view!r} for token {token!r}")
                        raw_images.append((view, bytes(img_raw)))

                if include_eval:
                    raw = txn.get(f"{token}/eval".encode("utf-8"))
                    if raw is not None:
                        eval_raw = bytes(raw)

        images: Dict[str, Any] = {}
        if raw_images:
            for view, raw_b in raw_images:
                images[view] = decode_image_bytes(raw_b, decoder=decoder, output=out_mode)

        eval_data = pickle.loads(eval_raw) if eval_raw is not None else None
        return features, targets, eval_data, images

    def read_eval(self, token: str) -> Dict[str, Any]:
        if token not in self._eval_tokens:
            return {}
        shard = self._token_to_shard[token]
        with self._env_lock():
            env = self._open_shard(shard)
            with env.begin(write=False) as txn:
                raw = txn.get(f"{token}/eval".encode("utf-8"))
                return pickle.loads(raw) if raw is not None else {}

    def prefetch(
        self,
        tokens: Sequence[str],
        *,
        views: Optional[Sequence[str]] = None,
        max_workers: int = 4,
    ) -> None:
        if _LIBC is None or not tokens:
            return
        view_list = tuple(str(v) for v in (views if views is not None else (self.views or ())))

        def _advise_one(tok: str) -> None:
            shard = self._token_to_shard.get(tok)
            if shard is None:
                return
            with self._env_lock():
                env = self._open_shard(shard)
                with env.begin(write=False, buffers=True) as txn:
                    for suffix in ("features", "targets"):
                        buf = txn.get(f"{tok}/{suffix}".encode("utf-8"))
                        if buf is not None:
                            advise_will_need(buf)
                    for view in view_list:
                        buf = txn.get(f"{tok}/img/{view}".encode("utf-8"))
                        if buf is not None:
                            advise_will_need(buf)

        if max_workers <= 1 or len(tokens) <= 4:
            for tok in tokens:
                _advise_one(tok)
            return
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            list(pool.map(_advise_one, tokens))

    def __len__(self) -> int:
        return len(self.tokens)

    def __enter__(self) -> "LMDBShardReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        with self._env_lock():
            if self._envs is not None:
                for env in self._envs.values():
                    env.close()
                self._envs.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _load_gz(path: Path) -> dict:
    with gzip.open(path, "rb") as handle:
        return pickle.load(handle)


def _image_to_jpeg_bytes(source: Any, quality: int = 95) -> bytes:
    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.suffix.lower() in (".jpg", ".jpeg"):
            return p.read_bytes()
        with Image.open(p) as img:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=quality)
            return buf.getvalue()
    if isinstance(source, Image.Image):
        buf = io.BytesIO()
        source.convert("RGB").save(buf, format="JPEG", quality=quality)
        return buf.getvalue()
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    raise TypeError(f"Unsupported image payload for LMDB packing: {type(source).__name__}")


def pack_gz_cache_to_lmdb(
    src_root: Path,
    dst_root: Path,
    *,
    splits: Optional[Sequence[str]] = None,
    shard_size: int = DEFAULT_SHARD_SIZE,
    embed_images: bool = True,
    jpeg_quality: int = 95,
) -> Dict[str, int]:
    """Convert an existing `.gz` Waymo / PhysicalAI cache directory into unified `drivevla.lmdb`."""
    src = Path(src_root).expanduser().resolve()
    dst = Path(dst_root).expanduser().resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Source .gz cache root does not exist: {src}")

    if splits is None:
        discovered = [
            p.name for p in sorted(src.iterdir())
            if p.is_dir() and p.name not in ("images", "metadata")
            and any((tok / "features.gz").is_file() and (tok / "targets.gz").is_file()
                    for tok in p.iterdir() if tok.is_dir())
        ]
        split_list = discovered
    else:
        split_list = [str(s) for s in splits]
    if not split_list:
        raise ValueError(f"No .gz cache splits containing features.gz/targets.gz found under {src}")

    unseal_cache_manifest(dst)
    root_manifest = read_cache_manifest(src)
    root_sig = dict(root_manifest.get("signature", {})) if root_manifest is not None else {}
    source_name = str(root_sig.get("source") or root_sig.get("dataset") or "dataset")
    counts: Dict[str, int] = {}

    for split in split_list:
        src_split = src / split
        dst_split = dst / split
        token_dirs = sorted(
            p for p in src_split.iterdir()
            if p.is_dir() and (p / "features.gz").is_file() and (p / "targets.gz").is_file()
        )
        split_manifest = read_cache_manifest(src_split)
        split_sig = dict(split_manifest.get("signature", {})) if split_manifest is not None else dict(root_sig)
        split_sig["storage_format"] = "lmdb"
        split_sig["embed_images"] = bool(embed_images)

        with LMDBShardWriter(
            dst_split,
            source=str(split_sig.get("source") or split_sig.get("dataset") or source_name),
            split=split,
            shard_size=shard_size,
            cache_signature=split_sig,
            cache_metadata={"embed_images": bool(embed_images)},
        ) as writer:
            for tok_dir in token_dirs:
                features = _load_gz(tok_dir / "features.gz")
                targets = _load_gz(tok_dir / "targets.gz")
                eval_path = tok_dir / "eval.gz"
                eval_data = _load_gz(eval_path) if eval_path.is_file() and eval_path.stat().st_size > 0 else None
                img_bytes = None
                if embed_images and "camera_paths" in features:
                    img_bytes = {}
                    for view, img_ref in features["camera_paths"]:
                        resolved_ref = img_ref
                        if isinstance(img_ref, (str, Path)):
                            cand = Path(img_ref)
                            if not cand.is_file():
                                for base in (tok_dir, src_split, src):
                                    alt = base / cand
                                    if alt.is_file():
                                        resolved_ref = alt
                                        break
                        img_bytes[str(view)] = _image_to_jpeg_bytes(resolved_ref, quality=jpeg_quality)
                    features = dict(features)
                    features.pop("camera_paths", None)
                writer.write_sample(tok_dir.name, features, targets, eval_data=eval_data, image_bytes=img_bytes)
        counts[split] = len(token_dirs)

    root_sig["storage_format"] = "lmdb"
    root_sig["embed_images"] = bool(embed_images)
    seal_cache_manifest(dst, root_sig, metadata={"splits": counts, "shard_size": int(shard_size)})
    return counts


def pack_navsim_cache_to_lmdb(
    src_root: Path,
    dst_root: Path,
    *,
    split: str = "train",
    log_names: Optional[Sequence[str]] = None,
    feature_name: str = "internvl_feature",
    target_name: str = "trajectory_target",
    shard_size: int = DEFAULT_SHARD_SIZE,
    embed_images: bool = False,
    jpeg_quality: int = 95,
) -> int:
    """Pack a NAVSIM `<log>/<token>/{feature,target}.gz` cache into unified `drivevla.lmdb`."""
    src = Path(src_root).expanduser().resolve()
    dst_split = Path(dst_root).expanduser().resolve() / str(split)
    if not src.is_dir():
        raise FileNotFoundError(f"NAVSIM cache root does not exist: {src}")

    allowed = set(log_names) if log_names is not None else None
    src_manifest = read_cache_manifest(src)
    sig = dict(src_manifest.get("signature", {})) if src_manifest is not None else {"dataset": "navsim"}
    sig["source"] = "navsim"
    sig["storage_format"] = "lmdb"
    sig["embed_images"] = bool(embed_images)

    written = 0
    with LMDBShardWriter(
        dst_split,
        source="navsim",
        split=str(split),
        shard_size=shard_size,
        cache_signature=sig,
        cache_metadata={"embed_images": bool(embed_images), "feature_name": feature_name, "target_name": target_name},
    ) as writer:
        for log_dir in sorted(p for p in src.iterdir() if p.is_dir()):
            if allowed is not None and log_dir.name not in allowed:
                continue
            token_dirs = sorted(
                p for p in log_dir.iterdir()
                if p.is_dir() and (p / f"{feature_name}.gz").is_file() and (p / f"{target_name}.gz").is_file()
            )
            for frame_idx, tok_dir in enumerate(token_dirs):
                features = _load_gz(tok_dir / f"{feature_name}.gz")
                targets = _load_gz(tok_dir / f"{target_name}.gz")
                img_bytes = None
                if embed_images and "camera_paths" in features:
                    img_bytes = {
                        str(view): _image_to_jpeg_bytes(img_ref, quality=jpeg_quality)
                        for view, img_ref in features["camera_paths"]
                    }
                    features = dict(features)
                    features.pop("camera_paths", None)
                writer.write_sample(
                    tok_dir.name,
                    features,
                    targets,
                    image_bytes=img_bytes,
                    clip_id=log_dir.name,
                    frame_idx=frame_idx,
                )
                written += 1
    if written == 0:
        raise ValueError(f"No NAVSIM {feature_name}.gz/{target_name}.gz entries found under {src}")
    return written


def pack_nuscenes_to_lmdb(
    nuscenes_root: Path,
    dst_root: Path,
    *,
    version: str = "v1.0-mini",
    splits: Sequence[str] = ("train", "val"),
    future: int = 8,
    shard_size: int = DEFAULT_SHARD_SIZE,
    embed_images: bool = False,
    jpeg_quality: int = 95,
) -> Dict[str, int]:
    """Pack raw nuScenes keyframes into unified `drivevla.lmdb` (default `embed_images=False`, zero image copy)."""
    from drivevla.data.nuscenes import CAMERAS, NuScenesDataset

    src = Path(nuscenes_root).expanduser().resolve()
    dst = Path(dst_root).expanduser().resolve()
    unseal_cache_manifest(dst)
    counts: Dict[str, int] = {}

    for split in splits:
        ds = NuScenesDataset(str(src), version, str(split), future=future, target_builders=None)
        split_sig = {
            "source": "nuscenes",
            "dataset": "nuscenes",
            "version": str(version),
            "views": list(CAMERAS.values()),
            "horizon_s": round(float(future) * 0.5, 4),
            "storage_format": "lmdb",
            "embed_images": bool(embed_images),
        }
        with LMDBShardWriter(
            dst / str(split),
            source="nuscenes",
            split=str(split),
            shard_size=shard_size,
            cache_signature=split_sig,
            cache_metadata={"version": str(version), "embed_images": bool(embed_images)},
        ) as writer:
            for idx in range(len(ds)):
                track, frame_pos = ds.items[idx]
                tokens, _, _, stamps = ds.tracks[track]
                features, targets, token = ds[idx]
                eval_data = ds.eval_info(token)
                img_bytes = None
                if embed_images and "camera_paths" in features:
                    img_bytes = {
                        str(view): _image_to_jpeg_bytes(img_ref, quality=jpeg_quality)
                        for view, img_ref in features["camera_paths"]
                    }
                    features = dict(features)
                    features.pop("camera_paths", None)
                writer.write_sample(
                    token,
                    features,
                    targets,
                    eval_data=eval_data,
                    image_bytes=img_bytes,
                    clip_id=f"track_{track:05d}",
                    frame_idx=int(frame_pos),
                    timestamp_us=int(round(float(stamps[frame_pos]) * 1e6)),
                )
        counts[str(split)] = len(ds)

    seal_cache_manifest(
        dst,
        signature={
            "source": "nuscenes",
            "dataset": "nuscenes",
            "version": str(version),
            "views": list(CAMERAS.values()),
            "horizon_s": round(float(future) * 0.5, 4),
            "storage_format": "lmdb",
            "embed_images": bool(embed_images),
        },
        metadata={"splits": counts, "shard_size": int(shard_size)},
    )
    return counts
