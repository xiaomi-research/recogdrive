"""Legacy thin compatibility shim for atomic `.gz` writes and cache manifest helpers.

New code should import manifest helpers from `drivevla.data.cache_manifest` directly.
"""

from __future__ import annotations

import gzip
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile

from drivevla.data.cache_manifest import (
    CACHE_MANIFEST_NAME,
    CacheSignatureError,
    MANIFEST_FILENAME,
    build_cache_signature,
    check_cache_manifest,
    read_cache_manifest,
    seal_cache_manifest,
    unseal_cache_manifest,
    verify_cache_signature,
    write_cache_manifest,
)

__all__ = [
    "CACHE_MANIFEST_NAME",
    "CacheSignatureError",
    "MANIFEST_FILENAME",
    "build_cache_signature",
    "check_cache_manifest",
    "dump_feature_target_to_pickle",
    "read_cache_manifest",
    "seal_cache_manifest",
    "unseal_cache_manifest",
    "verify_cache_signature",
    "write_cache_manifest",
]


def dump_feature_target_to_pickle(path: Path, data_dict: dict) -> None:
    path = Path(path)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as temporary:
            temporary_path = Path(temporary.name)
            with gzip.GzipFile(filename="", mode="wb", fileobj=temporary, compresslevel=1) as archive:
                pickle.dump(data_dict, archive)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
