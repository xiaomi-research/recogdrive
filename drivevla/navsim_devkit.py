"""Locate and activate the vendored (or explicitly configured) NAVSIM 1.1 / 2.0 devkit."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NAVSIM_TREE = "1.1"
DEVKITS = ("navsim1.1", "navsim2.0")


def _validate_tree(tree: str) -> str:
    cleaned = str(tree).strip()
    if f"navsim{cleaned}" not in DEVKITS:
        raise ValueError(f"NAVSIM_TREE must be '1.1' or '2.0', got {tree!r}")
    return cleaned


def _prepend_sys_path(root: Path) -> None:
    text = str(root)
    if text in sys.path:
        sys.path.remove(text)
    sys.path.insert(0, text)


def _imported_devkit_root() -> Optional[Path]:
    mod = sys.modules.get("navsim")
    if mod is None:
        return None
    mod_file = getattr(mod, "__file__", None)
    if not mod_file:
        raise ValueError(f"cannot determine devkit root for imported navsim module {mod!r}")
    return Path(mod_file).resolve().parents[1]


def resolve_navsim_tree(navsim_tree: Optional[str] = None) -> str:
    """Resolve explicit or environment NAVSIM tree version ('1.1' or '2.0')."""
    selected = navsim_tree if navsim_tree is not None else os.environ.get("NAVSIM_TREE")
    return _validate_tree(selected or DEFAULT_NAVSIM_TREE)


def default_devkit_root(tree: Optional[str] = None) -> Path:
    """Return the in-repo vendored devkit root (`<repo>/navsim1.1` or `<repo>/navsim2.0`)."""
    return REPO_ROOT / f"navsim{resolve_navsim_tree(tree)}"


def ensure_navsim_on_path(tree: Optional[str] = None) -> Optional[Path]:
    """Ensure the requested NAVSIM devkit is discoverable on ``sys.path`` without forcing an import.

    Precedence:
      1. Explicit ``NAVSIM_DEVKIT_ROOT`` (validated against ``DEVKITS`` and ``NAVSIM_TREE``).
      2. Already-imported ``navsim`` module in ``sys.modules`` (validated against ``DEVKITS`` and ``NAVSIM_TREE``).
      3. Explicit ``tree`` / ``NAVSIM_TREE`` (``1.1`` or ``2.0``) -> vendored ``<repo>/navsim{tree}`` when present.
      4. Existing ``navsim`` already on ``sys.path`` (e.g. ``PYTHONPATH`` or editable install).
      5. Vendored default ``<repo>/navsim1.1`` when present.
    """
    env_tree = (tree or None) if tree is not None else (os.environ.get("NAVSIM_TREE") or None)
    if env_tree is not None:
        env_tree = _validate_tree(env_tree)

    env_root = os.environ.get("NAVSIM_DEVKIT_ROOT") or None
    if env_root is not None:
        candidate = Path(env_root).expanduser().resolve()
        if candidate.name not in DEVKITS:
            raise ValueError(f"cannot pick a NAVSIM scoring entry for devkit {candidate}")
        if env_tree and candidate.name != f"navsim{env_tree}":
            raise ValueError(f"NAVSIM_TREE={env_tree} disagrees with NAVSIM_DEVKIT_ROOT={candidate}")
        if not (candidate / "navsim").is_dir():
            raise FileNotFoundError(f"NAVSIM devkit package directory not found: {candidate / 'navsim'}")
        imported = _imported_devkit_root()
        if imported is not None:
            if imported != candidate:
                raise ValueError(f"NAVSIM_DEVKIT_ROOT={candidate} disagrees with imported devkit {imported}")
            return imported
        _prepend_sys_path(candidate)
        return candidate

    imported = _imported_devkit_root()
    if imported is not None:
        if imported.name not in DEVKITS:
            raise ValueError(f"cannot pick a NAVSIM scoring entry for devkit {imported}")
        if env_tree and imported.name != f"navsim{env_tree}":
            raise ValueError(f"NAVSIM_TREE={env_tree} disagrees with imported devkit {imported}")
        return imported

    if env_tree is not None:
        vendored = REPO_ROOT / f"navsim{env_tree}"
        if (vendored / "navsim").is_dir():
            _prepend_sys_path(vendored)
            return vendored
        spec = importlib.util.find_spec("navsim")
        if spec is not None and spec.origin:
            found = Path(spec.origin).resolve().parents[1]
            if found.name != f"navsim{env_tree}":
                raise ValueError(f"NAVSIM_TREE={env_tree} disagrees with available devkit {found}")
            return found
        return None

    spec = importlib.util.find_spec("navsim")
    if spec is not None and spec.origin:
        found = Path(spec.origin).resolve().parents[1]
        if found.name in DEVKITS:
            return found

    vendored = REPO_ROOT / f"navsim{DEFAULT_NAVSIM_TREE}"
    if (vendored / "navsim").is_dir():
        _prepend_sys_path(vendored)
        return vendored
    return None


def devkit_root() -> Path:
    """Resolve and validate the active NAVSIM devkit root (auto-selecting the vendored tree when unset)."""
    if "navsim" not in sys.modules:
        ensure_navsim_on_path()
    import navsim

    root = Path(navsim.__file__).resolve().parents[1]
    if root.name not in DEVKITS:
        raise ValueError(f"cannot pick a NAVSIM scoring entry for devkit {root}")
    tree = os.environ.get("NAVSIM_TREE") or None
    if tree:
        tree = _validate_tree(tree)
        if root.name != f"navsim{tree}":
            raise ValueError(f"NAVSIM_TREE={tree} disagrees with imported devkit {root}")
    env_root = os.environ.get("NAVSIM_DEVKIT_ROOT") or None
    if env_root:
        expected = Path(env_root).expanduser().resolve()
        if root != expected:
            raise ValueError(f"NAVSIM_DEVKIT_ROOT={expected} disagrees with imported devkit {root}")
    return root


def resolve_hydra_config_dir(navsim_tree: Optional[str] = None, kind: str = "training") -> Path:
    """Locate the NAVSIM Hydra config directory using the unified devkit resolution order."""
    active_root = ensure_navsim_on_path(navsim_tree)
    if active_root is not None:
        candidate = active_root / "navsim" / "planning" / "script" / "config" / kind
        if candidate.is_dir():
            return candidate
    fallback = default_devkit_root(navsim_tree) / "navsim" / "planning" / "script" / "config" / kind
    if fallback.is_dir():
        return fallback
    raise FileNotFoundError(
        f"Cannot locate Hydra config directory for navsim_tree={navsim_tree!r}, kind={kind!r}; tried {fallback}"
    )
