"""Tests for atomic cache manifest unsealing, sealing, and signature validation."""

from pathlib import Path

from drivevla.cache_io import (
    CACHE_MANIFEST_NAME,
    read_cache_manifest,
    seal_cache_manifest,
    unseal_cache_manifest,
    verify_cache_signature,
)


def test_seal_unseal_and_legacy_fallback(tmp_path: Path):
    cache_root = tmp_path / "cache"
    cache_root.mkdir()

    # Legacy pre-manifest cache: warns by default, errors only when require_manifest=True.
    errors, warnings = verify_cache_signature(cache_root, {"dataset": "navsim"}, require_manifest=False)
    assert errors == []
    assert len(warnings) == 1

    errors, warnings = verify_cache_signature(cache_root, {"dataset": "navsim"}, require_manifest=True)
    assert len(errors) == 1
    assert CACHE_MANIFEST_NAME in errors[0]

    # Seal atomically and verify exact signature + metadata.
    manifest_path = seal_cache_manifest(
        cache_root,
        signature={
            "dataset": "navsim",
            "cache_hidden_state": False,
            "cam_type": "multi",
            "views": ["front", "front_left", "front_right"],
            "horizon_s": 5.0,
        },
        metadata={"num_samples": 42},
    )
    assert manifest_path.is_file()
    loaded = read_cache_manifest(cache_root)
    assert loaded["schema_version"] == 1
    assert loaded["metadata"]["num_samples"] == 42

    # Superset views and shorter requested horizon are accepted cleanly.
    errors, warnings = verify_cache_signature(
        cache_root,
        {"dataset": "navsim", "cache_hidden_state": False, "views": ["front"], "horizon_s": 4.0},
        require_manifest=True,
    )
    assert errors == [] and warnings == []

    # Unsealing removes manifest so interrupted builds are refused under require_manifest=True.
    unseal_cache_manifest(cache_root)
    assert read_cache_manifest(cache_root) is None
    errors, _ = verify_cache_signature(cache_root, {"dataset": "navsim"}, require_manifest=True)
    assert len(errors) == 1


def test_verify_cache_signature_reports_exact_field_diffs(tmp_path: Path):
    cache_root = tmp_path / "cache"
    seal_cache_manifest(
        cache_root,
        signature={
            "dataset": "navsim",
            "cache_hidden_state": True,
            "views": ["front"],
            "vlm_type": "internvl",
            "horizon_s": 4.0,
        },
    )
    errors, warnings = verify_cache_signature(
        cache_root,
        {
            "dataset": "navsim",
            "cache_hidden_state": False,
            "views": ["front", "front_left"],
            "vlm_type": "qwen",
            "horizon_s": 5.0,
        },
        require_manifest=True,
    )
    assert warnings == []
    joined = "\n".join(errors)
    assert "cache_hidden_state" in joined
    assert "views" in joined and "front_left" in joined
    assert "vlm_type" in joined
    assert "horizon_s" in joined


def test_legacy_manifest_yaml_and_flat_json_compat(tmp_path: Path):
    import json
    import yaml
    from drivevla.data.cache_manifest import CacheSignatureError, check_cache_manifest

    # 1. Legacy manifest.yaml fallback
    legacy_yaml_dir = tmp_path / "legacy_yaml"
    legacy_yaml_dir.mkdir()
    (legacy_yaml_dir / "manifest.yaml").write_text(
        yaml.safe_dump({"schema_version": 1, "signature": {"dataset": "waymoe2e", "views": ["front", "left"], "horizon_s": 5.0}}),
        encoding="utf-8",
    )
    loaded_yaml = check_cache_manifest(
        legacy_yaml_dir,
        {"source": "waymoe2e", "cameras": ["front"], "horizon_s": 4.0},
        require_manifest=True,
    )
    assert loaded_yaml is not None and loaded_yaml["signature"]["dataset"] == "waymoe2e"

    # 2. Legacy flat cache_manifest.json fallback (pre-unification UniDriveVLA format)
    legacy_flat_dir = tmp_path / "legacy_flat"
    legacy_flat_dir.mkdir()
    (legacy_flat_dir / "cache_manifest.json").write_text(
        json.dumps({"manifest_schema_version": 1, "source": "physicalai", "horizon": 10, "cameras": ["front", "left"]}),
        encoding="utf-8",
    )
    loaded_flat = check_cache_manifest(
        legacy_flat_dir,
        {"dataset": "physicalai", "views": ["front"], "horizon": 6},
        require_manifest=True,
    )
    assert loaded_flat is not None and loaded_flat["signature"]["source"] == "physicalai"

    # 3. Mismatch raises CacheSignatureError
    try:
        check_cache_manifest(legacy_flat_dir, {"source": "navsim"}, require_manifest=True)
        raise AssertionError("Expected CacheSignatureError")
    except CacheSignatureError as exc:
        assert "navsim" in str(exc)
