"""Tests for PhysicalAI-AV / NuRec / AlpaSim anti-leakage clip filtering."""

import json
from pathlib import Path

import yaml

from drivevla.data.anti_leakage import (
    extract_nurec_clip_ids,
    load_clip_ids_from_file,
    resolve_excluded_clips,
)

UUID_A = "00040136-e651-4abd-991d-0655ccda9430"
UUID_B = "11111111-aaaa-4bbb-8ccc-000000000002"
UUID_C = "22222222-BBBB-4CCC-8DDD-000000000003"


def test_load_clip_ids_from_multiple_file_formats(tmp_path: Path):
    txt = tmp_path / "exclude.txt"
    txt.write_text(f"# NuRec val clips\n{UUID_A}\n  {UUID_B}  # inline comment\n\n", encoding="utf-8")
    assert load_clip_ids_from_file(txt) == {UUID_A, UUID_B}

    js = tmp_path / "exclude.json"
    js.write_text(json.dumps({"excluded_clips": [UUID_A]}), encoding="utf-8")
    assert load_clip_ids_from_file(js) == {UUID_A}

    ym = tmp_path / "exclude.yaml"
    ym.write_text(yaml.safe_dump({"clip_ids": [UUID_B]}), encoding="utf-8")
    assert load_clip_ids_from_file(ym) == {UUID_B}

    csv_file = tmp_path / "exclude.csv"
    csv_file.write_text(f"clip_id,split\n{UUID_A},val\n{UUID_B},train\n", encoding="utf-8")
    assert load_clip_ids_from_file(csv_file) == {UUID_A, UUID_B}


def test_extract_nurec_clip_ids_from_123d_and_flat_layouts(tmp_path: Path):
    # 123D NuRec layout
    nurec_123d = tmp_path / "nurec_123d"
    (nurec_123d / "123D" / "logs" / "nurec_val" / UUID_A).mkdir(parents=True)
    (nurec_123d / "123D" / "logs" / "nurec_train" / UUID_B).mkdir(parents=True)
    found = extract_nurec_clip_ids(nurec_123d)
    assert UUID_A in found and UUID_B in found

    # Subset split scan
    val_only = extract_nurec_clip_ids(nurec_123d, splits=["nurec_val"])
    assert UUID_A in val_only and UUID_B not in val_only

    # Flat NuRec USDZ / parquet layout
    flat = tmp_path / "nurec_flat"
    flat.mkdir()
    (flat / f"{UUID_C}.usdz").write_bytes(b"usdz")
    assert UUID_C.lower() in extract_nurec_clip_ids(flat)


def test_resolve_excluded_clips_combines_sources_case_insensitively(tmp_path: Path):
    txt = tmp_path / "blk.txt"
    txt.write_text(f"{UUID_A}\n", encoding="utf-8")
    nurec = tmp_path / "nurec"
    (nurec / "nurec_curated_val" / UUID_C).mkdir(parents=True)

    excluded, sources = resolve_excluded_clips(
        exclude_clips=[UUID_B],
        exclude_clips_file=txt,
        nurec_root=nurec,
    )
    assert UUID_A in excluded
    assert UUID_B in excluded
    assert UUID_C.lower() in excluded
    assert len(sources) == 3
