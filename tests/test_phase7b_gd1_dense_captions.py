"""Unit tests verifying Phase 7b GĐ1 errata fixes (dense captions alignment & BAO_CAO_PHA7A.md)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.path_utils import load_config, resolve_input_path


def test_eval_ext_dense_captions_table():
    csv_path = ROOT_DIR / "eval" / "phase7" / "eval_ext_dense_captions.csv"
    assert csv_path.exists(), f"Missing {csv_path}"

    df = pd.read_csv(csv_path, encoding="utf-8")
    assert len(df) == 1562, f"Expected 1,562 rows, got {len(df)}"
    assert (df["source"] == "fashion").sum() == 94
    assert (df["source"] == "shopping100k").sum() == 1468
    assert df["dense_caption_key"].notna().all()
    assert (df["dense_caption_key"].astype(str).str.strip() != "").all()
    assert df["dense_caption"].notna().all()
    assert (df["dense_caption"].astype(str).str.strip() != "").all()
    assert df["item_id"].is_unique
    assert bool(df["in_legacy_test_uids"].all())

    cfg = load_config("config.yaml")
    dc_path = resolve_input_path(
        Path(cfg["paths"]["checkpoint_dir"]) / "dense_captions_catalog.json",
        cfg=cfg,
    )
    if dc_path.exists():
        dc = json.loads(dc_path.read_text(encoding="utf-8"))
        for k, cap in zip(df["dense_caption_key"], df["dense_caption"]):
            assert k in dc, f"Key {k} missing from dense_captions_catalog.json"
            assert dc[k] == cap


def test_bao_cao_pha7a_section4_and_7c_consistency():
    rep_path = ROOT_DIR / "reports" / "phase7" / "BAO_CAO_PHA7A.md"
    assert rep_path.exists()
    text = rep_path.read_text(encoding="utf-8")
    assert "10,777" in text
    assert "13,200" in text
    assert "3,987" in text
    assert "10,602" not in text
    assert "10,956" not in text
    assert "có ID trong `dense_captions_catalog.json`: **0**" not in text
    assert "khớp khóa trong `dense_captions_catalog.json`: **1,468**" in text
