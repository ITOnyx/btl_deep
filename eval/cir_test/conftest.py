"""Pytest fixtures for eval/cir_test/."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.path_utils import load_config, resolve_input_path


@pytest.fixture(scope="session")
def service():
    """Provide a real SearchService instance, or skip clearly if engine assets are missing."""
    cfg = load_config("config.yaml")
    paths_cfg = cfg.get("paths", {}) or {}
    ckpt_dir = resolve_input_path(paths_cfg.get("checkpoint_dir", "data/checkpoints_siglip-vit"), cfg=cfg)
    catalog_p = resolve_input_path(paths_cfg.get("catalog", "data/catalog/catalog.parquet"), cfg=cfg)
    index_dir = resolve_input_path("index_v2", cfg=cfg)

    required = [
        ckpt_dir / "best_model.pt",
        ckpt_dir / "vit_zero_train_stats.npz",
        catalog_p,
        index_dir / "image_embeddings_v2.npy",
        index_dir / "text_embeddings_v2.npy",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        pytest.skip(f"Cần engine thật (thiếu dữ liệu/checkpoint/index_v2): {', '.join(missing)}")

    from app.engine import SearchService

    return SearchService("config.yaml")
