"""Shared configuration and path-resolution helpers for worktree + project_root layout.

When running from a git worktree, code, config, eval JSONs/CSVs, and reports live
in `repo_root`, whereas large datasets, checkpoints, and vector indexes reside in
`project_root` (configured in `config.yaml`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml

_DATA_TOP_DIRS = ("data", "index", "index_v2", "_build")


def get_repo_root() -> Path:
    """Return the active repository/worktree root directory."""
    return Path(__file__).resolve().parent.parent


def resolve_config_path(config_path: str | Path | None = None) -> Path:
    """Resolve `config.yaml` path from explicit argument, CWD, or repo_root."""
    if config_path is None:
        return get_repo_root() / "config.yaml"
    p = Path(config_path)
    if p.is_absolute() or p.exists():
        return p
    return get_repo_root() / p


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load `config.yaml` using UTF-8 encoding."""
    cfg_p = resolve_config_path(config_path)
    with open(cfg_p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_project_root(
    cfg: Optional[Dict[str, Any]] = None,
    config_path: str | Path | None = None,
) -> Path:
    """Return `project_root` from config.yaml, falling back to `repo_root`."""
    if cfg is None:
        cfg = load_config(config_path)
    raw = cfg.get("project_root")
    if raw:
        return Path(str(raw))
    return get_repo_root()


def _is_data_namespace(rel: Path) -> bool:
    if not rel.parts:
        return False
    top = rel.parts[0]
    return top in _DATA_TOP_DIRS or top.startswith("index_v3")


def resolve_input_path(
    path_value: str | Path,
    cfg: Optional[Dict[str, Any]] = None,
    config_path: str | Path | None = None,
) -> Path:
    """Resolve an input file or directory from repo_root first, then project_root."""
    p = Path(path_value)
    if p.is_absolute():
        return p

    repo_root = get_repo_root()
    cand_repo = repo_root / p
    proj_root = get_project_root(cfg, config_path)
    cand_proj = proj_root / p

    if cand_repo.exists():
        # In a worktree, index_v2/ only holds .gitkeep + manifest.json; prefer project_root for data dirs.
        if cand_repo.is_dir() and _is_data_namespace(p) and cand_proj.exists():
            return cand_proj
        return cand_repo

    if cand_proj.exists():
        return cand_proj

    return cand_proj if _is_data_namespace(p) else cand_repo


def resolve_output_data_path(
    path_value: str | Path,
    cfg: Optional[Dict[str, Any]] = None,
    config_path: str | Path | None = None,
) -> Path:
    """Resolve output path for large data/index artifacts against `project_root`."""
    p = Path(path_value)
    if p.is_absolute():
        return p
    return get_project_root(cfg, config_path) / p


def resolve_item_image_path(
    raw_path: str | Path,
    fallback_dir: Optional[Path] = None,
    cfg: Optional[Dict[str, Any]] = None,
) -> str:
    """Resolve a catalog/index image path across CWD, repo_root, project_root, or fallback_dir."""
    p_str = str(raw_path or "")
    if not p_str:
        return ""
    p = Path(p_str)
    if p.exists():
        return str(p)
    resolved = resolve_input_path(p, cfg=cfg)
    if resolved.exists():
        return str(resolved)
    if fallback_dir is not None:
        fb = fallback_dir / p.name
        if fb.exists():
            return str(fb)
        return str(fb)
    return str(resolved)
