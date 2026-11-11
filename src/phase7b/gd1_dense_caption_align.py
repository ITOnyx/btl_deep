"""Phase 7b GĐ1a — Reconcile dense_captions_catalog.json keys with candidates_v3 eval_ext_eligible.

Reads config.yaml (`project_root` and `paths.*`) without modifying `candidates_v3.parquet`
or `catalog.parquet`. Outputs `eval/phase7/eval_ext_dense_captions.csv` with the
`dense_caption_key` column for all `eval_ext_eligible` items (94 fashion + 1,468 shopping100k).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from src.path_utils import get_project_root, get_repo_root, load_config, resolve_input_path


def _ensure_utf8_stdio() -> None:
    import sys

    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def build_uid_to_dense_caption_keys(
    dc: Dict[str, str],
    pm_old: List[Dict[str, Any]],
    df_all: pd.DataFrame,
) -> Tuple[Dict[str, List[Tuple[str, str]]], List[str]]:
    """Map every resolvable dense_captions_catalog.json key to merged_dataset `uid`.

    Returns:
        uid_to_matches: mapping uid -> list of `(dc_key, match_method)` sorted by priority
                        (exact full slug > stem+gender > unique stem).
        unresolved_in_source: list of shop100k/fashion keys that could not be matched.
    """
    sh_df = df_all[df_all["source"] == "shopping100k"]
    sh_by_full = set(sh_df["uid"].astype(str).tolist())
    sh_by_stem_gender: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    sh_by_stem: Dict[str, List[str]] = defaultdict(list)

    for uid, orig_id in zip(sh_df["uid"].astype(str), sh_df["orig_id"].astype(str)):
        parts = Path(orig_id).with_suffix("").parts
        stem = parts[-1].lower()
        g_folder = parts[0].lower() if parts else ""
        sh_by_stem_gender[(stem, g_folder)].append(uid)
        sh_by_stem[stem].append(uid)

    pm_by_pid = {str(x["product_id"]): x for x in pm_old}
    uid_to_matches: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    unresolved: List[str] = []

    for pid in dc.keys():
        pid_s = str(pid)
        if pid_s.isdigit():
            uid_to_matches[f"fashion_{pid_s}"].append((pid_s, "fashion_digit"))
            continue
        if pid_s.startswith("myntra_"):
            uid_to_matches[f"fashion_{pid_s[len('myntra_'):]}"].append((pid_s, "fashion_myntra"))
            continue
        if pid_s.startswith("tiki_") or pid_s.startswith("shopee_"):
            continue
        if pid_s.startswith("shop100k_"):
            slug = pid_s[len("shop100k_"):].lower()
            cand = f"shopping100k_{slug}"
            if cand in sh_by_full:
                uid_to_matches[cand].append((pid_s, "shop100k_exact_full_slug"))
                continue
            attrs = (pm_by_pid.get(pid_s) or {}).get("attributes") or {}
            g_raw = str(attrs.get("gender", "")).lower()
            g_folder = (
                "female"
                if ("nữ" in g_raw or "female" in g_raw or "women" in g_raw)
                else ("male" if ("nam" in g_raw or "male" in g_raw or "men" in g_raw) else "")
            )
            cands = sh_by_stem_gender.get((slug, g_folder), [])
            if len(cands) == 1:
                uid_to_matches[cands[0]].append((pid_s, "shop100k_stem_gender"))
                continue
            cands2 = sh_by_stem.get(slug, [])
            if len(cands2) == 1:
                uid_to_matches[cands2[0]].append((pid_s, "shop100k_stem_unique"))
                continue
            unresolved.append(pid_s)
        else:
            unresolved.append(pid_s)

    priority = {
        "fashion_digit": 0,
        "fashion_myntra": 1,
        "shop100k_exact_full_slug": 0,
        "shop100k_stem_gender": 1,
        "shop100k_stem_unique": 2,
    }
    for uid in list(uid_to_matches.keys()):
        uid_to_matches[uid].sort(key=lambda pair: (priority.get(pair[1], 99), pair[0]))

    return dict(uid_to_matches), unresolved


def run_align(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Run dense caption alignment and write `eval/phase7/eval_ext_dense_captions.csv`."""
    _ensure_utf8_stdio()
    cfg = load_config(config_path)
    repo_root = get_repo_root()
    project_root = get_project_root(cfg, config_path)
    paths_cfg = cfg.get("paths", {}) or {}

    ckpt_dir = resolve_input_path(paths_cfg["checkpoint_dir"], cfg=cfg)
    candidates_path = resolve_input_path("data/catalog/candidates_v3.parquet", cfg=cfg)
    merged_raw = Path(paths_cfg.get("merged_dataset", "_build/Hoc_sau_ver4/data/merged_dataset"))
    merged_dir = merged_raw if merged_raw.is_absolute() else (project_root / merged_raw)
    eval_dir = repo_root / paths_cfg.get("eval_dir", "eval")
    out_csv = eval_dir / "phase7" / "eval_ext_dense_captions.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    df_v3 = pd.read_parquet(candidates_path)
    df_all = pd.read_parquet(merged_dir / "annotations" / "all.parquet")
    splits = json.loads((merged_dir / "annotations" / "splits.json").read_text(encoding="utf-8"))
    dc = json.loads((ckpt_dir / "dense_captions_catalog.json").read_text(encoding="utf-8"))
    pm_old_path = ckpt_dir / "product_metadata_old.json"
    pm_old = json.loads(pm_old_path.read_text(encoding="utf-8")) if pm_old_path.exists() else []

    uid_to_matches, unresolved = build_uid_to_dense_caption_keys(dc, pm_old, df_all)
    legacy_uids = set(str(x) for x in splits.get("legacy_test_uids", []))

    ext_df = df_v3[df_v3["eval_ext_eligible"] == True].copy().reset_index(drop=True)
    rows: List[Dict[str, Any]] = []
    for r in ext_df.itertuples(index=False):
        uid = str(r.item_id)
        matches = uid_to_matches.get(uid, [])
        primary_key = matches[0][0] if matches else ""
        method = matches[0][1] if matches else "unmatched"
        alt_keys = "|".join(k for k, _ in matches[1:]) if len(matches) > 1 else ""
        caption_txt = str(dc.get(primary_key, "")) if primary_key else ""
        rows.append({
            "item_id": uid,
            "orig_id": str(r.orig_id),
            "source": str(r.source),
            "articleType": str(r.articleType),
            "gender": str(r.gender),
            "baseColour": str(r.baseColour),
            "serving_eligible": bool(r.serving_eligible),
            "eval_ext_eligible": bool(r.eval_ext_eligible),
            "seen_in_train": str(r.seen_in_train),
            "in_legacy_test_uids": uid in legacy_uids,
            "dense_caption_key": primary_key,
            "dense_caption_match_method": method,
            "dense_caption_alt_keys": alt_keys,
            "dense_caption": caption_txt,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False, encoding="utf-8")

    fashion_df = out_df[out_df["source"] == "fashion"]
    s100k_df = out_df[out_df["source"] == "shopping100k"]
    summary = {
        "total_ext": int(len(out_df)),
        "fashion_total": int(len(fashion_df)),
        "fashion_matched": int((fashion_df["dense_caption_key"] != "").sum()),
        "shopping100k_total": int(len(s100k_df)),
        "shopping100k_matched": int((s100k_df["dense_caption_key"] != "").sum()),
        "shopping100k_dual_key_count": int((s100k_df["dense_caption_alt_keys"] != "").sum()),
        "in_legacy_test_uids_count": int(out_df["in_legacy_test_uids"].sum()),
        "unresolved_dc_keys": len(unresolved),
        "method_counts": out_df["dense_caption_match_method"].value_counts().to_dict(),
        "output_csv": str(out_csv),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7b GD1a dense caption key alignment")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    run_align(config_path=args.config)


if __name__ == "__main__":
    main()
