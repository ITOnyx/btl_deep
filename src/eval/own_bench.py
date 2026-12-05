"""
Pha 4.F — Tiện ích kiểm tra toàn vẹn, hash .sha256, đối chiếu SHA-1 và ghép vector CIR (sum)
cho bộ benchmark tự xây (bộ crawl đầu tiên dev/test và bộ crawl mới).
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from src.eval.metrics import is_item_relevant


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_eval_sha256_manifest(sha_file: Path, eval_dir: Path) -> List[Dict[str, Any]]:
    """
    Kiểm tra tệp `.sha256` (hỗ trợ cả LF và CRLF). Trả về danh sách kết quả từng tệp.
    """
    results: List[Dict[str, Any]] = []
    raw = sha_file.read_text(encoding="utf-8")
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        expected, fname = parts[0].lower(), parts[1]
        fpath = eval_dir / fname
        exists = fpath.is_file()
        actual = sha256_file(fpath) if exists else ""
        results.append({
            "manifest": sha_file.name,
            "file": fname,
            "exists": exists,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "matched": bool(exists and actual == expected),
        })
    return results


def _dist_summary(vals: Sequence[int]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.int64)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "min": int(arr.min()),
        "p25": round(float(np.percentile(arr, 25)), 1),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "mean": round(float(arr.mean()), 2),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "max": int(arr.max()),
        "zero_count": int((arr == 0).sum()),
    }


def check_t2i_integrity(
    queries: Sequence[Dict[str, Any]],
    id_map: Sequence[Dict[str, Any]],
    strict_cats: set[str],
) -> Dict[str, Any]:
    kind_counts = Counter(q.get("kind", "") for q in queries)
    diac_counts = Counter(bool(q.get("has_diacritics", False)) for q in queries)
    slot_counts = Counter()
    rel_counts: List[int] = []
    title_examples: List[str] = []

    for q in queries:
        spec = q.get("spec") or {}
        if spec.get("articleType"):
            slot_counts["has_articleType"] += 1
        if spec.get("gender"):
            slot_counts["has_gender"] += 1
        if spec.get("baseColour"):
            slot_counts["has_baseColour"] += 1
        combo = "+".join(
            k for k in ("articleType", "gender", "baseColour") if spec.get(k)
        )
        slot_counts[f"combo:{combo}"] += 1

        n_rel = sum(1 for item in id_map if is_item_relevant(spec, item, "hybrid", strict_cats))
        rel_counts.append(n_rel)
        if q.get("kind") == "title" and len(title_examples) < 5:
            title_examples.append(q.get("query", ""))

    return {
        "n_queries": len(queries),
        "kind_counts": dict(sorted(kind_counts.items())),
        "has_diacritics": {
            "accented": int(diac_counts.get(True, 0)),
            "unaccented": int(diac_counts.get(False, 0)),
        },
        "spec_distribution": dict(sorted(slot_counts.items())),
        "relevant_count_dist": _dist_summary(rel_counts),
        "all_have_at_least_one_relevant": all(c >= 1 for c in rel_counts),
        "title_query_examples": title_examples,
    }


def check_cir_integrity(
    pairs: Sequence[Dict[str, Any]],
    id_map: Sequence[Dict[str, Any]],
    strict_cats: set[str],
) -> Dict[str, Any]:
    by_id = {str(it["item_id"]): it for it in id_map}
    changed_counts = Counter(p.get("changed_attr", "") for p in pairs)
    modifiers = [str(p.get("modifier_vi", "")).strip() for p in pairs]
    mod_counts = Counter(modifiers)

    ref_missing = 0
    gt_missing = 0
    ref_in_gt = 0
    gt_attr_mismatch = 0
    stored_gt_lens: List[int] = []
    recomputed_gt_lens: List[int] = []

    for p in pairs:
        ref_id = str(p["ref_product_id"])
        if ref_id not in by_id:
            ref_missing += 1
        ta = p["target_attrs"]
        spec = {
            "articleType": [ta["articleType"]],
            "gender": ta.get("gender"),
            "baseColour": [ta["baseColour"]] if ta.get("baseColour") else [],
        }
        gt_ids = [str(x) for x in p.get("gt_product_ids", [])]
        stored_gt_lens.append(len(gt_ids))
        if ref_id in gt_ids:
            ref_in_gt += 1
        for gid in gt_ids:
            item = by_id.get(gid)
            if item is None:
                gt_missing += 1
            elif not is_item_relevant(spec, item, "hybrid", strict_cats):
                gt_attr_mismatch += 1

        recomp = sum(
            1
            for item in id_map
            if str(item["item_id"]) != ref_id and is_item_relevant(spec, item, "hybrid", strict_cats)
        )
        recomputed_gt_lens.append(recomp)

    n_unique_mod = len(mod_counts)
    n_dup_mod = len(pairs) - n_unique_mod
    top_mods = [{"modifier_vi": m, "count": c} for m, c in mod_counts.most_common(8)]

    return {
        "n_pairs": len(pairs),
        "changed_attr_counts": dict(sorted(changed_counts.items())),
        "unique_modifiers": n_unique_mod,
        "duplicate_modifiers": n_dup_mod,
        "top_modifiers": top_mods,
        "stored_gt_dist": _dist_summary(stored_gt_lens),
        "recomputed_gt_dist": _dist_summary(recomputed_gt_lens),
        "integrity": {
            "ref_missing_in_gallery": ref_missing,
            "gt_missing_in_gallery": gt_missing,
            "ref_in_gt_count": ref_in_gt,
            "gt_attr_mismatch_count": gt_attr_mismatch,
            "zero_stored_gt_count": int(sum(1 for x in stored_gt_lens if x == 0)),
            "zero_recomputed_gt_count": int(sum(1 for x in recomputed_gt_lens if x == 0)),
            "all_ok": (
                ref_missing == 0
                and gt_missing == 0
                and ref_in_gt == 0
                and gt_attr_mismatch == 0
                and all(x >= 1 for x in stored_gt_lens)
                and all(x >= 1 for x in recomputed_gt_lens)
            ),
        },
    }


def compose_sum_l2(ref_vecs: np.ndarray, mod_vecs: np.ndarray) -> np.ndarray:
    """Ghép CIR kiểu cộng chuẩn hóa L2 (cùng công thức sum đã dùng trên FashionIQ ở Pha 4)."""
    ref = np.asarray(ref_vecs, dtype=np.float32)
    mod = np.asarray(mod_vecs, dtype=np.float32)
    comb = ref + mod
    norms = np.linalg.norm(comb, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (comb / norms).astype(np.float32)


NGT_BUCKETS: Tuple[str, ...] = ("1-5", "6-20", "21-100", ">100")


def assign_ngt_bucket(g: int) -> str:
    """Phân nhóm cố định theo số ảnh đúng g mỗi truy vấn/cặp: 1-5, 6-20, 21-100, >100."""
    if g <= 0:
        raise ValueError(f"Số ảnh đúng g phải >= 1, nhận {g}")
    if g <= 5:
        return "1-5"
    if g <= 20:
        return "6-20"
    if g <= 100:
        return "21-100"
    return ">100"


def random_recall_at_k(n_gallery: int, n_rel: int, k: int = 10) -> float:
    """
    R@K kỳ vọng khi xếp hạng ngẫu nhiên (không hoàn lại):
      E[R@K_rand] = 1 - C(N - g, K) / C(N, K)
    với N = cỡ gallery ứng viên hiệu dụng, g = số ảnh đúng.
    """
    if n_gallery <= 0 or k <= 0:
        raise ValueError(f"n_gallery và k phải > 0, nhận N={n_gallery}, k={k}")
    if n_rel <= 0:
        return 0.0
    if n_rel >= n_gallery or (n_gallery - n_rel) < k:
        return 1.0
    if k >= n_gallery:
        return 1.0
    return float(1.0 - (math.comb(n_gallery - n_rel, k) / math.comb(n_gallery, k)))
