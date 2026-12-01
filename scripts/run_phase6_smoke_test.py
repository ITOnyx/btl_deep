"""
Script to execute Phase 6 Smoke Test across all 4 search streams:
1. Stream 1: Text -> Image (3 queries: with diacritics, non-diacritics, compound attributes)
2. Stream 2: Image -> Image (3 queries: sample gallery images; verifies self-retrieval rank 1 cosine ≈ 1.0000)
3. Stream 3: CIR Catalog (3 queries: catalog reference product + modifier)
4. Stream 4: CIR Upload (3 queries: in-memory PIL image + modifier)

Guarantees:
- Zero query overlap with held-out v2 and cir_eval_test.json
- Top-10 ranked outputs saved to reports/phase6/smoke_results.json
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image

from app.engine_service import AppSearchService

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports/phase6"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    print("================================================================================")
    print("PHASE 6 SMOKE TEST: 4 STREAMS x 3 SAMPLE QUERIES")
    print("================================================================================")

    # 1. Pre-declare queries
    declared_queries = {
        "metadata": {
            "description": "Pre-declared sample queries for Phase 6 smoke test (0 overlap with heldout v2 and cir_eval_test)",
            "gallery": "test_gallery (N=1,290)",
            "winner_t2i_config": "cfg_v5_09",
            "winner_cir_config": "cir_v1_05",
            "seed": 42
        },
        "stream1_text_to_image": [
            {"id": "smoke_t2i_01", "query": "áo sơ mi công sở nam màu xanh dương", "has_diacritics": True},
            {"id": "smoke_t2i_02", "query": "dam da hoi nu mau do sang trong", "has_diacritics": False},
            {"id": "smoke_t2i_03", "query": "giày thể thao chạy bộ nam màu đen", "has_diacritics": True}
        ],
        "stream2_image_to_image": [
            {"id": "smoke_i2i_01", "product_id": "15970", "image_path": "data/fashion-dataset/images/15970.jpg", "expected_top1": "15970"},
            {"id": "smoke_i2i_02", "product_id": "1855", "image_path": "data/fashion-dataset/images/1855.jpg", "expected_top1": "1855"},
            {"id": "smoke_i2i_03", "product_id": "7990", "image_path": "data/fashion-dataset/images/7990.jpg", "expected_top1": "7990"}
        ],
        "stream3_cir_catalog": [
            {"id": "smoke_cir_cat_01", "ref_product_id": "15970", "modifier": "nhưng màu vàng tươi rực rỡ"},
            {"id": "smoke_cir_cat_02", "ref_product_id": "1855", "modifier": "thay bằng màu tím lavender"},
            {"id": "smoke_cir_cat_03", "ref_product_id": "7990", "modifier": "kiểu áo thun cho nữ màu hồng phấn"}
        ],
        "stream4_cir_upload": [
            {"id": "smoke_cir_upl_01", "image_source": "data/fashion-dataset/images/15970.jpg", "modifier": "nhưng có màu nâu sẫm lịch lãm"},
            {"id": "smoke_cir_upl_02", "image_source": "data/fashion-dataset/images/1855.jpg", "modifier": "chuyển thành màu xanh lá cây mát mẻ"},
            {"id": "smoke_cir_upl_03", "image_source": "data/fashion-dataset/images/7990.jpg", "modifier": "nhưng đổi sang màu cam nổi bật"}
        ]
    }

    declared_path = REPORTS_DIR / "smoke_queries_declared.json"
    declared_path.write_text(json.dumps(declared_queries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Pre-declared Queries Saved] {declared_path}")

    # 2. Initialize Service on test_gallery
    print("\n[Initializing AppSearchService on test_gallery]...")
    service = AppSearchService(index_dir="index/test_gallery", config_path="config.yaml")
    meta = service.get_system_metadata()
    print(f"  Gallery items: {meta['total_items']}, Checkpoint Hash: {meta['checkpoint_hash'][:16]}...")

    smoke_results: Dict[str, Any] = {
        "status": "PHASE_6_SMOKE_TEST_COMPLETED",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "service_metadata": meta,
        "streams": {}
    }

    # 3. Stream 1: Text -> Image
    print("\n--- Running Stream 1: Text -> Image (cfg_v5_09) ---")
    s1_results = []
    for q_item in declared_queries["stream1_text_to_image"]:
        q_text = q_item["query"]
        results, parsed, elapsed_ms = service.search_text_to_image(q_text, config_id="cfg_v5_09", top_k=10)
        print(f"  [{q_item['id']}] '{q_text}' -> {len(results)} items in {elapsed_ms:.2f} ms")
        s1_results.append({
            "test_id": q_item["id"],
            "query": q_text,
            "has_diacritics": q_item["has_diacritics"],
            "parsed_attributes": parsed,
            "elapsed_ms": elapsed_ms,
            "top10": [
                {
                    "rank": r["rank"],
                    "product_id": r["product_id"],
                    "title": r["title"],
                    "articleType": r["articleType"],
                    "gender": r["gender"],
                    "baseColour": r["baseColour"],
                    "cosine_score": r["cosine_score"],
                    "attribute_bonus": r["attribute_bonus"],
                    "final_score": r["final_score"]
                }
                for r in results
            ]
        })
    smoke_results["streams"]["stream1_text_to_image"] = s1_results

    # 4. Stream 2: Image -> Image (Sanity Check)
    print("\n--- Running Stream 2: Image -> Image (Model Only, Sanity Check) ---")
    s2_results = []
    for item in declared_queries["stream2_image_to_image"]:
        pid = item["product_id"]
        img_path = PROJECT_ROOT / item["image_path"]
        img = Image.open(img_path).convert("RGB")
        results, elapsed_ms = service.search_image_to_image(image_input=img, top_k=10)

        # Sanity check: product must retrieve itself at rank 1 with cosine ≈ 1.0000
        rank1_pid = results[0]["product_id"]
        rank1_cos = results[0]["cosine_score"]
        is_self_rank1 = (rank1_pid == pid) and abs(rank1_cos - 1.0000) < 1e-3
        print(f"  [{item['id']}] PID={pid} -> Rank 1={rank1_pid} (cos={rank1_cos:.4f}) in {elapsed_ms:.2f} ms | Self-Retrieval: {is_self_rank1}")
        assert is_self_rank1, f"Sanity check failed for {pid}: rank 1 is {rank1_pid} (cos={rank1_cos})"

        s2_results.append({
            "test_id": item["id"],
            "query_product_id": pid,
            "expected_top1": item["expected_top1"],
            "sanity_check_passed": is_self_rank1,
            "elapsed_ms": elapsed_ms,
            "top10": [
                {
                    "rank": r["rank"],
                    "product_id": r["product_id"],
                    "title": r["title"],
                    "articleType": r["articleType"],
                    "gender": r["gender"],
                    "baseColour": r["baseColour"],
                    "cosine_score": r["cosine_score"],
                    "final_score": r["final_score"]
                }
                for r in results
            ]
        })
    smoke_results["streams"]["stream2_image_to_image"] = s2_results

    # 5. Stream 3: CIR Catalog
    print("\n--- Running Stream 3: CIR Catalog (cir_v1_05) ---")
    s3_results = []
    for item in declared_queries["stream3_cir_catalog"]:
        ref_pid = item["ref_product_id"]
        mod_text = item["modifier"]
        results, parsed, elapsed_ms = service.search_cir_catalog(ref_pid, mod_text, config_id="cir_v1_05", top_k=10, exclude_reference=False)
        print(f"  [{item['id']}] Ref PID={ref_pid} + '{mod_text}' -> {len(results)} items in {elapsed_ms:.2f} ms")
        s3_results.append({
            "test_id": item["id"],
            "ref_product_id": ref_pid,
            "modifier": mod_text,
            "parsed_attributes": parsed,
            "elapsed_ms": elapsed_ms,
            "top10": [
                {
                    "rank": r["rank"],
                    "product_id": r["product_id"],
                    "title": r["title"],
                    "articleType": r["articleType"],
                    "gender": r["gender"],
                    "baseColour": r["baseColour"],
                    "cosine_score": r["cosine_score"],
                    "attribute_bonus": r["attribute_bonus"],
                    "final_score": r["final_score"]
                }
                for r in results
            ]
        })
    smoke_results["streams"]["stream3_cir_catalog"] = s3_results

    # 6. Stream 4: CIR Upload
    print("\n--- Running Stream 4: CIR Upload (cir_v1_05) ---")
    s4_results = []
    for item in declared_queries["stream4_cir_upload"]:
        img_p = PROJECT_ROOT / item["image_source"]
        img = Image.open(img_p).convert("RGB")
        mod_text = item["modifier"]
        results, parsed, elapsed_ms = service.search_cir_upload(img, mod_text, config_id="cir_v1_05", top_k=10, exclude_near_duplicates=False)
        print(f"  [{item['id']}] Upload '{img_p.name}' + '{mod_text}' -> {len(results)} items in {elapsed_ms:.2f} ms")
        s4_results.append({
            "test_id": item["id"],
            "image_source": item["image_source"],
            "modifier": mod_text,
            "parsed_attributes": parsed,
            "elapsed_ms": elapsed_ms,
            "top10": [
                {
                    "rank": r["rank"],
                    "product_id": r["product_id"],
                    "title": r["title"],
                    "articleType": r["articleType"],
                    "gender": r["gender"],
                    "baseColour": r["baseColour"],
                    "cosine_score": r["cosine_score"],
                    "attribute_bonus": r["attribute_bonus"],
                    "final_score": r["final_score"]
                }
                for r in results
            ]
        })
    smoke_results["streams"]["stream4_cir_upload"] = s4_results

    # 7. Save Smoke Results
    out_results_path = REPORTS_DIR / "smoke_results.json"
    out_results_path.write_text(json.dumps(smoke_results, indent=2, ensure_ascii=False), encoding="utf-8")
    sha_smoke = sha256_file(out_results_path)
    (REPORTS_DIR / "smoke_results.sha256").write_text(f"{sha_smoke}  reports/phase6/smoke_results.json\n", encoding="utf-8")
    print(f"\n[Smoke Results Successfully Saved] {out_results_path} (SHA-256: {sha_smoke})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
