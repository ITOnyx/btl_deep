"""
Pha 4.F.1 — Kiểm kê, kiểm tra toàn vẹn, kiểm hash .sha256 và đối chiếu trùng SHA-1 với tập huấn luyện
cho bộ benchmark tự xây:
  - Bộ crawl đầu tiên (dev 3.131 ảnh, test 6.926 ảnh)
  - Bộ crawl mới (3.587 ảnh)

Đầu ra: reports/hoan_thien/data/own_bench_inventory.json
"""
from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks.query_cache import get_git_head  # noqa: E402
from src.eval.metrics import load_gender_gt_policy  # noqa: E402
from src.eval.own_bench import (  # noqa: E402
    check_cir_integrity,
    check_t2i_integrity,
    sha1_file,
    verify_eval_sha256_manifest,
)

OUT = ROOT / "reports" / "hoan_thien" / "data" / "own_bench_inventory.json"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _iter_images(root: pathlib.Path) -> list[pathlib.Path]:
    out: list[pathlib.Path] = []
    if not root.exists():
        return out
    for dirpath, _, filenames in os.walk(root):
        dp = pathlib.Path(dirpath)
        for fn in filenames:
            if os.path.splitext(fn)[1].lower() in IMG_EXTS:
                out.append(dp / fn)
    return out


def _hash_many(paths: list[pathlib.Path], workers: int = 8) -> dict[str, str]:
    """Trả về dict[str(path)] -> sha1."""
    with ThreadPoolExecutor(max_workers=workers) as ex:
        hashes = list(ex.map(sha1_file, paths))
    return {str(p): h for p, h in zip(paths, hashes)}


def _gallery_summary(name: str, id_map: list[dict], manifest: dict) -> dict:
    brands = Counter(it.get("brand", "") for it in id_map)
    types = Counter(it.get("articleType", "") for it in id_map)
    genders = Counter(it.get("gender", "") for it in id_map)
    has_color = sum(1 for it in id_map if str(it.get("baseColour", "")).strip())
    pids = {str(it.get("product_id") or it.get("item_id")) for it in id_map}
    return {
        "name": name,
        "n_images": len(id_map),
        "n_unique_product_ids": len(pids),
        "n_article_types": len(types),
        "n_brands": len(brands),
        "brands": dict(sorted(brands.items(), key=lambda kv: (-kv[1], kv[0]))),
        "genders": dict(sorted(genders.items(), key=lambda kv: (-kv[1], kv[0]))),
        "has_colour_count": has_color,
        "has_colour_pct": round(100.0 * has_color / max(1, len(id_map)), 2),
        "top_10_article_types": dict(types.most_common(10)),
        "manifest_checkpoint_hash": manifest.get("checkpoint_hash", ""),
        "manifest_n_vectors": manifest.get("n_vectors", len(id_map)),
    }


def main() -> None:
    t0 = time.time()
    eval_dir = ROOT / "eval"
    policy = load_gender_gt_policy(eval_dir / "gender_gt_policy.json")
    strict_cats = set(policy["policies"]["hybrid"].get("strict_categories", []))

    # 1. Kiểm 4 tệp .sha256 (tổng 8 tệp eval)
    sha_manifests = [
        eval_dir / "crawl_v2_dev_eval_set.sha256",
        eval_dir / "crawl_v2_test_eval_set.sha256",
        eval_dir / "crawl_v3_eval_set.sha256",
        eval_dir / "crawl_v2_split.sha256",
    ]
    sha_checks = []
    for sm in sha_manifests:
        sha_checks.extend(verify_eval_sha256_manifest(sm, eval_dir))
    all_sha_ok = all(r["matched"] for r in sha_checks)
    print(f"[SHA256] {sum(r['matched'] for r in sha_checks)}/{len(sha_checks)} matched (all_ok={all_sha_ok})", flush=True)

    # 2. Tải 3 gallery và kiểm tra toàn vẹn T2I + CIR
    specs = {
        "crawl_v2_dev": {
            "gallery_dir": ROOT / "index" / "crawl_v2_dev_gallery_siglip2",
            "t2i_file": eval_dir / "crawl_v2_dev_t2i_queries.json",
            "cir_file": eval_dir / "crawl_v2_dev_cir_pairs.json",
            "crawl_timestamp_utc": "2026-11-20T07:55:52+00:00",
            "source_doc": "reports/crawl_v2/dataset_summary.md + reports/crawl_v2_split/report.md",
        },
        "crawl_v2_test": {
            "gallery_dir": ROOT / "index" / "crawl_v2_test_gallery",
            "t2i_file": eval_dir / "crawl_v2_test_t2i_queries.json",
            "cir_file": eval_dir / "crawl_v2_test_cir_pairs.json",
            "crawl_timestamp_utc": "2026-11-20T07:55:52+00:00",
            "source_doc": "reports/crawl_v2/dataset_summary.md + reports/crawl_v2_split/report.md",
        },
        "crawl_v3": {
            "gallery_dir": ROOT / "index" / "crawl_v3_gallery",
            "t2i_file": eval_dir / "crawl_v3_t2i_queries.json",
            "cir_file": eval_dir / "crawl_v3_cir_pairs.json",
            "crawl_timestamp_utc": "2026-11-26T05:51:30+00:00",
            "source_doc": "reports/crawl_v3/dataset_summary.md",
        },
    }

    galleries_out = {}
    gallery_paths: dict[str, list[pathlib.Path]] = {}
    gallery_pids: dict[str, set[str]] = {}

    for key, cfg in specs.items():
        gdir = cfg["gallery_dir"]
        id_map = json.load(open(gdir / "id_map.json", encoding="utf-8"))
        manifest = json.load(open(gdir / "manifest.json", encoding="utf-8"))
        t2i_qs = json.load(open(cfg["t2i_file"], encoding="utf-8"))["queries"]
        cir_ps = json.load(open(cfg["cir_file"], encoding="utf-8"))["pairs"]

        gs = _gallery_summary(key, id_map, manifest)
        gs["crawl_timestamp_utc"] = cfg["crawl_timestamp_utc"]
        gs["source_doc"] = cfg["source_doc"]
        t2i_chk = check_t2i_integrity(t2i_qs, id_map, strict_cats)
        cir_chk = check_cir_integrity(cir_ps, id_map, strict_cats)

        paths = [ROOT / it["path"] for it in id_map]
        missing_imgs = sum(1 for p in paths if not p.is_file())
        gs["missing_image_files_on_disk"] = missing_imgs
        gallery_paths[key] = [p for p in paths if p.is_file()]
        gallery_pids[key] = {str(it.get("product_id") or it.get("item_id")) for it in id_map}

        galleries_out[key] = {
            "gallery": gs,
            "t2i": t2i_chk,
            "cir": cir_chk,
        }
        print(
            f"[{key:14s}] imgs={gs['n_images']} pids={gs['n_unique_product_ids']} types={gs['n_article_types']} "
            f"brands={gs['n_brands']} missing={missing_imgs} | "
            f"T2I={t2i_chk['n_queries']} (title={t2i_chk['kind_counts'].get('title',0)}, min_rel={t2i_chk['relevant_count_dist']['min']}) | "
            f"CIR={cir_chk['n_pairs']} (dup_mod={cir_chk['duplicate_modifiers']}, ok={cir_chk['integrity']['all_ok']})",
            flush=True,
        )

    # Kiểm tra trùng khớp id_map giữa B1 (crawl_v2_test_gallery) và B2 (_backup_vit2/crawl_v2_test_gallery)
    b1_idmap = json.load(open(ROOT / "index" / "crawl_v2_test_gallery" / "id_map.json", encoding="utf-8"))
    b2_dir = ROOT / "index" / "_backup_vit2" / "crawl_v2_test_gallery"
    b2_idmap = json.load(open(b2_dir / "id_map.json", encoding="utf-8"))
    b2_man = json.load(open(b2_dir / "manifest.json", encoding="utf-8"))
    b1_b2_same_order = [it["item_id"] for it in b1_idmap] == [it["item_id"] for it in b2_idmap]
    print(f"[B1 vs B2 test gallery] same_item_order={b1_b2_same_order}, b2_ckpt={b2_man.get('checkpoint_hash','')[:12]}", flush=True)

    # 3. Tự tính SHA-1 cho 3 gallery + 2 thư mục ảnh train trên máy (fashion-dataset + Shopping100k)
    print("[SHA-1] Hashing 3 galleries ...", flush=True)
    gal_sha1: dict[str, set[str]] = {}
    gal_sha1_internal_dups: dict[str, int] = {}
    for key, paths in gallery_paths.items():
        hmap = _hash_many(paths, workers=8)
        s_set = set(hmap.values())
        gal_sha1[key] = s_set
        gal_sha1_internal_dups[key] = len(paths) - len(s_set)
        print(f"  {key:14s}: {len(paths):5d} files -> {len(s_set):5d} unique SHA-1 (internal_dups={gal_sha1_internal_dups[key]})", flush=True)

    print("[SHA-1] Scanning local train images (data/fashion-dataset/images + data/Shopping100k/Images) ...", flush=True)
    fd_imgs = _iter_images(ROOT / "data" / "fashion-dataset" / "images")
    s100k_imgs = _iter_images(ROOT / "data" / "Shopping100k" / "Images")
    train_local_imgs = fd_imgs + s100k_imgs
    print(f"  fashion-dataset/images={len(fd_imgs):,}, Shopping100k/Images={len(s100k_imgs):,}, total={len(train_local_imgs):,}", flush=True)
    train_hmap = _hash_many(train_local_imgs, workers=8)
    train_sha1_set = set(train_hmap.values())

    dedup = {
        "local_train_image_counts": {
            "fashion_dataset_images": len(fd_imgs),
            "shopping100k_images": len(s100k_imgs),
            "total_local_train_images": len(train_local_imgs),
            "unique_sha1_local_train": len(train_sha1_set),
        },
        "limitation": "Ảnh nguồn Tiki dùng khi huấn luyện checkpoint không còn lưu trên máy này nên không thể đối chiếu SHA-1 trực tiếp.",
        "gallery_internal_sha1_duplicates": gal_sha1_internal_dups,
        "sha1_overlap_with_local_train": {
            k: len(gal_sha1[k] & train_sha1_set) for k in ("crawl_v2_dev", "crawl_v2_test", "crawl_v3")
        },
        "sha1_overlap_between_galleries": {
            "crawl_v2_dev_vs_crawl_v2_test": len(gal_sha1["crawl_v2_dev"] & gal_sha1["crawl_v2_test"]),
            "crawl_v2_dev_vs_crawl_v3": len(gal_sha1["crawl_v2_dev"] & gal_sha1["crawl_v3"]),
            "crawl_v2_test_vs_crawl_v3": len(gal_sha1["crawl_v2_test"] & gal_sha1["crawl_v3"]),
        },
        "product_id_overlap_dev_vs_test": len(gallery_pids["crawl_v2_dev"] & gallery_pids["crawl_v2_test"]),
        "historical_dedup_reports": {
            "crawl_v2_split_report": "reports/crawl_v2_split/report.md (10.057 ảnh -> 7.585 nhóm mẫu sản phẩm, phân tầng thương hiệu×loại, seed 42; 379 ảnh sửa nhãn bằng TaxonomyMapperV3)",
            "crawl_v3_dataset_summary": "reports/crawl_v3/dataset_summary.md (4.374 pass -> 3.890 sạch -> 3.587 nhãn ok; loại dup_sha1=211, dup_phash=49, overlap_crawl_v2=179, overlap_catalog=45 theo chuẩn SHA-1 + pHash<=4)",
        },
    }
    print("[DEDUP]", json.dumps(dedup["sha1_overlap_with_local_train"]), json.dumps(dedup["sha1_overlap_between_galleries"]),
          f"dev∩test pids={dedup['product_id_overlap_dev_vs_test']}", flush=True)

    out = {
        "note": "Kiểm kê và kiểm định toàn vẹn bộ benchmark tự xây (bộ crawl đầu tiên dev/test và bộ crawl mới). Ảnh→Ảnh chưa có bộ truy vấn định nghĩa sẵn trong repo (không áp dụng).",
        "i2i_defined_in_repo": False,
        "i2i_note": "Không áp dụng — repo chỉ có truy vấn Text→Ảnh và cặp CIR trên hai bộ crawl, không tự đặt định nghĩa I2I mới.",
        "gt_definition": "Khớp thuộc tính theo is_item_relevant(spec, item, policy='hybrid', strict_categories) trong src/eval/metrics.py (eval/gender_gt_policy.json); CIR loại chính ảnh tham chiếu ref_product_id khỏi tập kết quả.",
        "split_protocol_crawl_v2": {
            "total_images": 10057,
            "product_model_groups": 7585,
            "stratification": "thương hiệu × loại sản phẩm (biến thể màu cùng mẫu nằm cùng phía)",
            "seed": 42,
            "dev_images": 3131,
            "test_images": 6926,
        },
        "eval_sha256_verification": {
            "n_files": len(sha_checks),
            "n_matched": sum(r["matched"] for r in sha_checks),
            "all_matched": all_sha_ok,
            "files": sha_checks,
        },
        "b1_b2_test_gallery_alignment": {
            "b1_dir": "index/crawl_v2_test_gallery",
            "b2_dir": "index/_backup_vit2/crawl_v2_test_gallery",
            "b2_checkpoint_hash": b2_man.get("checkpoint_hash", ""),
            "same_item_order_6926": b1_b2_same_order,
        },
        "galleries": galleries_out,
        "dedup_verification": dedup,
        "known_limitations": [
            "T2I mỗi bộ có đúng 100 câu kind='title' lấy từ tên sản phẩm (có chứa mã SKU/mã hàng), trong khi ground truth chấm theo khớp thuộc tính spec (loại/giới/màu).",
            "Modifier CIR lặp nhiều do sinh theo mẫu cố định (61/65/69 câu trùng trên 120 cặp ở dev / test bộ crawl đầu tiên / bộ crawl mới).",
            "Ảnh Tiki dùng khi huấn luyện không còn trên máy nên không kiểm tra được trùng SHA-1.",
            "Nhãn của hai bộ crawl được suy tự động từ tên và danh mục trang bán (có sai nhãn nhất định, đã rà soát 379 ca bằng TaxonomyMapperV3 ở bộ crawl đầu tiên).",
        ],
        "commit": get_git_head(ROOT),
        "seed": 42,
        "elapsed_s": round(time.time() - t0, 1),
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT} ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
