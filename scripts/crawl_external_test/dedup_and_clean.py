"""
Bước 6 & 7: Khử trùng chống rò rỉ dữ liệu với tập train/val/test cũ, khử trùng nội bộ,
chuẩn hóa metadata.parquet + metadata.csv, xuất leakage_check.csv, crawl_report.md và DATA_CARD.md.

Cách chạy:
  python -m scripts.crawl_external_test.dedup_and_clean
  python -m scripts.crawl_external_test.dedup_and_clean --skip-semantic   # chỉ dùng nếu muốn test nhanh không nạp GPU
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.pop("CURL_CA_BUNDLE", None)
os.environ.pop("REQUESTS_CA_BUNDLE", None)

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from .common import load_config, now_iso, read_jsonl

# Precomputed 8-bit popcount lookup table cho tính Hamming distance vector hóa cực nhanh
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hex_phash_to_uint64(ph_hex: str) -> Optional[int]:
    if not ph_hex or not isinstance(ph_hex, str):
        return None
    s = ph_hex.strip()
    if len(s) != 16:
        return None
    try:
        return int(s, 16)
    except ValueError:
        return None


def min_hamming_batch(query_u64: np.ndarray, ref_u64: np.ndarray, chunk_size: int = 256) -> np.ndarray:
    """Tính khoảng cách Hamming nhỏ nhất từ mỗi query pHash tới toàn bộ tập ref_u64."""
    if len(query_u64) == 0:
        return np.array([], dtype=np.int32)
    if len(ref_u64) == 0:
        return np.full(len(query_u64), 64, dtype=np.int32)

    out = np.full(len(query_u64), 64, dtype=np.int32)
    for start in range(0, len(query_u64), chunk_size):
        q = query_u64[start : start + chunk_size, None]  # [B, 1]
        xor_vals = np.bitwise_xor(q, ref_u64[None, :])   # [B, N] uint64
        # Đếm bit 1 trên từng byte (8 byte = 64 bit)
        bytes_view = xor_vals.view(np.uint8).reshape(xor_vals.shape[0], xor_vals.shape[1], 8)
        dists = _POPCOUNT_LUT[bytes_view].sum(axis=2, dtype=np.uint8)  # [B, N]
        out[start : start + chunk_size] = dists.min(axis=1)
    return out


def collect_old_hashes(cfg: Dict[str, Any]) -> Tuple[np.ndarray, set, List[str]]:
    """Thu thập pHash (64-bit) và MD5 từ catalog cũ và các thư mục ảnh cũ nếu tồn tại."""
    paths = cfg["paths"]
    old_phashes: List[int] = []
    old_md5s: set = set()
    checked_sources: List[str] = []

    cat_p = Path(paths["old_catalog_parquet"])
    if cat_p.exists():
        df_old = pd.read_parquet(cat_p, columns=["phash"])
        vals = [hex_phash_to_uint64(x) for x in df_old["phash"].dropna().tolist()]
        valid = [v for v in vals if v is not None]
        old_phashes.extend(valid)
        checked_sources.append(f"{cat_p} ({len(valid)} pHash)")

    for dir_str in paths.get("old_image_dirs", []):
        d = Path(dir_str)
        if not d.exists():
            continue
        cnt = 0
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            for fp in d.rglob(ext):
                try:
                    raw = fp.read_bytes()
                    old_md5s.add(hashlib.md5(raw).hexdigest())
                    with Image.open(fp) as im:
                        v = hex_phash_to_uint64(str(imagehash.phash(im.convert("L"))))
                        if v is not None:
                            old_phashes.append(v)
                    cnt += 1
                except Exception:
                    continue
        checked_sources.append(f"{d} ({cnt} ảnh)")

    ref_arr = np.array(old_phashes, dtype=np.uint64) if old_phashes else np.array([], dtype=np.uint64)
    return ref_arr, old_md5s, checked_sources


def run_semantic_check(
    records: List[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Tuple[List[float], List[str]]:
    """
    Embed ảnh mới bằng đúng pipeline huấn luyện (SigLIPPreprocessor + best_model.pt + Hash Guard)
    và tìm top-1 trong FAISS HNSW index hiện có (index/reference_gallery/faiss_hnsw.bin).
    """
    import torch

    # Bảo đảm import được src.* từ gốc dự án
    proj_root = str(Path.cwd())
    if proj_root not in sys.path:
        sys.path.insert(0, proj_root)

    from src.index.faiss_index import FaissHNSWIndex
    from src.model.siglip_model import load_siglip_model
    from src.preprocess.pipeline import SigLIPPreprocessor

    paths = cfg["paths"]
    batch_size = int(cfg["dedup"].get("embed_batch_size", 32))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = device == "cuda"

    print(f"[Semantic Check] Nạp SigLIP ({device}, fp16={use_fp16}) + Hash Guard...")
    model = load_siglip_model(
        checkpoint_path=paths["checkpoint_file"],
        expected_hash=paths["checkpoint_hash"],
        device=device,
        fp16=use_fp16,
        model_name=paths["siglip_model_name"],
    )
    preproc = SigLIPPreprocessor(
        model_name=paths["siglip_model_name"],
        max_length=128,
        device=device,
    )

    print(f"[Semantic Check] Nạp FAISS index cũ: {paths['old_faiss_index']}...")
    faiss_idx = FaissHNSWIndex.load(paths["old_faiss_index"], ef_search=128)
    id_map: List[str] = []
    id_map_path = Path(paths["old_faiss_id_map"])
    if id_map_path.exists():
        with open(id_map_path, "r", encoding="utf-8") as f:
            raw_map = json.load(f)
            if isinstance(raw_map, list):
                id_map = [str(x) for x in raw_map]
            elif isinstance(raw_map, dict):
                id_map = [str(raw_map.get(str(i), i)) for i in range(len(raw_map))]

    img_paths = [r["image_path"] for r in records]
    all_vecs: List[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(img_paths), batch_size):
            batch_paths = img_paths[start : start + batch_size]
            px = preproc.preprocess_images(batch_paths, device=device, half_precision=use_fp16)
            emb = model.encode_image(px).float().cpu().numpy()
            all_vecs.append(emb)

    if not all_vecs:
        return [], []

    vecs = np.vstack(all_vecs).astype(np.float32)
    scores, indices = faiss_idx.search(vecs, top_k=1)

    cos_max = [round(float(scores[i, 0]), 6) for i in range(len(records))]
    nearest_ids = [
        id_map[int(indices[i, 0])] if (0 <= int(indices[i, 0]) < len(id_map)) else str(int(indices[i, 0]))
        for i in range(len(records))
    ]
    return cos_max, nearest_ids


def write_reports(
    cfg: Dict[str, Any],
    all_raw: List[Dict[str, Any]],
    clean_df: pd.DataFrame,
    leakage_df: pd.DataFrame,
    drop_counts: Dict[str, int],
    checked_sources: List[str],
) -> None:
    out_dir = Path(cfg["paths"]["output_dir"])
    rep_dir = Path(cfg["paths"]["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)

    # 1. leakage_check.csv
    leakage_csv = rep_dir / "leakage_check.csv"
    leakage_df.to_csv(leakage_csv, index=False, encoding="utf-8-sig")

    # 2. crawl_report.md
    total_raw = len(all_raw)
    raw_ok = sum(1 for r in all_raw if r.get("crawl_status") == "ok")
    raw_oos = sum(1 for r in all_raw if r.get("crawl_status") == "dropped_out_of_scope")
    raw_img_fail = sum(1 for r in all_raw if r.get("crawl_status") == "dropped_image_filter")
    img_fail_reasons = Counter(
        r.get("drop_reason", "unknown")
        for r in all_raw
        if r.get("crawl_status") == "dropped_image_filter"
    )

    lines: List[str] = [
        "# Báo cáo Crawl & Kiểm định Chống Rò rỉ — External Test Set",
        "",
        f"- Thời điểm xuất báo cáo (UTC): `{now_iso()}`",
        f"- Seed cố định: `{cfg.get('seed', 42)}`",
        f"- Nguồn đối chiếu chống rò rỉ cũ: {', '.join(checked_sources) if checked_sources else 'Không có'}",
        "",
        "## 1. Tóm tắt số lượng & Tỉ lệ loại theo từng bước",
        "",
        "| Bước xử lý | Số lượng | Ghi chú |",
        "|---|---:|---|",
        f"| Tổng ứng viên đã duyệt | {total_raw} | Tất cả sản phẩm đi qua pipeline |",
        f"| Loại do ngoài phạm vi (Personal Care/Home/Sport/Voucher) | {raw_oos} | Lọc trước khi tải ảnh |",
        f"| Loại do chuẩn ảnh (short_side < 224, định dạng, banner/size-chart, lỗi tải) | {raw_img_fail} | {dict(img_fail_reasons)} |",
        f"| Ảnh tải thành công (trước khử trùng) | {raw_ok} | |",
        f"| Loại do trùng MD5 / URL (nội bộ hoặc tập cũ) | {drop_counts['exact_dup']} | Bước 6.1 |",
        f"| Loại do trùng pHash với tập cũ (Hamming <= {cfg['dedup']['phash_hamming_threshold']}) | {drop_counts['old_phash_dup']} | Bước 6.2 |",
        f"| Đưa vào `suspect/` do cosine ảnh→ảnh >= {cfg['dedup']['semantic_cosine_threshold']} với index cũ | {drop_counts['semantic_suspect']} | Bước 6.3 |",
        f"| Loại do trùng pHash nội bộ (Hamming <= {cfg['dedup']['internal_phash_threshold']}) | {drop_counts['internal_phash_dup']} | Bước 6.4 |",
        f"| **Tổng số ảnh sạch cuối cùng** | **{len(clean_df)}** | Lưu trong `metadata.parquet` & `metadata.csv` |",
        "",
    ]

    if len(clean_df) > 0:
        lines.append("## 2. Phân bố theo nguồn (`source`)")
        lines.append("")
        lines.append("| Nguồn | Số sản phẩm | Có ảnh góc thứ 2 (`alt`) | Cần rà soát (`needs_review`) |")
        lines.append("|---|---:|---:|---:|")
        for src, grp in clean_df.groupby("source"):
            n_alt = int((grp["alt_image_path"].fillna("") != "").sum())
            n_rev = int((grp["review_status"] == "needs_review").sum())
            lines.append(f"| `{src}` | {len(grp)} | {n_alt} | {n_rev} |")
        lines.append("")

        lines.append("## 3. Phân bố theo giới tính (`gender`)")
        lines.append("")
        lines.append("| Giới tính | Số sản phẩm |")
        lines.append("|---|---:|")
        for g, cnt in clean_df["gender"].value_counts().items():
            lines.append(f"| {g} | {cnt} |")
        lines.append("")

        lines.append("## 4. Phân bố theo danh mục (`category_mapped`)")
        lines.append("")
        lines.append("| Danh mục (`category_mapped`) | Số sản phẩm | Phân bố giới tính |")
        lines.append("|---|---:|---|")
        for cat, grp in clean_df.groupby("category_mapped"):
            g_str = ", ".join(f"{k}:{v}" for k, v in grp["gender"].value_counts().items())
            lines.append(f"| {cat} | {len(grp)} | {g_str} |")
        lines.append("")

        lines.append("## 5. Thống kê chất lượng ảnh & kiểm tra rò rỉ")
        lines.append("")
        lines.append(f"- `width` min/median/max: {int(clean_df['width'].min())} / {int(clean_df['width'].median())} / {int(clean_df['width'].max())}")
        lines.append(f"- `height` min/median/max: {int(clean_df['height'].min())} / {int(clean_df['height'].median())} / {int(clean_df['height'].max())}")
        lines.append(f"- `blur_score` min/median/p95: {clean_df['blur_score'].min():.1f} / {clean_df['blur_score'].median():.1f} / {clean_df['blur_score'].quantile(0.95):.1f}")
        if "phash_min_dist_old" in leakage_df.columns and len(leakage_df) > 0:
            clean_leak = leakage_df[leakage_df["leakage_status"] == "clean"]
            if len(clean_leak) > 0:
                lines.append(
                    f"- `pHash min distance` với tập cũ (trên ảnh sạch): "
                    f"min={int(clean_leak['phash_min_dist_old'].min())}, median={float(clean_leak['phash_min_dist_old'].median()):.1f}"
                )
                if clean_leak["cosine_max_old_index"].notna().any():
                    lines.append(
                        f"- `cosine max` với FAISS index cũ (trên ảnh sạch): "
                        f"max={float(clean_leak['cosine_max_old_index'].max()):.4f}, median={float(clean_leak['cosine_max_old_index'].median()):.4f}"
                    )
        lines.append("")

    (rep_dir / "crawl_report.md").write_text("\n".join(lines), encoding="utf-8")

    # 3. DATA_CARD.md
    card_lines = [
        "# DATA CARD — Bộ Dữ Liệu Kiểm Thử Ngoài Phân Phối (External Fashion Test Set)",
        "",
        "## Thông tin chung",
        f"- **Ngày tạo/cập nhật (UTC)**: `{now_iso()}`",
        f"- **Số mẫu sạch hiện tại**: `{len(clean_df)}` sản phẩm",
        "- **Mục đích sử dụng**: Đánh giá khả năng tổng quát hóa ngoài phân phối (out-of-distribution generalization) cho hệ thống tra cứu sản phẩm thời trang SigLIP + FAISS HNSW. **Chỉ dùng cho mục đích học thuật, phi thương mại.**",
        "- **Cam kết tách biệt**: Hoàn toàn không crawl từ Myntra, Tiki, Shopping100k và đã kiểm định chống rò rỉ (MD5, pHash 64-bit Hamming <= 8, và SigLIP cosine >= 0.95 với FAISS index cũ).",
        "",
        "## Nguồn dữ liệu",
        "| Nguồn | Tên miền | Phạm vi sản phẩm | Phương thức thu thập |",
        "|---|---|---|---|",
        "| `yame` | `https://yame.vn` | Quần áo nam/unisex, balo, túi đeo, nón, thắt lưng, ví, vớ, giày | Public Shopify JSON (`/collections/*/products.json`), tuân thủ `robots.txt` |",
        "| `bitis` | `https://bitis.com.vn` | Giày thể thao, giày thường, sandal, dép, giày tây, búp bê (nam/nữ/trẻ em), balo | Public Haravan/Shopify JSON (`/collections/*/products.json`), tuân thủ `robots.txt` |",
        "| `juno` | `https://juno.vn` | Giày cao gót, búp bê, sandal, boots, túi xách, ví, balo, kính mát nữ | Public Sitemap + JSON-LD + breadcrumb, tuân thủ `robots.txt` |",
        "| `ivymoda` | `https://ivymoda.com` | Đầm, chân váy, áo kiểu, áo sơ mi, quần tây, blazer, áo khoác, jumpsuit nữ | Public Sitemap + HTML breadcrumb, tuân thủ `robots.txt` |",
        "| `coolmate` | `https://www.coolmate.me` | Áo thun, polo, sơ mi, quần short/jeans/tây, áo khoác, đồ bơi, đồ lót, tất, nón | Public Sitemap + HTML, tuân thủ `robots.txt` |",
        "",
        "## Chính sách thu thập & Giới hạn",
        "- Tuân thủ `robots.txt` của từng tên miền, delay 1–2 giây/request, đồng thời tối đa <= 2 luồng, User-Agent học thuật rõ ràng.",
        "- Không vượt tường đăng nhập, không vượt CAPTCHA/Cloudflare.",
        "- Nhãn `category_mapped` và `gender` được ánh xạ xác định từ breadcrumb/thuộc tính gốc của trang nguồn qua `vi_map.json`; không dùng mô hình SigLIP của dự án để tự gán nhãn.",
        "- Các sản phẩm thiếu `category_mapped` hoặc `gender` được đánh dấu `needs_review` để kiểm duyệt thủ công, không tự bịa nhãn.",
        "- Quyền sở hữu hình ảnh và mô tả thuộc về các thương hiệu/nhà bán lẻ tương ứng. Bộ dữ liệu này không tái phân phối cho mục đích thương mại.",
        "",
    ]
    (out_dir / "DATA_CARD.md").write_text("\n".join(card_lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Anti-leakage dedup and metadata export for external test set")
    parser.add_argument(
        "--config",
        default="scripts/crawl_external_test/config.yaml",
        help="Đường dẫn tới config.yaml",
    )
    parser.add_argument(
        "--skip-semantic",
        action="store_true",
        help="Bỏ qua bước đối chiếu cosine với FAISS index cũ (chỉ dùng khi debug nhanh)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]
    dedup_cfg = cfg["dedup"]

    all_raw = read_jsonl(paths["raw_state_file"])
    ok_records = [r for r in all_raw if r.get("crawl_status") == "ok" and Path(r.get("image_path", "")).exists()]
    print(f"Tổng bản ghi raw={len(all_raw)}, ảnh tải thành công={len(ok_records)}")

    if not ok_records:
        print("Chưa có ảnh nào để kiểm định!")
        return

    old_phashes_u64, old_md5s, checked_sources = collect_old_hashes(cfg)
    print(f"Đã nạp {len(old_phashes_u64)} pHash cũ và {len(old_md5s)} MD5 cũ từ: {checked_sources}")

    # Bước 6.1: Khử trùng exact MD5 / image_url / product_url
    seen_md5 = set(old_md5s)
    seen_img_url = set()
    seen_prod_url = set()
    after_exact: List[Dict[str, Any]] = []
    drop_counts = {
        "exact_dup": 0,
        "old_phash_dup": 0,
        "semantic_suspect": 0,
        "internal_phash_dup": 0,
    }
    leakage_rows: List[Dict[str, Any]] = []

    for r in ok_records:
        md5 = r.get("md5", "")
        iurl = r.get("image_url", "")
        purl = r.get("product_url", "")
        if (md5 and md5 in seen_md5) or (iurl and iurl in seen_img_url) or (purl and purl in seen_prod_url):
            drop_counts["exact_dup"] += 1
            leakage_rows.append(
                {
                    "item_id": r["item_id"],
                    "source": r["source"],
                    "phash_min_dist_old": -1,
                    "cosine_max_old_index": np.nan,
                    "nearest_old_id": "",
                    "internal_phash_min_dist": -1,
                    "leakage_status": "dropped_exact_dup",
                }
            )
            continue
        if md5:
            seen_md5.add(md5)
        if iurl:
            seen_img_url.add(iurl)
        if purl:
            seen_prod_url.add(purl)
        after_exact.append(r)

    # Bước 6.2: pHash 64-bit Hamming <= 8 so với toàn bộ ảnh cũ
    q_phashes = np.array(
        [hex_phash_to_uint64(r.get("phash", "")) or 0 for r in after_exact],
        dtype=np.uint64,
    )
    min_dists_old = min_hamming_batch(q_phashes, old_phashes_u64)
    phash_thr = int(dedup_cfg.get("phash_hamming_threshold", 8))

    after_old_phash: List[Dict[str, Any]] = []
    after_old_phash_dists: List[int] = []
    for r, d_old in zip(after_exact, min_dists_old):
        if int(d_old) <= phash_thr:
            drop_counts["old_phash_dup"] += 1
            leakage_rows.append(
                {
                    "item_id": r["item_id"],
                    "source": r["source"],
                    "phash_min_dist_old": int(d_old),
                    "cosine_max_old_index": np.nan,
                    "nearest_old_id": "",
                    "internal_phash_min_dist": -1,
                    "leakage_status": "dropped_old_phash_dup",
                }
            )
        else:
            after_old_phash.append(r)
            after_old_phash_dists.append(int(d_old))

    # Bước 6.3: Kiểm tra ngữ nghĩa bằng SigLIP (best_model.pt) + FAISS index cũ
    if not args.skip_semantic and len(after_old_phash) > 0:
        cos_scores, nearest_ids = run_semantic_check(after_old_phash, cfg)
    else:
        cos_scores = [np.nan] * len(after_old_phash)
        nearest_ids = [""] * len(after_old_phash)

    sem_thr = float(dedup_cfg.get("semantic_cosine_threshold", 0.95))
    suspect_dir = Path(paths["suspect_dir"])
    suspect_dir.mkdir(parents=True, exist_ok=True)

    after_semantic: List[Dict[str, Any]] = []
    after_semantic_meta: List[Tuple[int, float, str]] = []
    for r, d_old, cos_val, nid in zip(after_old_phash, after_old_phash_dists, cos_scores, nearest_ids):
        if not np.isnan(cos_val) and cos_val >= sem_thr:
            drop_counts["semantic_suspect"] += 1
            # Copy ảnh vào suspect/ để người dùng kiểm duyệt
            src_p = Path(r["image_path"])
            if src_p.exists():
                dst_p = suspect_dir / f"{r['source']}_{r['item_id']}_cos{cos_val:.3f}_old{nid}.jpg"
                shutil.copy2(src_p, dst_p)
            leakage_rows.append(
                {
                    "item_id": r["item_id"],
                    "source": r["source"],
                    "phash_min_dist_old": d_old,
                    "cosine_max_old_index": cos_val,
                    "nearest_old_id": nid,
                    "internal_phash_min_dist": -1,
                    "leakage_status": "suspect_semantic_near_dup",
                }
            )
        else:
            after_semantic.append(r)
            after_semantic_meta.append((d_old, cos_val, nid))

    # Bước 6.4: Khử trùng nội bộ (pHash Hamming <= 8 giữa các ảnh đã crawl)
    int_thr = int(dedup_cfg.get("internal_phash_threshold", 8))
    kept_records: List[Dict[str, Any]] = []
    kept_phashes: List[int] = []

    for r, (d_old, cos_val, nid) in zip(after_semantic, after_semantic_meta):
        ph_u64 = hex_phash_to_uint64(r.get("phash", ""))
        if ph_u64 is not None and kept_phashes:
            ref_int = np.array(kept_phashes, dtype=np.uint64)
            d_int = int(min_hamming_batch(np.array([ph_u64], dtype=np.uint64), ref_int)[0])
        else:
            d_int = 64

        if d_int <= int_thr:
            drop_counts["internal_phash_dup"] += 1
            leakage_rows.append(
                {
                    "item_id": r["item_id"],
                    "source": r["source"],
                    "phash_min_dist_old": d_old,
                    "cosine_max_old_index": cos_val,
                    "nearest_old_id": nid,
                    "internal_phash_min_dist": d_int,
                    "leakage_status": "dropped_internal_phash_dup",
                }
            )
            continue

        if ph_u64 is not None:
            kept_phashes.append(ph_u64)
        kept_records.append(r)
        leakage_rows.append(
            {
                "item_id": r["item_id"],
                "source": r["source"],
                "phash_min_dist_old": d_old,
                "cosine_max_old_index": cos_val,
                "nearest_old_id": nid,
                "internal_phash_min_dist": d_int,
                "leakage_status": "clean",
            }
        )

    # Xuất metadata.parquet + metadata.csv đúng thứ tự cột yêu cầu
    ordered_cols = [
        "item_id",
        "source",
        "product_url",
        "image_url",
        "image_path",
        "title_raw",
        "title_vi",
        "category_raw",
        "category_mapped",
        "gender",
        "color",
        "material",
        "brand",
        "width",
        "height",
        "blur_score",
        "phash",
        "md5",
        "crawl_time",
        "review_status",
        "alt_image_url",
        "alt_image_path",
    ]
    clean_df = pd.DataFrame(kept_records)
    for col in ordered_cols:
        if col not in clean_df.columns:
            clean_df[col] = ""
    clean_df = clean_df[ordered_cols]

    out_dir = Path(paths["output_dir"])
    clean_df.to_parquet(out_dir / "metadata.parquet", index=False)
    clean_df.to_csv(out_dir / "metadata.csv", index=False, encoding="utf-8-sig")

    leakage_df = pd.DataFrame(leakage_rows)
    write_reports(cfg, all_raw, clean_df, leakage_df, drop_counts, checked_sources)

    print("\n=== HOÀN TẤT KIỂM ĐỊNH CHỐNG RÒ RỈ ===")
    print(f"Ảnh sạch: {len(clean_df)} | Drop counts: {drop_counts}")
    print(f"Đã xuất: {out_dir / 'metadata.parquet'}, {out_dir / 'metadata.csv'}, {out_dir / 'reports/crawl_report.md'}, {out_dir / 'reports/leakage_check.csv'}, {out_dir / 'DATA_CARD.md'}")


if __name__ == "__main__":
    main()
