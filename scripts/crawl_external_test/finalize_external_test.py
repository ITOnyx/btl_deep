"""Bước D & E: Chống rò rỉ dữ liệu (MD5 + pHash 64-bit toàn bộ Kaggle Fashion & Shopping100k +
SigLIP cosine trên index/reference_gallery + khử trùng nội bộ), đóng băng metadata.parquet/.csv,
xuất leakage_check.csv, review_queue.csv, DATA_CARD.md và reports/external_test/external_test_report.md.

TUYỆT ĐỐI KHÔNG sửa/ghi đè index/, catalog_rebuild.parquet, checkpoint, hay dữ liệu train.
Vector embed tạm của external_test chỉ lưu trong reports/external_test/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr is not None and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.pop("CURL_CA_BUNDLE", None)
os.environ.pop("REQUESTS_CA_BUNDLE", None)

import numpy as np
import pandas as pd

from .common import load_config, now_iso, read_jsonl
from .dedup_and_clean import hex_phash_to_uint64, min_hamming_batch
from .taxonomy_mapper import TaxonomyMapper


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def move_to_rejected(
    rec: Dict[str, Any],
    reason: str,
    metric_val: str,
    quar_rows: List[List[str]],
    now_ts: str,
) -> None:
    rej_dir = Path("data/external_test/_rejected") / reason
    rej_dir.mkdir(parents=True, exist_ok=True)
    for k in ("image_path", "alt_image_path"):
        p_str = rec.get(k) or ""
        if not p_str:
            continue
        src_p = Path(p_str)
        if src_p.exists():
            dst_p = rej_dir / src_p.name
            if dst_p.exists():
                dst_p = rej_dir / f"{src_p.stem}_{rec.get('item_id','')}{src_p.suffix}"
            shutil.move(str(src_p), str(dst_p))
            quar_rows.append([
                str(rec.get("item_id", "")),
                p_str.replace("\\", "/"),
                str(dst_p).replace("\\", "/"),
                reason,
                metric_val,
                now_ts,
                "quarantined",
                "",
            ])


def copy_to_suspect(rec: Dict[str, Any], tag: str) -> None:
    sus_dir = Path("data/external_test/suspect") / tag
    sus_dir.mkdir(parents=True, exist_ok=True)
    p_str = rec.get("image_path") or ""
    if p_str and Path(p_str).exists():
        dst = sus_dir / Path(p_str).name
        if not dst.exists():
            shutil.copy2(p_str, dst)


def embed_and_query_reference(
    records: List[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Tuple[np.ndarray, List[float], List[str]]:
    """Embed toàn bộ ảnh external_test bằng đúng pipeline train (read-only checkpoint & FAISS)."""
    import torch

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

    print(f"[Step D.3] Nạp SigLIP ({device}, fp16={use_fp16}) với Hash Guard (read-only)...")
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

    img_paths = [r["image_path"] for r in records]
    all_vecs: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(img_paths), batch_size):
            batch_paths = img_paths[start : start + batch_size]
            px = preproc.preprocess_images(batch_paths, device=device, half_precision=use_fp16)
            emb = model.encode_image(px).float().cpu().numpy()
            # Bảo đảm L2-normalized
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            emb = emb / np.clip(norms, 1e-12, None)
            all_vecs.append(emb)
            if (start // batch_size) % 10 == 0:
                print(f"  Embed tiến độ: {min(start + batch_size, len(img_paths))}/{len(img_paths)}")

    vecs = np.vstack(all_vecs).astype(np.float32)

    # Lưu tạm vector vào reports/external_test/ (KHÔNG lưu vào index/)
    rep_dir = Path("reports/external_test")
    rep_dir.mkdir(parents=True, exist_ok=True)
    np.save(rep_dir / "ext_embeddings.npy", vecs)
    with open(rep_dir / "ext_ids.json", "w", encoding="utf-8") as f:
        json.dump([r["item_id"] for r in records], f, ensure_ascii=False, indent=2)

    print(f"[Step D.3] Truy vấn top-1 trên {paths['old_faiss_index']} (read-only)...")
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

    scores, indices = faiss_idx.search(vecs, top_k=1)
    cos_max = [round(float(scores[i, 0]), 6) for i in range(len(records))]
    nearest_ids = [
        id_map[int(indices[i, 0])] if (0 <= int(indices[i, 0]) < len(id_map)) else str(int(indices[i, 0]))
        for i in range(len(records))
    ]
    return vecs, cos_max, nearest_ids


def main() -> None:
    cfg = load_config("scripts/crawl_external_test/config.yaml")
    paths = cfg["paths"]
    mapper = TaxonomyMapper(paths["vi_map_path"], paths["taxonomy_path"])

    raw_path = Path(paths["raw_state_file"])
    all_raw = read_jsonl(raw_path)
    print(f"[Init] Tổng bản ghi trong raw_crawled.jsonl: {len(all_raw)}")

    # 1. Re-map các bản ghi pilot/cũ thiếu category_mapped / baseColour_mapped / short_side bằng TaxonomyMapper mới
    #    (KHÔNG ghi đè review_note đã duyệt tay ở Bước A của 94 bản ghi đầu)
    new_sources = {"watchstore", "leonardo", "aristino", "rabity", "matkinhshady", "mia"}
    remapped_cnt = 0
    for r in all_raw:
        if r.get("crawl_status") != "ok":
            continue
        if not r.get("short_side"):
            w = int(r.get("width") or 0)
            h = int(r.get("height") or 0)
            r["short_side"] = min(w, h)
        if not r.get("baseColour_mapped"):
            r["baseColour_mapped"] = mapper.map_color(r.get("color", ""))
        r.setdefault("review_note", "")

        # Với 6 nguồn mới pilot trước khi bật ascii-rule, cập nhật lại category_mapped & gender nếu trước đó bị needs_review hoặc bị tag đè
        if r.get("source") in new_sources:
            cat_raw = r.get("category_raw", "")
            title_raw = r.get("title_raw", "")
            if not r.get("category_mapped") or r.get("category_mapped") == "needs_review":
                cm, msrc = mapper.map_category(cat_raw, title_raw)
                if cm:
                    r["category_mapped"] = cm
                    r["category_match_source"] = msrc
                    remapped_cnt += 1
            # Re-check gender cho matkinhshady (tránh lỗi tag 'Nam, Nữ' đè collection 'kinh mat nam' / 'kinh mat nu')
            if r.get("source") == "matkinhshady" or not r.get("gender") or r.get("gender") == "needs_review":
                g_new = mapper.map_gender(cat_raw, title_raw, tags_str="", site_default_gender="")
                if g_new:
                    r["gender"] = g_new
            cat_ok = bool(r.get("category_mapped") and r.get("category_mapped") != "needs_review")
            gen_ok = bool(r.get("gender") and r.get("gender") != "needs_review")
            r["review_status"] = "ok" if (cat_ok and gen_ok) else "needs_review"
            if r["review_status"] == "needs_review" and not r["review_note"]:
                miss = [k for k, ok in [("category_mapped", cat_ok), ("gender", gen_ok)] if not ok]
                r["review_note"] = f"Thiếu {', '.join(miss)} từ metadata trang nguồn"
            elif r["review_status"] == "ok":
                r["review_note"] = ""

    print(f"[Init] Đã re-map bổ sung {remapped_cnt} bản ghi pilot bằng quy tắc không dấu.")

    # Lưu lại raw_crawled.jsonl đã cập nhật
    with open(raw_path, "w", encoding="utf-8") as f:
        for r in all_raw:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Lọc các bản ghi crawl_status == 'ok' và tệp ảnh tồn tại trên đĩa
    ok_recs = [
        r for r in all_raw
        if r.get("crawl_status") == "ok" and r.get("image_path") and Path(r["image_path"]).exists()
    ]
    print(f"[Step D] Số bản ghi crawl_status=ok có ảnh trên đĩa: {len(ok_recs)}")

    # 2. Nạp cache pHash + MD5 của toàn bộ ảnh đã thấy (Kaggle fashion + Shopping100k)
    cache_path = Path("reports/external_test/seen_hashes_cache.npz")
    if not cache_path.exists():
        raise FileNotFoundError(f"Chưa có {cache_path}. Hãy chạy precompute_seen_hashes.py trước.")
    npz = np.load(cache_path, allow_pickle=True)
    seen_phashes = npz["phashes"].astype(np.uint64)
    seen_md5s = set(npz["md5s"].tolist())
    seen_source_stats = [str(x) for x in npz["source_stats"].tolist()]
    print(f"[Step D] Đã nạp seen hashes: {len(seen_phashes)} unique pHash, {len(seen_md5s)} unique MD5")

    # 3. Tính min_phash_dist với toàn bộ seen_phashes
    q_phashes = np.array([hex_phash_to_uint64(r.get("phash", "")) or 0 for r in ok_recs], dtype=np.uint64)
    min_phash_dists = min_hamming_batch(q_phashes, seen_phashes, chunk_size=256)

    # 4. Semantic check với index/reference_gallery (read-only)
    vecs, cos_max_list, nearest_ids = embed_and_query_reference(ok_recs, cfg)

    # 5. Đánh giá từng bản ghi theo 4 tầng chống rò rỉ (D.1 -> D.4)
    seen_ext_md5: Dict[str, str] = {}
    seen_ext_img_url: Dict[str, str] = {}
    seen_ext_prod_url: Dict[str, str] = {}

    # Tính trước ma trận similarity nội bộ (N x N) để bắt near-duplicate giữa các nguồn / biến thể màu
    sim_mat = vecs @ vecs.T  # [N, N] float32

    kept_indices: List[int] = []
    kept_phashes: List[int] = []

    leakage_rows: List[Dict[str, Any]] = []
    quar_rows: List[List[str]] = []
    now_ts = datetime.now().isoformat()

    drop_counts = Counter()
    final_records: List[Dict[str, Any]] = []

    for i, r in enumerate(ok_recs):
        iid = r["item_id"]
        md5 = r.get("md5", "")
        img_u = r.get("image_url", "")
        prod_u = r.get("product_url", "")
        ph_dist = int(min_phash_dists[i])
        cos_val = float(cos_max_list[i])
        near_id = nearest_ids[i]
        q_ph = int(q_phashes[i])

        decision = "clean"
        internal_dup_of = ""

        # D.1: Exact MD5 / URL match (vs seen hoặc nội bộ)
        if md5 and md5 in seen_md5s:
            decision = "rejected_exact_seen_md5"
        elif md5 and md5 in seen_ext_md5:
            decision = "rejected_internal_exact"
            internal_dup_of = seen_ext_md5[md5]
        elif img_u and img_u in seen_ext_img_url:
            decision = "rejected_internal_exact"
            internal_dup_of = seen_ext_img_url[img_u]
        elif prod_u and prod_u in seen_ext_prod_url:
            decision = "rejected_internal_exact"
            internal_dup_of = seen_ext_prod_url[prod_u]
        # D.2: pHash vs seen (Hamming <= 8 -> loại)
        elif ph_dist <= 8:
            decision = "rejected_phash_seen"
        # D.3: Semantic cosine vs reference_gallery (>= 0.95 -> loại)
        elif cos_val >= 0.95:
            decision = "rejected_semantic_seen"
        else:
            # D.4: Internal dedup (pHash <= 8 hoặc cosine >= 0.95 với bản ghi đã giữ trước đó)
            dup_found = ""
            if kept_indices:
                # Kiểm tra cosine nội bộ nhanh
                prev_sims = sim_mat[i, kept_indices]
                best_pos = int(np.argmax(prev_sims))
                if float(prev_sims[best_pos]) >= 0.95:
                    dup_found = f"{ok_recs[kept_indices[best_pos]]['item_id']} (cos={float(prev_sims[best_pos]):.4f})"
                else:
                    # Kiểm tra pHash nội bộ
                    kept_ph_arr = np.array(kept_phashes, dtype=np.uint64)
                    d_int = int(min_hamming_batch(np.array([q_ph], dtype=np.uint64), kept_ph_arr)[0])
                    if d_int <= 8:
                        # Tìm đúng item_id gần nhất
                        xor_v = np.bitwise_xor(np.uint64(q_ph), kept_ph_arr)
                        b_v = xor_v.view(np.uint8).reshape(len(kept_ph_arr), 8)
                        dists_all = np.array([bin(x).count("1") for x in range(256)], dtype=np.uint8)[b_v].sum(axis=1)
                        min_k = int(np.argmin(dists_all))
                        dup_found = f"{ok_recs[kept_indices[min_k]]['item_id']} (phash={d_int})"
            if dup_found:
                decision = "rejected_internal_dup"
                internal_dup_of = dup_found
            else:
                # Suspect bands (không loại, đưa vào suspect/ chờ duyệt)
                is_sus_ph = 9 <= ph_dist <= 12
                is_sus_sem = 0.90 <= cos_val < 0.95
                if is_sus_ph and is_sus_sem:
                    decision = "suspect_both"
                elif is_sus_ph:
                    decision = "suspect_phash"
                elif is_sus_sem:
                    decision = "suspect_semantic"
                else:
                    decision = "clean"

        leakage_rows.append({
            "item_id": iid,
            "source": r.get("source", ""),
            "min_phash_dist": ph_dist,
            "nearest_id": near_id,
            "max_cosine": cos_val,
            "internal_dup_of": internal_dup_of,
            "decision": decision,
        })

        if decision.startswith("rejected_"):
            drop_counts[decision] += 1
            metric = f"phash={ph_dist},cos={cos_val:.4f},dup={internal_dup_of or near_id}"
            move_to_rejected(r, decision, metric, quar_rows, now_ts)
        else:
            if decision.startswith("suspect_"):
                drop_counts[decision] += 1
                copy_to_suspect(r, decision)
            else:
                drop_counts["clean"] += 1
            if md5:
                seen_ext_md5[md5] = iid
            if img_u:
                seen_ext_img_url[img_u] = iid
            if prod_u:
                seen_ext_prod_url[prod_u] = iid
            kept_indices.append(i)
            kept_phashes.append(q_ph)

            rec_out = dict(r)
            rec_out["leakage_status"] = decision
            final_records.append(rec_out)

    # Ghi bổ sung quarantine_log.csv
    quar_log = Path("reports/quarantine_log.csv")
    if quar_rows:
        with open(quar_log, "a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(quar_rows)
        print(f"[Step D] Đã chuyển {len(quar_rows)} tệp ảnh bị loại vào data/external_test/_rejected/ và ghi quarantine_log.csv")

    # Xuất reports/external_test/leakage_check.csv
    rep_dir = Path("reports/external_test")
    rep_dir.mkdir(parents=True, exist_ok=True)
    leak_df = pd.DataFrame(leakage_rows)
    leak_csv = rep_dir / "leakage_check.csv"
    leak_df.to_csv(leak_csv, index=False, encoding="utf-8-sig")
    print(f"[Step D] Đã xuất {leak_csv} ({len(leak_df)} dòng). Thống kê: {dict(drop_counts)}")

    # 6. Step E.1: Tạo data/external_test/metadata.parquet (+ .csv) đúng schema yêu cầu
    cols_required = [
        "item_id", "source", "product_url", "image_url", "image_path",
        "title_raw", "title_vi", "category_raw", "category_mapped",
        "gender_mapped", "baseColour_mapped", "brand",
        "width", "height", "short_side", "blur_score", "phash", "md5",
        "review_status", "review_note", "leakage_status", "crawl_time",
    ]
    meta_rows = []
    for r in final_records:
        w = int(r.get("width") or 0)
        h = int(r.get("height") or 0)
        meta_rows.append({
            "item_id": r.get("item_id", ""),
            "source": r.get("source", ""),
            "product_url": r.get("product_url", ""),
            "image_url": r.get("image_url", ""),
            "image_path": r.get("image_path", ""),
            "title_raw": r.get("title_raw", ""),
            "title_vi": r.get("title_vi", r.get("title_raw", "")),
            "category_raw": r.get("category_raw", ""),
            "category_mapped": r.get("category_mapped", "needs_review"),
            "gender_mapped": r.get("gender", "needs_review"),
            "baseColour_mapped": r.get("baseColour_mapped", ""),
            "brand": r.get("brand", ""),
            "width": w,
            "height": h,
            "short_side": int(r.get("short_side") or min(w, h)),
            "blur_score": float(r.get("blur_score") or 0.0),
            "phash": r.get("phash", ""),
            "md5": r.get("md5", ""),
            "review_status": r.get("review_status", "needs_review"),
            "review_note": r.get("review_note", ""),
            "leakage_status": r.get("leakage_status", "clean"),
            "crawl_time": r.get("crawl_time", ""),
        })

    meta_df = pd.DataFrame(meta_rows, columns=cols_required)
    out_dir = Path("data/external_test")
    meta_parquet = out_dir / "metadata.parquet"
    meta_csv = out_dir / "metadata.csv"
    meta_df.to_parquet(meta_parquet, index=False)
    meta_df.to_csv(meta_csv, index=False, encoding="utf-8-sig")

    meta_sha = sha256_file(meta_parquet)
    (out_dir / "metadata.sha256").write_text(f"{meta_sha}  metadata.parquet\n", encoding="utf-8")
    print(f"[Step E] Đã đóng băng {meta_parquet} ({len(meta_df)} dòng) | SHA-256: {meta_sha}")

    # Cập nhật reports/external_test/review_queue.csv với tất cả ca needs_review còn lại
    nr_df = meta_df[meta_df["review_status"] == "needs_review"]
    rev_csv = rep_dir / "review_queue.csv"
    with open(rev_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "item_id", "source", "product_url", "title_raw",
            "category_raw", "category_mapped", "gender_mapped",
            "missing_fields", "review_note", "image_path",
        ])
        for _, row in nr_df.iterrows():
            miss = []
            if not row["category_mapped"] or row["category_mapped"] == "needs_review":
                miss.append("category_mapped")
            if not row["gender_mapped"] or row["gender_mapped"] == "needs_review":
                miss.append("gender_mapped")
            w.writerow([
                row["item_id"], row["source"], row["product_url"], row["title_raw"],
                row["category_raw"], row["category_mapped"], row["gender_mapped"],
                ";".join(miss), row["review_note"], row["image_path"],
            ])

    # 7. Tính thống kê đối chiếu với catalog_rebuild.parquet (102 articleType, 39 thin-slot, 22 zero-in-test)
    cat_df = pd.read_parquet("data/catalog/catalog_rebuild.parquet")
    cat_clean = cat_df[(cat_df["filter_flag"] == "pass") & (cat_df["in_scope"] == True)]
    cat_test = cat_clean[cat_clean["split"] == "test"]
    all_102 = sorted(cat_clean["articleType"].unique())
    test_cnts = cat_test["articleType"].value_counts().to_dict()
    cat_cnts = cat_clean["articleType"].value_counts().to_dict()
    art_to_mc = cat_clean.groupby("articleType")["masterCategory"].agg(lambda s: s.mode().iloc[0]).to_dict()

    zero_22 = sorted([a for a in all_102 if test_cnts.get(a, 0) == 0])
    thin_39 = sorted([a for a in all_102 if 0 < test_cnts.get(a, 0) < 5])

    valid_arts = meta_df[meta_df["category_mapped"] != "needs_review"]["category_mapped"].value_counts().to_dict()
    covered_all = [a for a in all_102 if valid_arts.get(a, 0) > 0]
    covered_zero = [a for a in zero_22 if valid_arts.get(a, 0) > 0]
    covered_thin = [a for a in thin_39 if valid_arts.get(a, 0) > 0]
    missing_top = sorted([a for a in all_102 if valid_arts.get(a, 0) == 0], key=lambda x: -cat_cnts[x])

    # 8. Viết data/external_test/DATA_CARD.md
    commit_hash = git_head()
    n_total = len(meta_df)
    n_clean = int((meta_df["leakage_status"] == "clean").sum())
    n_suspect = int(meta_df["leakage_status"].str.startswith("suspect_").sum())
    n_rev_ok = int((meta_df["review_status"] == "ok").sum())
    n_rev_nr = int((meta_df["review_status"] == "needs_review").sum())

    src_list = sorted(meta_df["source"].unique())
    data_card_lines = [
        "# DATA CARD — External Test Set (Thời trang Ngoài Miền, Tiếng Việt)",
        "",
        f"- **Phiên bản đóng băng:** `{now_iso()}`",
        f"- **Tệp dữ liệu chính:** `data/external_test/metadata.parquet` (+ `metadata.csv`)",
        f"- **SHA-256 (`metadata.parquet`):** `{meta_sha}`",
        f"- **Commit Hash:** `{commit_hash}`",
        f"- **Seed cố định:** `42`",
        f"- **Quy mô:** **{n_total}** sản phẩm giữ lại (**{n_clean}** `clean`, **{n_suspect}** `suspect_*` cần rà soát), **{n_rev_ok}** nhãn hoàn tất (`ok`), **{n_rev_nr}** `needs_review`.",
        "",
        "## 1. Nguồn dữ liệu (11 thương hiệu/shop VN công khai)",
        "",
        "Tất cả nguồn đều truy cập công khai qua sitemap/JSON API tuân thủ `robots.txt`, tốc độ 1–2s/request, tối đa 2 luồng, User-Agent học thuật `AcademicResearchBot/1.0`, không vượt tường đăng nhập/CAPTCHA. Không dùng Myntra, Tiki hay Shopping100k.",
        "",
        "| Nguồn (`source`) | Domain | Số sản phẩm | Tỷ lệ |",
        "|---|---|---:|---:|",
    ]
    for src, cnt in meta_df["source"].value_counts().items():
        dom = cfg["sources"].get(src, {}).get("base_url", "")
        data_card_lines.append(f"| `{src}` | {dom} | {cnt} | {cnt/max(1,n_total)*100:.1f}% |")

    data_card_lines += [
        "",
        "## 2. Quy ước gán nhãn & Chống rò rỉ",
        "- Nhãn (`category_mapped`, `gender_mapped`, `baseColour_mapped`) được ánh xạ xác định từ metadata trang nguồn (breadcrumb, collection, tiêu đề, thuộc tính) qua `vi_map.json`; **không** dùng mô hình SigLIP của dự án để tự gán nhãn.",
        "- Các ca không suy được chắc chắn được giữ `needs_review` và xuất tại `reports/external_test/review_queue.csv`.",
        "- Kiểm tra chống rò rỉ trên toàn bộ ảnh đã thấy (`data/fashion-dataset` 44.419 ảnh + `data/Shopping100k` 100.586 ảnh): MD5 chính xác, pHash 64-bit (Hamming ≤ 8 loại, 9–12 `suspect/`), SigLIP cosine trên `index/reference_gallery` (≥ 0.95 loại, 0.90–0.95 `suspect/`), và khử trùng nội bộ (pHash ≤ 8 hoặc cosine ≥ 0.95).",
        "- Ảnh bị loại được chuyển vào `data/external_test/_rejected/` và ghi vào `reports/quarantine_log.csv` (không xóa vĩnh viễn).",
        "",
        "## 3. Giới hạn & Giấy phép",
        "- **Mục đích sử dụng:** Chỉ phục vụ nghiên cứu học thuật và đánh giá tổng quát hóa ngoài miền (out-of-domain evaluation). Ảnh thuộc bản quyền của các thương hiệu/nhà bán lẻ gốc; không tái phân phối thương mại.",
        "- **Giới hạn kiểm tra ngữ nghĩa:** `index/reference_gallery` bao phủ 38.646 ảnh từ Kaggle Fashion/Myntra. Tập `Shopping100k` (100.586 ảnh) chưa có FAISS index riêng nên được kiểm tra chống rò rỉ 100% bằng MD5 chính xác + pHash 64-bit.",
        "- **Giới hạn độ phủ taxonomy:** Các trang phục truyền thống Ấn Độ trong taxonomy gốc Myntra (`Kurtas`, `Sarees`, `Dupatta`, `Salwar`, `Lehenga Choli`, `Churidar`, `Patiala`, `Nehru Jackets`) không có mặt trên các sàn thời trang Việt Nam.",
        "- **Thuộc tính màu sắc (`baseColour_mapped`):** Một số sản phẩm không ghi màu trong tiêu đề/biến thể nên để trống thay vì tự đoán.",
    ]
    (out_dir / "DATA_CARD.md").write_text("\n".join(data_card_lines) + "\n", encoding="utf-8")

    # 9. Viết reports/external_test/external_test_report.md (tiếng Việt đầy đủ)
    raw_total = len(all_raw)
    raw_oos = sum(1 for r in all_raw if r.get("crawl_status") == "dropped_out_of_scope")
    raw_img = sum(1 for r in all_raw if r.get("crawl_status") == "dropped_image_filter")
    raw_ok_cnt = len(ok_recs)
    n_rej_total = sum(v for k, v in drop_counts.items() if k.startswith("rejected_"))

    rep_lines = [
        "# BÁO CÁO XÂY DỰNG & KIỂM ĐỊNH BỘ EXTERNAL TEST (NGOÀI MIỀN, TIẾNG VIỆT)",
        "",
        f"- **Thời điểm đóng băng (UTC):** `{now_iso()}`",
        f"- **Commit Hash (HEAD):** `{commit_hash}`",
        f"- **Seed cố định:** `42`",
        f"- **Tệp dữ liệu đóng băng:** `data/external_test/metadata.parquet` (+ `.csv`)",
        f"- **SHA-256 (`metadata.parquet`):** `{meta_sha}`",
        f"- **Tệp kiểm định rò rỉ:** `reports/external_test/leakage_check.csv`",
        f"- **Danh sách duyệt tay:** `reports/external_test/review_queue.csv` ({n_rev_nr} ca `needs_review`)",
        "",
        "---",
        "",
        "## 1. Tổng hợp phễu xử lý & Tỉ lệ loại theo từng bước",
        "",
        "| Bước xử lý | Số lượng | Tỉ lệ / Ghi chú |",
        "|---|---:|---|",
        f"| Tổng bản ghi đi qua crawler (`raw_crawled.jsonl`) | {raw_total} | 11 nguồn thương hiệu VN công khai |",
        f"| Loại do ngoài phạm vi (`dropped_out_of_scope`) | {raw_oos} | Mỹ phẩm/quà tặng/gia dụng ({raw_oos/max(1,raw_total)*100:.1f}%) |",
        f"| Loại do bộ lọc ảnh (`dropped_image_filter`) | {raw_img} | short_side < 224, banner, lỗi tải ({raw_img/max(1,raw_total)*100:.1f}%) |",
        f"| Ảnh tải hợp lệ trước chống rò rỉ (Bước D) | {raw_ok_cnt} | 100% đầu vào Bước D |",
        f"| D.1 Loại trùng MD5 với tập đã thấy | {drop_counts['rejected_exact_seen_md5']} | Đối chiếu {len(seen_md5s):,} MD5 đã thấy |",
        f"| D.1 Loại trùng MD5/URL nội bộ | {drop_counts['rejected_internal_exact']} | |",
        f"| D.2 Loại trùng pHash với tập đã thấy (Hamming ≤ 8) | {drop_counts['rejected_phash_seen']} | Đối chiếu {len(seen_phashes):,} pHash đã thấy |",
        f"| D.3 Loại near-duplicate ngữ nghĩa (cosine ≥ 0.95) | {drop_counts['rejected_semantic_seen']} | Truy vấn top-1 trên `index/reference_gallery` (38.646 vector) |",
        f"| D.4 Loại trùng nội bộ (pHash ≤ 8 hoặc cosine ≥ 0.95) | {drop_counts['rejected_internal_dup']} | Giữa các nguồn & biến thể gần y hệt |",
        f"| **Tổng số ảnh bị loại ở Bước D** | **{n_rej_total}** | Chuyển vào `data/external_test/_rejected/` + ghi `quarantine_log.csv` |",
        f"| Gắn cờ `suspect/` (pHash 9–12 hoặc cosine 0.90–0.95) | {n_suspect} | `suspect_phash={drop_counts['suspect_phash']}`, `suspect_semantic={drop_counts['suspect_semantic']}`, `suspect_both={drop_counts['suspect_both']}` |",
        f"| **Tổng số sản phẩm đóng băng (`metadata.parquet`)** | **{n_total}** | Trong đó **`{n_clean}` `clean`** (chắc chắn sạch) + `{n_suspect}` `suspect_*` |",
        f"| Trong đó nhãn hoàn tất (`review_status == ok`) | {n_rev_ok} | {n_rev_ok/max(1,n_total)*100:.1f}% (`needs_review`: {n_rev_nr}) |",
        "",
        "**Nguồn đối chiếu chống rò rỉ đã kiểm tra:**",
    ]
    for st in seen_source_stats:
        rep_lines.append(f"- {st}")
    rep_lines.append("- `index/reference_gallery/faiss_hnsw.bin` (38.646 vector, chế độ read-only, checkpoint SHA-256 khớp `best_model.pt`).")
    rep_lines.append("- *Giới hạn:* `Shopping100k` (100.586 ảnh) chưa có FAISS index nên kiểm tra bằng MD5 + pHash 64-bit 100% ảnh; kiểm tra cosine 1152-d áp dụng trên `index/reference_gallery` (Kaggle Fashion/Myntra).")

    # Bảng theo nguồn
    max_src_pct = (meta_df["source"].value_counts().max() / max(1, n_total) * 100) if n_total else 0.0
    max_art_pct = (meta_df["category_mapped"].value_counts().max() / max(1, n_total) * 100) if n_total else 0.0
    rep_lines += [
        "",
        "## 2. Phân bố theo Nguồn (`source`) — Kiểm tra cân bằng (≤ 15%/nguồn)",
        "",
        f"- Tỷ lệ lớn nhất của một nguồn: **{max_src_pct:.1f}%** ({'ĐẠT' if max_src_pct <= 15.5 else 'VƯỢT NHẸ'} ngưỡng ~15%).",
        f"- Tỷ lệ lớn nhất của một `articleType`: **{max_art_pct:.1f}%** ({'ĐẠT' if max_art_pct <= 25.5 else 'VƯỢT'} ngưỡng ~25%).",
        "",
        "| Nguồn | Tổng giữ lại | `clean` | `suspect` | `review=ok` | `needs_review` | Tỷ lệ (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for src, grp in meta_df.groupby("source"):
        c_cl = int((grp["leakage_status"] == "clean").sum())
        c_su = int(grp["leakage_status"].str.startswith("suspect_").sum())
        c_ok = int((grp["review_status"] == "ok").sum())
        c_nr = int((grp["review_status"] == "needs_review").sum())
        rep_lines.append(f"| `{src}` | {len(grp)} | {c_cl} | {c_su} | {c_ok} | {c_nr} | {len(grp)/max(1,n_total)*100:.1f}% |")

    # Bảng theo Giới tính & MasterCategory
    rep_lines += [
        "",
        "## 3. Phân bố theo Giới tính (`gender_mapped`) & Nhóm danh mục (`masterCategory`)",
        "",
        "| Giới tính | Số lượng | Tỷ lệ (%) |",
        "|---|---:|---:|",
    ]
    for g, cnt in meta_df["gender_mapped"].value_counts().items():
        rep_lines.append(f"| `{g}` | {cnt} | {cnt/max(1,n_total)*100:.1f}% |")

    mc_series = meta_df["category_mapped"].map(lambda a: art_to_mc.get(a, "UNMAPPED"))
    rep_lines += [
        "",
        "| `masterCategory` | Số lượng | Tỷ lệ (%) |",
        "|---|---:|---:|",
    ]
    for mc, cnt in mc_series.value_counts().items():
        rep_lines.append(f"| `{mc}` | {cnt} | {cnt/max(1,n_total)*100:.1f}% |")

    # Bảng theo articleType
    rep_lines += [
        "",
        f"## 4. Độ phủ 102 `articleType` của Catalog ({len(covered_all)}/102 phủ được)",
        "",
        f"- **Tổng số `articleType` phủ được:** **{len(covered_all)} / 102**",
        f"- **Phủ nhóm 22 loại có 0 mẫu trong `test` cũ:** **{len(covered_zero)} / 22** ({', '.join(covered_zero) if covered_zero else 'Không có'})",
        f"- **Phủ nhóm 39 slot mỏng (1–4 mẫu trong `test` cũ):** **{len(covered_thin)} / 39** ({', '.join(covered_thin) if covered_thin else 'Không có'})",
        "",
        "| `articleType` | `masterCategory` | Số lượng | Tỷ lệ (%) | Nhóm test cũ |",
        "|---|---|---:|---:|---|",
    ]
    for art, cnt in meta_df["category_mapped"].value_counts().items():
        mc = art_to_mc.get(art, "UNMAPPED")
        tag = "0-in-test" if art in zero_22 else ("thin-slot" if art in thin_39 else ("unmapped" if art == "needs_review" else "normal"))
        rep_lines.append(f"| `{art}` | {mc} | {cnt} | {cnt/max(1,n_total)*100:.1f}% | {tag} |")

    # Top màu sắc
    rep_lines += [
        "",
        "## 5. Phân bố Màu sắc (`baseColour_mapped` — Top 15)",
        "",
        "| `baseColour_mapped` | Số lượng | Tỷ lệ (%) |",
        "|---|---:|---:|",
    ]
    col_cnts = meta_df["baseColour_mapped"].replace("", "(trống / chưa ghi trên nguồn)").value_counts()
    for col_v, cnt in col_cnts.head(15).items():
        rep_lines.append(f"| `{col_v}` | {cnt} | {cnt/max(1,n_total)*100:.1f}% |")

    # Các ô còn thiếu & rủi ro nhãn
    rep_lines += [
        "",
        "## 6. Các ô còn thiếu & Rủi ro nhãn",
        "",
        f"- **Top 15 `articleType` lớn trong catalog chưa có mặt trong `external_test`** (phần lớn là trang phục Ấn Độ hoặc danh mục đặc thù chưa có nguồn VN tương ứng): "
        + ", ".join(f"`{a}` ({cat_cnts[a]})" for a in missing_top[:15]) + ".",
        f"- **Ca `needs_review` còn lại ({n_rev_nr} sản phẩm):** đã xuất đầy đủ tại `reports/external_test/review_queue.csv` (chủ yếu do trang nguồn Coolmate/IVY moda/MIA không ghi rõ giới tính hoặc loại sản phẩm cụ thể trong metadata).",
        f"- **Ca `suspect/` ({n_suspect} sản phẩm):** có khoảng cách pHash 9–12 hoặc cosine 0.90–0.95 với ảnh tập cũ, đã sao chép ảnh vào `data/external_test/suspect/` để kiểm tra trực quan nếu cần loại chặt hơn.",
        "- **Thông số độ nét (`blur_score`):** chỉ gắn cờ theo quy tắc Pha 7a, không loại theo blur; phân vị blur_score: "
        f"min={meta_df['blur_score'].min():.1f}, median={meta_df['blur_score'].median():.1f}, p95={meta_df['blur_score'].quantile(0.95):.1f}.",
    ]

    rep_md = rep_dir / "external_test_report.md"
    rep_md.write_text("\n".join(rep_lines) + "\n", encoding="utf-8")
    print(f"[Step E] Đã xuất {rep_md} và {out_dir / 'DATA_CARD.md'}")


if __name__ == "__main__":
    main()
