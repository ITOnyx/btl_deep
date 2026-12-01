"""
Hoàn thiện Crawl v3 (sau run_crawl_v3 --mode full):
1. Kiểm lại tệp ảnh pass trên đĩa.
2. Khử trùng NỘI BỘ: SHA-1 trùng tuyệt đối, pHash Hamming <= phash_hamming_threshold (giống crawl_v2).
3. Khử trùng CHÉO (chặt hơn, Hamming <= cross_phash_hamming_threshold):
   - với crawl_v2 (10.429 ảnh sạch, nay là tập dev) -> overlap_crawl_v2
   - với ảnh đã dùng khi huấn luyện có trên máy: Kaggle Fashion + Shopping100k -> overlap_catalog
     (ảnh Tiki dùng khi huấn luyện KHÔNG có trên máy nên không đối chiếu được — ghi rõ trong báo cáo).
   Ảnh bị loại được CHUYỂN vào data/crawl_v3/_quarantine/<lý_do>/ kèm log (không xóa).
4. Xuất reports/crawl_v3/metadata.jsonl (+ .csv), dataset_summary.md.
5. Mẫu duyệt nhãn tay: 300 ảnh nhãn ok phân tầng (thương hiệu × loại), seed 42
   -> reports/crawl_v3/label_audit/sample_300.csv (cột ok_type / ok_gender / ok_colour để người duyệt điền Y/N,
      sửa nhãn ở cột fix_*), contact sheet 6 tờ × 50 ảnh.
Chạy: python -m src.crawl.finalize_v3
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from .clean_and_dedup import hex_phash_to_uint64, load_catalog_hashes
from .common import QuarantineLogger, load_config, now_iso, read_jsonl
from .contact_sheet import render_contact_sheet
from .taxonomy_mapper_v3 import TaxonomyMapperV3

CRAWL_V2_META = Path("reports/crawl_v2/metadata.jsonl")
AUDIT_N = 300


def _popcount64(x: np.ndarray) -> np.ndarray:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)


def min_dist(u: int, arr: np.ndarray) -> int:
    if arr.size == 0:
        return 64
    return int(_popcount64(np.bitwise_xor(arr, np.uint64(u))).min())


def main() -> None:
    cfg = load_config("config.yaml")
    c3 = cfg["crawl_v3"]
    paths, q = c3["paths"], c3["quality_filter"]
    thr_in, thr_x = int(q["phash_hamming_threshold"]), int(q["cross_phash_hamming_threshold"])
    rep = Path(paths["reports_dir"])
    quarantine = QuarantineLogger(paths["quarantine_dir"], paths["quarantine_log_csv"])

    recs = [r for r in read_jsonl(paths["raw_state_file"]) if r.get("filter_flag") == "pass"]
    recs.sort(key=lambda r: r["crawl_id"])
    drops = Counter()
    alive = []
    for r in recs:
        if Path(r["local_path"]).exists():
            alive.append(r)
        else:
            drops["missing_file"] += 1

    # 2. nội bộ
    kept, sha_seen, ph_kept = [], set(), []
    for r in alive:
        u = hex_phash_to_uint64(r.get("phash", ""))
        reason = ""
        if r["sha1"] in sha_seen:
            reason = "dup_sha1"
        elif u is not None and ph_kept and min_dist(u, np.array(ph_kept, dtype=np.uint64)) <= thr_in:
            reason = "dup_phash"
        if reason:
            drops[reason] += 1
            quarantine.quarantine_existing_file(r["local_path"], r["crawl_id"], r["brand"], reason, "internal", r["sha1"], r["phash"])
            continue
        sha_seen.add(r["sha1"])
        if u is not None:
            ph_kept.append(u)
        kept.append(r)

    # 3. chéo
    v2 = [r for r in read_jsonl(CRAWL_V2_META)]
    v2_sha = {r["sha1"] for r in v2 if r.get("sha1")}
    v2_ph = np.array([u for u in (hex_phash_to_uint64(r.get("phash", "")) for r in v2) if u is not None], dtype=np.uint64)
    cat_sha, cat_ph, _ = load_catalog_hashes()
    final = []
    for r in kept:
        u = hex_phash_to_uint64(r.get("phash", ""))
        reason, detail = "", ""
        if r["sha1"] in v2_sha:
            reason, detail = "overlap_crawl_v2", "sha1"
        elif u is not None and (d := min_dist(u, v2_ph)) <= thr_x:
            reason, detail = "overlap_crawl_v2", f"phash_dist={d}"
        elif r["sha1"] in cat_sha:
            reason, detail = "overlap_catalog", "sha1"
        elif u is not None and (d := min_dist(u, cat_ph)) <= thr_x:
            reason, detail = "overlap_catalog", f"phash_dist={d}"
        if reason:
            drops[reason] += 1
            quarantine.quarantine_existing_file(r["local_path"], r["crawl_id"], r["brand"], reason, detail, r["sha1"], r["phash"])
            continue
        final.append(r)

    write_outputs(c3, relabel(final), dict(drops), len(recs))


def relabel(records):
    """Gán nhãn lại bằng TaxonomyMapperV3 hiện hành từ các trường gốc đã lưu (category_raw, product_name, color_raw,
    tags_raw, gender_hint) — giống hệt cách run_crawl_v3 gán lúc crawl."""
    m = TaxonomyMapperV3()
    out = []
    for r in records:
        art, src = m.map_category(r.get("category_raw", ""), r.get("product_name", ""))
        g = m.map_gender(category_raw=r.get("category_raw", ""), title_raw=r.get("product_name", ""),
                         tags_str=r.get("tags_raw", ""), site_default_gender=r.get("gender_hint", ""))
        col = m.map_color(r.get("color_raw", ""), r.get("product_name", ""))
        if src not in ("breadcrumb", "title"):
            src = "breadcrumb" if r.get("category_raw") else "title"
        out.append({**r, "articleType": art or "needs_review", "gender": g or "needs_review", "baseColour": col,
                    "label_source": src, "label_status": "ok" if (art and g) else "needs_review"})
    return out


def quarantine_counts(paths) -> dict:
    p = Path(paths["quarantine_log_csv"])
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return dict(Counter(r["reason"] for r in rows if r.get("original_path")))


def write_outputs(c3, final, drops, n_recs):
    paths, q = c3["paths"], c3["quality_filter"]
    thr_in, thr_x = int(q["phash_hamming_threshold"]), int(q["cross_phash_hamming_threshold"])
    rep = Path(paths["reports_dir"])
    v2 = read_jsonl(CRAWL_V2_META)
    recs = range(n_recs)
    # 4. metadata
    cols = ["crawl_id", "source", "brand", "product_url", "image_url", "local_path", "product_name", "category_raw",
            "articleType", "gender", "baseColour", "price", "label_source", "label_status", "crawled_at",
            "http_status", "sha1", "phash", "width", "height", "blur_score", "filter_flag",
            "color_raw", "tags_raw", "gender_hint"]
    with open(paths["metadata_jsonl"], "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps({k: r.get(k, "") for k in cols}, ensure_ascii=False) + "\n")
    with open(paths["metadata_csv"], "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(final)

    ok = [r for r in final if r["label_status"] == "ok"]
    v2_types = Counter(r["articleType"] for r in v2 if r.get("label_status") == "ok")
    t3 = Counter(r["articleType"] for r in ok)
    lines = [
        "# crawl_v3 — tập test ngoài miền mới", "",
        f"- Thời điểm: `{now_iso()}`. Chỉ gồm sản phẩm chưa có trong crawl_v2 / external_test (theo URL), "
        f"đã khử trùng nội bộ (SHA-1, pHash ≤ {thr_in}) và chéo với crawl_v2 + ảnh huấn luyện có trên máy (SHA-1, pHash ≤ {thr_x}).",
        f"- Ảnh pass sau crawl: {len(recs):,} → sạch: **{len(final):,}** (nhãn ok: **{len(ok):,}**, needs_review: {len(final) - len(ok):,}).",
        f"- Loại bỏ: `{dict(drops)}`.",
        "- Giới hạn: ảnh Tiki dùng khi huấn luyện checkpoint không có trên máy nên không đối chiếu trùng được.", "",
        "## Theo thương hiệu (nhãn ok)", "", "| Thương hiệu | Ảnh |", "|---|---:|",
    ] + [f"| {b} | {n} |" for b, n in Counter(r["brand"] for r in ok).most_common()] + [
        "", "## Theo loại (nhãn ok) và so với crawl_v2", "", "| articleType | crawl_v3 | crawl_v2 |", "|---|---:|---:|",
    ] + [f"| {t} | {n} | {v2_types.get(t, 0)} |" for t, n in t3.most_common()] + [
        "", f"- Loại MỚI so với crawl_v2: {sorted(set(t3) - set(v2_types)) or 'không có'}",
        f"- Có màu: {sum(1 for r in ok if r['baseColour'])}/{len(ok)} ({sum(1 for r in ok if r['baseColour']) / max(1, len(ok)):.1%})",
    ]
    (rep / "dataset_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 5. mẫu duyệt nhãn
    rng = random.Random(int(c3.get("seed", 42)))
    strata = defaultdict(list)
    for r in ok:
        strata[(r["brand"], r["articleType"])].append(r)
    for v in strata.values():
        rng.shuffle(v)
    sample, keys = [], sorted(strata)
    while len(sample) < min(AUDIT_N, len(ok)):
        progressed = False
        for k in keys:
            if strata[k] and len(sample) < AUDIT_N:
                sample.append(strata[k].pop())
                progressed = True
        if not progressed:
            break
    # Thứ tự duyệt: nhóm theo thương hiệu -> loại -> giới -> màu (stt trong CSV = số # trên contact sheet)
    sample.sort(key=lambda r: (r["brand"].lower(), r["articleType"], r["gender"], r["baseColour"], r["crawl_id"]))
    aud = rep / "label_audit"
    aud.mkdir(parents=True, exist_ok=True)
    from app.i18n_vi import ARTICLE_VI, COLOR_VI, GENDER_VI

    def vi(table, v):
        return table.get(v, v) if v else ""

    with open(aud / "sample_300.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        # Cột 1-15 để người duyệt đọc/điền (tiếng Việt); cột 16-20 là mã gốc để script đọc kết quả.
        w.writerow(["STT", "Tờ ảnh", "Mã ảnh", "Thương hiệu", "Tên sản phẩm", "Loại", "Giới tính", "Màu",
                    "Loại đúng? (Y/N)", "Giới tính đúng? (Y/N)", "Màu đúng? (Y/N)",
                    "Loại đúng là", "Giới tính đúng là", "Màu đúng là", "Ghi chú",
                    "Mã loại (EN)", "Mã giới tính (EN)", "Mã màu (EN)", "Đường dẫn ảnh", "Link sản phẩm"])
        for i, r in enumerate(sample):
            w.writerow([i + 1, i // 50 + 1, r["crawl_id"], r["brand"], r["product_name"],
                        vi(ARTICLE_VI, r["articleType"]), vi(GENDER_VI, r["gender"]), vi(COLOR_VI, r["baseColour"]),
                        "", "", "", "", "", "", "",
                        r["articleType"], r["gender"], r["baseColour"], r["local_path"], r["product_url"]])
    for s in range(0, len(sample), 50):
        render_contact_sheet([{**r, "crawl_id": f"#{i + 1} {r['crawl_id']}", "articleType": vi(ARTICLE_VI, r["articleType"]),
                               "gender": vi(GENDER_VI, r["gender"]), "baseColour": vi(COLOR_VI, r["baseColour"])}
                              for i, r in enumerate(sample) if s <= i < s + 50],
                             aud / f"sheet_{s // 50 + 1}.png", cols=5,
                             title=f"crawl_v3 duyệt nhãn — tờ {s // 50 + 1} (stt {s + 1}-{min(s + 50, len(sample))}) — "
                                   f"{sample[s]['brand']} → {sample[min(s + 49, len(sample) - 1)]['brand']}")
    print("\n".join(lines[:6]))
    print(f"Mẫu duyệt: {len(sample)} ảnh -> {aud}")


def main_relabel_only() -> None:
    """Chỉ gán nhãn lại metadata.jsonl hiện có (không khử trùng lại, không di chuyển ảnh) và sinh lại mẫu duyệt."""
    c3 = load_config("config.yaml")["crawl_v3"]
    paths = c3["paths"]
    final = read_jsonl(paths["metadata_jsonl"])
    n_recs = sum(1 for r in read_jsonl(paths["raw_state_file"]) if r.get("filter_flag") == "pass")
    write_outputs(c3, relabel(final), quarantine_counts(paths), n_recs)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--relabel-only", action="store_true")
    (main_relabel_only if ap.parse_args().relabel_only else main)()
