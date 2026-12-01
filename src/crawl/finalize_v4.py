"""
Hoàn thiện Crawl v4 (biến thể màu, chỉ để bổ sung kho DEMO — không phải tập đánh giá):
1. Kiểm lại tệp ảnh pass trên đĩa.
2. Khử trùng NỘI BỘ: SHA-1 trùng tuyệt đối; pHash Hamming <= phash_hamming_threshold CHỈ khi cùng nhãn màu
   (pHash tính trên ảnh xám nên các biến thể màu của cùng một mẫu có pHash gần nhau — không được coi là trùng).
3. Khử trùng CHÉO (Hamming <= cross_phash_hamming_threshold, mọi màu): crawl_v2, crawl_v3 (tập test — tránh lộ
   đáp án khi lấy ảnh crawl_v3 làm truy vấn CIR) và ảnh huấn luyện có trên máy (Kaggle Fashion + Shopping100k).
   Ảnh bị loại được CHUYỂN vào data/crawl_v4/_quarantine/<lý_do>/ kèm log (không xóa).
4. Xuất reports/crawl_v4/metadata.jsonl (+ .csv) và dataset_summary.md (độ phủ tổ hợp loại/giới/màu trước/sau).
Chạy: python -m src.crawl.finalize_v4
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from .clean_and_dedup import hex_phash_to_uint64, load_catalog_hashes
from .common import QuarantineLogger, load_config, now_iso, read_jsonl
from .finalize_v3 import min_dist, relabel

OTHER_META = [Path("reports/crawl_v2/metadata.jsonl"), Path("reports/crawl_v3/metadata.jsonl")]
COLS = ["crawl_id", "source", "brand", "product_url", "image_url", "local_path", "product_name", "category_raw",
        "articleType", "gender", "baseColour", "price", "label_source", "label_status", "crawled_at",
        "http_status", "sha1", "phash", "width", "height", "blur_score", "filter_flag", "color_raw", "tags_raw", "gender_hint"]
GAP_TYPES = ["Tshirts", "Shirts", "Sweatshirts", "Jackets", "Sweaters", "Jeans", "Trousers", "Shorts", "Track Pants",
             "Dresses", "Skirts", "Tops", "Sports Shoes", "Casual Shoes", "Sandals", "Flip Flops", "Handbags",
             "Backpacks", "Caps", "Watches"]
GAP_COLOURS = ["Black", "White", "Grey", "Red", "Blue", "Navy Blue", "Green", "Yellow", "Pink", "Brown", "Beige",
               "Purple", "Orange"]


def gap_stats(items) -> dict:
    c = Counter((x.get("articleType"), x.get("gender"), x.get("baseColour")) for x in items)
    tot = empty = thin = 0
    for t in GAP_TYPES:
        for g in ("Men", "Women"):
            if sum(c[(t, g, cl)] + c[(t, "Unisex", cl)] for cl in GAP_COLOURS) < 30:
                continue
            for cl in GAP_COLOURS:
                n = c[(t, g, cl)] + c[(t, "Unisex", cl)]
                tot += 1
                empty += n == 0
                thin += n < 10
    return {"n_combos": tot, "empty": empty, "under_10": thin}


def main() -> None:
    c4 = load_config("config.yaml")["crawl_v4"]
    paths, q = c4["paths"], c4["quality_filter"]
    thr_in, thr_x = int(q["phash_hamming_threshold"]), int(q["cross_phash_hamming_threshold"])
    quarantine = QuarantineLogger(paths["quarantine_dir"], paths["quarantine_log_csv"])
    recs = sorted([r for r in read_jsonl(paths["raw_state_file"]) if r.get("filter_flag") == "pass"],
                  key=lambda r: r["crawl_id"])
    drops = Counter()
    alive = [r for r in recs if Path(r["local_path"]).exists()]
    drops["missing_file"] = len(recs) - len(alive)
    recs_l = relabel(alive)

    kept, sha_seen, ph_by_colour = [], set(), {}
    for r in recs_l:
        u = hex_phash_to_uint64(r.get("phash", ""))
        col = r.get("baseColour") or ""
        reason = ""
        if r["sha1"] in sha_seen:
            reason = "dup_sha1"
        elif u is not None and ph_by_colour.get(col) and min_dist(u, np.array(ph_by_colour[col], dtype=np.uint64)) <= thr_in:
            reason = "dup_phash_cung_mau"
        if reason:
            drops[reason] += 1
            quarantine.quarantine_existing_file(r["local_path"], r["crawl_id"], r["brand"], reason, "internal", r["sha1"], r["phash"])
            continue
        sha_seen.add(r["sha1"])
        if u is not None:
            ph_by_colour.setdefault(col, []).append(u)
        kept.append(r)

    others = [x for p in OTHER_META for x in read_jsonl(p)]
    o_sha = {x["sha1"] for x in others if x.get("sha1")}
    o_ph = np.array([u for u in (hex_phash_to_uint64(x.get("phash", "")) for x in others) if u is not None], dtype=np.uint64)
    cat_sha, cat_ph, _ = load_catalog_hashes()
    final = []
    for r in kept:
        u = hex_phash_to_uint64(r.get("phash", ""))
        reason, detail = "", ""
        if r["sha1"] in o_sha:
            reason, detail = "overlap_crawl_v2_v3", "sha1"
        elif u is not None and (d := min_dist(u, o_ph)) <= thr_x:
            reason, detail = "overlap_crawl_v2_v3", f"phash_dist={d}"
        elif r["sha1"] in cat_sha:
            reason, detail = "overlap_catalog", "sha1"
        elif u is not None and (d := min_dist(u, cat_ph)) <= thr_x:
            reason, detail = "overlap_catalog", f"phash_dist={d}"
        if reason:
            drops[reason] += 1
            quarantine.quarantine_existing_file(r["local_path"], r["crawl_id"], r["brand"], reason, detail, r["sha1"], r["phash"])
            continue
        final.append(r)

    with open(paths["metadata_jsonl"], "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps({k: r.get(k, "") for k in COLS}, ensure_ascii=False) + "\n")
    with open(paths["metadata_csv"], "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(final)

    ok = [r for r in final if r["label_status"] == "ok"]
    kho = json.load(open("index/reference_plus_crawl_gallery/id_map.json", encoding="utf-8"))
    before, after = gap_stats(kho), gap_stats(kho + ok)
    lines = [
        "# crawl_v4 — biến thể màu bổ sung kho demo", "",
        f"- Thời điểm: `{now_iso()}`. Mỗi ảnh là MỘT màu của một sản phẩm (ảnh gắn với biến thể màu trên trang).",
        "- Loại mọi sản phẩm đã có trong crawl_v2 / external_test / crawl_v3 (theo URL gốc) và khử trùng chéo "
        f"(SHA-1, pHash ≤ {thr_x}) với crawl_v2, crawl_v3 và ảnh huấn luyện có trên máy. KHÔNG dùng cho số liệu đánh giá.",
        f"- Ảnh pass sau crawl: {len(recs):,} → sạch: **{len(final):,}** (nhãn ok: **{len(ok):,}**).",
        f"- Loại bỏ: `{dict((k, v) for k, v in drops.items() if v)}`.",
        f"- Độ phủ tổ hợp (loại, giới, màu) thông dụng trong kho gộp: trống {before['empty']} → **{after['empty']}**, "
        f"dưới 10 sản phẩm {before['under_10']}/{before['n_combos']} → **{after['under_10']}/{after['n_combos']}**.",
        "", "## Theo thương hiệu (nhãn ok)", "", "| Thương hiệu | Ảnh |", "|---|---:|",
        *[f"| {b} | {n} |" for b, n in Counter(r["brand"] for r in ok).most_common()],
        "", "## Theo loại × màu (nhãn ok, 25 tổ hợp nhiều nhất)", "", "| Loại | Màu | Ảnh |", "|---|---|---:|",
        *[f"| {t} | {c or '(trống)'} | {n} |" for (t, c), n in Counter((r["articleType"], r["baseColour"]) for r in ok).most_common(25)],
    ]
    Path(paths["reports_dir"], "dataset_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:7]))


if __name__ == "__main__":
    main()
