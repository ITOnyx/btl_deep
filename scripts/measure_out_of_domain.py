"""Pha 3b, mục A: tỷ lệ báo nhầm "ngoài lĩnh vực" trước khi cho trang người dùng ẩn lưới kết quả (V8).

1. Câu chữ: hàm app.tabs.text_to_image._out_of_domain (đúng hàm router dùng) với parser v3 của cfg_v5_11,
   phân tích câu thô như engine (search_text_to_image: parser_v3.parse(query_text)). Không cần mô hình.
   - toàn bộ câu eval/crawl_v2_dev_t2i_queries.json (template + title). Không tìm thấy bộ nào tên "Q5" trong repo;
     100 câu "title" (tên sản phẩm lấy từ trang các thương hiệu) là bộ gần nhất với "truy vấn thương hiệu".
   - 20 câu thời trang không chứa từ chỉ loại, TỰ VIẾT cho phép đo này (FASHION_NO_TYPE).
   - 10 câu không thuộc thời trang, TỰ VIẾT, chỉ để tham khảo khả năng nhận ra câu lạ (NON_FASHION).
2. Ảnh: ngưỡng FASHION_MIN_TOP1_COSINE_BY_GALLERY của engine (ảnh có cosine top-1 < ngưỡng -> "không phải thời trang"),
   trên các ảnh crawl_v2_dev có trong kho mặc định; vector ảnh lấy từ image_embeddings.npy của kho (SigLIP2, đã qua
   Hash Guard), bỏ chính sản phẩm đó khỏi kho để mô phỏng ảnh người dùng chưa có trong kho.
Quy tắc người dùng đặt: tỷ lệ báo nhầm trên câu/ảnh thời trang > 2% thì KHÔNG ẩn lưới (chỉ hiện gợi ý phía trên).

Đợt 03c (B2): thêm tỷ lệ HIỆN MẸO thật trên trang người dùng = app.search_router.show_type_tip (cờ _out_of_domain
VÀ câu không nêu thương hiệu của src/brands_v2.json hay của kho mặc định). Cờ cũ vẫn ghi để so sánh.
Bộ "Q5" (150 câu thương hiệu, Pha 3e) không tìm thấy; các chỗ đã tìm ghi ở Q5_SEARCHED.

Đầu ra: reports/hoan_thien/data/out_of_domain_rates.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FASHION_NO_TYPE = [  # tự viết: câu thời trang không có từ chỉ loại sản phẩm
    "Aristino", "Biti's", "Juno", "YaMe", "IVY moda", "đồ đi biển", "outfit đi chơi", "đồ công sở nữ",
    "đồ đi tiệc", "đồ tập gym nam", "trang phục dạo phố", "đồ mặc nhà", "phong cách vintage", "đồ thể thao nữ",
    "set đồ đi du lịch", "mặc gì đi đám cưới", "đồ cho bé trai", "outfit mùa hè", "đồ len mùa đông", "do di lam cho nam",
]
NON_FASHION = [  # tự viết: câu không thuộc thời trang (tham khảo)
    "thời tiết hôm nay thế nào", "công thức nấu phở bò", "giá vàng hôm nay", "lịch thi đấu bóng đá",
    "cách học tiếng anh", "máy giặt tiết kiệm điện", "điện thoại pin trâu", "vé máy bay đi đà nẵng",
    "sách lập trình python", "nồi chiên không dầu",
]
THRESHOLD_PCT = 2.0
Q5_SEARCHED = [  # 04/12/2026: tìm theo tên tệp (brand, q5, thuong_hieu, heldout) và nội dung (Q5, brand_quer, "truy vấn thương hiệu")
    "eval/ (66 tệp; eval/test_queries_heldout_v2.json có 151 câu, secondary.kind chỉ gồm season/usage/None, không có câu thương hiệu)",
    "reports/phase3/phase3e/ (thư mục rỗng), reports/phase3/phase3g/ (rỗng), reports/_archive/ (rỗng)",
    "reports/phase5c/heldout_v2_worksheet.{csv,md}, results/domain_eval_heldout.csv, scripts/*heldout*.py",
    "toàn repo trừ data/ và .venv*: không có tệp tên chứa brand/q5/thuong_hieu ngoài src/brands_v2.json",
]


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def text_part(gallery: str) -> dict:
    from app.display_names import load_display_meta
    from app.search_router import EXCLUDED_BRANDS, build_brand_set, file_brands, show_type_tip
    from app.tabs.text_to_image import _out_of_domain
    from src.serve.parser_v3 import VietnameseQueryParserV3

    parser = VietnameseQueryParserV3()
    meta = load_display_meta(ROOT, gallery)
    kho = build_brand_set({e["brand"] for e in meta.values() if e.get("brand")})
    flag = lambda q: bool(_out_of_domain(q, parser.parse(q), "cfg_v5_11"))  # noqa: E731
    tip = lambda q: bool(show_type_tip(q, parser.parse(q), "cfg_v5_11", kho))  # noqa: E731
    dev = json.loads((ROOT / "eval" / "crawl_v2_dev_t2i_queries.json").read_text(encoding="utf-8"))["queries"]
    out = {}
    for name, qs in (("crawl_v2_dev_template", [q["query"] for q in dev if q["kind"] == "template"]),
                     ("crawl_v2_dev_title", [q["query"] for q in dev if q["kind"] == "title"]),
                     ("self_written_fashion_no_type", FASHION_NO_TYPE)):
        flagged = [q for q in qs if flag(q)]
        tipped = [q for q in qs if tip(q)]
        out[name] = {"n": len(qs), "n_flagged": len(flagged), "false_positive_pct": round(100 * len(flagged) / len(qs), 2),
                     "flagged": flagged, "n_tip_shown": len(tipped),
                     "tip_shown_pct": round(100 * len(tipped) / len(qs), 2), "tip_shown": tipped}
    allq = [q["query"] for q in dev] + FASHION_NO_TYPE
    n_fp = sum(flag(q) for q in allq)
    n_tip = sum(tip(q) for q in allq)
    out["all_fashion"] = {"n": len(allq), "n_flagged": n_fp, "false_positive_pct": round(100 * n_fp / len(allq), 2),
                          "n_tip_shown": n_tip, "tip_shown_pct": round(100 * n_tip / len(allq), 2)}
    nf = [q for q in NON_FASHION if flag(q)]
    nt = [q for q in NON_FASHION if tip(q)]
    out["self_written_non_fashion_reference"] = {"n": len(NON_FASHION), "n_flagged": len(nf),
                                                 "flagged_pct": round(100 * len(nf) / len(NON_FASHION), 2),
                                                 "not_flagged": [q for q in NON_FASHION if q not in nf],
                                                 "n_tip_shown": len(nt),
                                                 "tip_shown_pct": round(100 * len(nt) / len(NON_FASHION), 2),
                                                 "tip_not_shown": [q for q in NON_FASHION if q not in nt]}
    out["q5_brand_set"] = {"found": False, "searched": Q5_SEARCHED}
    out["brand_sources"] = {"brands_v2_json": f"src/brands_v2.json ({len(file_brands())} tên sau lọc)",
                            "gallery_brands": f"thương hiệu thật trong display_meta của {gallery}: {len(kho)} tên",
                            "excluded_brands": sorted(EXCLUDED_BRANDS)}
    return out


def image_part(gallery: str) -> dict:
    from app.engine_service import FASHION_MIN_TOP1_COSINE, FASHION_MIN_TOP1_COSINE_BY_GALLERY

    thr = FASHION_MIN_TOP1_COSINE_BY_GALLERY.get(gallery, FASHION_MIN_TOP1_COSINE)
    idx_dir = ROOT / "index" / gallery
    id_map = json.loads((idx_dir / "id_map.json").read_text(encoding="utf-8"))
    emb = np.load(idx_dir / "image_embeddings.npy").astype(np.float32)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    q_idx = np.array([i for i, r in enumerate(id_map) if r.get("source_gallery") == "crawl_v2_dev_gallery"])
    top1 = np.empty(len(q_idx), dtype=np.float32)
    for s in range(0, len(q_idx), 256):
        part = q_idx[s:s + 256]
        sims = emb[part] @ emb.T
        sims[np.arange(len(part)), part] = -np.inf  # bỏ chính sản phẩm đó
        top1[s:s + 256] = sims.max(axis=1)
    n_fp = int((top1 < thr).sum())
    return {"gallery": gallery, "threshold": thr, "n_images": int(len(q_idx)), "n_flagged": n_fp,
            "false_positive_pct": round(100 * n_fp / len(q_idx), 2),
            "top1_cosine_quantiles": {str(q): round(float(np.quantile(top1, q)), 4) for q in (0.01, 0.05, 0.5)},
            "note": "ảnh crawl_v2_dev (thời trang thật) có trong kho mặc định; bỏ chính nó khỏi kho khi tìm top-1"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", default="reference_plus_crawl_v4_s100k_gallery")
    a = ap.parse_args()
    t = text_part(a.gallery)
    im = image_part(a.gallery)
    res = {
        "created": dt.datetime.now().isoformat(timespec="seconds"), "commit": _commit(), "seed": 42,
        "script": "scripts/measure_out_of_domain.py", "rule_threshold_pct": THRESHOLD_PCT,
        "text": t, "image": im,
        "decision": {
            "text_hide_grid": t["all_fashion"]["false_positive_pct"] <= THRESHOLD_PCT,
            "text_tip_only_never_hide": True,
            "image_hide_grid": im["false_positive_pct"] <= THRESHOLD_PCT,
        },
    }
    out = ROOT / "reports" / "hoan_thien" / "data" / "out_of_domain_rates.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: (v if k != "text" else {n: {kk: vv for kk, vv in d.items() if kk != "flagged"} for n, d in v.items()})
                      for k, v in res.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
