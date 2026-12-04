"""Pha 3b, Bước 3: router không đổi kết quả của engine (hồi quy) + V5 tên phân biệt trước/sau.

1. Hồi quy (30 truy vấn crawl_v2_dev, seed 42, kho mặc định): top-10 của router (route(..., k=10) + run_search)
   so với đúng lời gọi engine của 4 tab cũ (app/tabs/*.py) với thanh bên mặc định ("Tốt nhất" = DEFAULT_T2I_CONFIG /
   DEFAULT_CIR_CONFIG, top_k = 10), và của "tìm tương tự" cũ (search_similar_by_item, top_k = 10).
   Ảnh→Ảnh: router cố ý khác (V7 bỏ sản phẩm trùng ảnh tải lên, cosine >= 0,995, rồi lấy thêm cho đủ 10), nên so
   router với danh sách cũ ĐÃ bỏ ảnh trùng; số truy vấn có ảnh trùng bị bỏ được ghi riêng.
2. V5: trong top-10 của mỗi câu T2I dev (204 câu), tỷ lệ tên khác nhau = số tên phân biệt / 10, với tên cũ
   (product_name_vi: loại + giới + màu) và tên mới (display_meta).
Đầu ra: reports/hoan_thien/data/router_regression.json
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GALLERY = "reference_plus_crawl_v4_s100k_gallery"
N = 30
SEED = 42


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def ids(results, n=10):
    return [str(r["item_id"]) for r in results[:n]]


def main() -> None:
    from PIL import Image

    from app.display_names import enrich, load_display_meta
    from app.engine_service import DEFAULT_CIR_CONFIG, DEFAULT_T2I_CONFIG, AppSearchService
    from app.i18n_vi import product_name_vi
    from app.search_router import route, run_search, split_query_match

    log = Path(tempfile.gettempdir()) / "router_regression.jsonl"
    svc = AppSearchService(index_dir=f"index/{GALLERY}", config_path="config.yaml")
    rnd = random.Random(SEED)
    t2i_all = json.loads((ROOT / "eval" / "crawl_v2_dev_t2i_queries.json").read_text(encoding="utf-8"))["queries"]
    pairs = [p for p in json.loads((ROOT / "eval" / "crawl_v2_dev_cir_pairs.json").read_text(encoding="utf-8"))["pairs"]
             if svc.item_details(p["ref_product_id"]) is not None]
    t2i = rnd.sample(t2i_all, N)
    cir = rnd.sample(pairs, N)

    def img(pid):
        with Image.open(svc.item_image_path(pid)) as im:
            return im.convert("RGB")

    rows = {s: {"n": 0, "identical": 0, "mismatch": []} for s in
            ("text_to_image", "image_to_image", "similar", "cir_catalog", "cir_upload")}

    def record(stream, qid, new, old):
        r = rows[stream]
        r["n"] += 1
        if new == old:
            r["identical"] += 1
        else:
            r["mismatch"].append({"id": qid, "router": new, "old": old})

    for q in t2i:
        old, _, _ = svc.search_text_to_image(query_text=q["query"], config_id=DEFAULT_T2I_CONFIG, top_k=10)
        new = run_search(svc, route(text=q["query"], k=10), gallery=GALLERY, log_path=log).results
        record("text_to_image", q["id"], ids(new), ids(old))
    i2i_dups = 0
    for p in cir:
        pid, mod, im = p["ref_product_id"], p["modifier_vi"], img(p["ref_product_id"])
        old, _ = svc.search_image_to_image(image_input=im, top_k=15)
        old_rest, match = split_query_match(old)
        i2i_dups += match is not None
        new = run_search(svc, route(has_image=True, k=10), im, gallery=GALLERY, log_path=log)
        record("image_to_image", p["id"], ids(new.results), ids(old_rest))
        old, _ = svc.search_similar_by_item(pid, top_k=10)
        new = run_search(svc, route(action="similar", item_id=pid, k=10), gallery=GALLERY, log_path=log).results
        record("similar", p["id"], ids(new), ids(old))
        old, _, _ = svc.search_cir_catalog(product_id=pid, modifier_text=mod, config_id=DEFAULT_CIR_CONFIG, top_k=10)
        new = run_search(svc, route(action="modify", item_id=pid, text=mod, k=10), gallery=GALLERY, log_path=log).results
        record("cir_catalog", p["id"], ids(new), ids(old))
        old, _, _ = svc.search_cir_upload(uploaded_image=im, modifier_text=mod, config_id=DEFAULT_CIR_CONFIG, top_k=10)
        new = run_search(svc, route(has_image=True, text=mod, k=10), im, gallery=GALLERY, log_path=log).results
        record("cir_upload", p["id"], ids(new), ids(old))

    # V5: tên phân biệt trong top-10 (204 câu T2I dev)
    meta = load_display_meta(ROOT, GALLERY)
    old_r, new_r = [], []
    for q in t2i_all:
        res = run_search(svc, route(text=q["query"], k=10), gallery=GALLERY, log_path=log).results
        old_names = [product_name_vi(r) for r in res]
        enrich(res, meta)
        new_names = [r.get("display_name_vi") or product_name_vi(r) for r in res]
        old_r.append(len(set(old_names)) / max(1, len(res)))
        new_r.append(len(set(new_names)) / max(1, len(res)))
    v5 = {"n_queries": len(t2i_all), "distinct_name_ratio_old": round(sum(old_r) / len(old_r), 4),
          "distinct_name_ratio_new": round(sum(new_r) / len(new_r), 4),
          "queries_all_10_names_distinct_old": sum(x == 1.0 for x in old_r),
          "queries_all_10_names_distinct_new": sum(x == 1.0 for x in new_r)}
    out = {"created": __import__("datetime").datetime.now().isoformat(timespec="seconds"), "commit": _commit(),
           "script": "scripts/check_router_regression.py", "gallery": GALLERY, "seed": SEED, "n_per_stream": N,
           "configs": {"t2i": DEFAULT_T2I_CONFIG, "cir": DEFAULT_CIR_CONFIG},
           "regression_top10": {s: {**r, "identical_rate": round(r["identical"] / max(1, r["n"]), 4)} for s, r in rows.items()},
           "i2i_queries_with_gallery_duplicate_removed": i2i_dups, "v5_distinct_names": v5}
    path = ROOT / "reports" / "hoan_thien" / "data" / "router_regression.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for s, r in out["regression_top10"].items():
        print(f"{s:15s} {r['identical']}/{r['n']} trùng khít")
    print("I2I có ảnh trùng kho bị bỏ:", i2i_dups, "| V5:", v5)
    print("->", path)


if __name__ == "__main__":
    main()
