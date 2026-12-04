"""Chạy thử khô 6 nhiệm vụ của 03c trên kho mặc định, phần dữ liệu (Pha 3b, kiểm tra khả thi).

Gọi đúng đường đi của trang người dùng: route() -> run_search() -> enrich(display_meta) -> user_filter_options /
quick_options / history_add. Kiểm thuộc tính thật (loại, giới, màu, thương hiệu, URL) thay vì đọc tên trên thẻ.
Không sửa app hay config_id. Phần giao diện (bấm nút thật) ở scripts/dry_run_usability.mjs.
Kiểm URL cửa hàng (NV5) chạy riêng bằng --check-urls (cần mạng; GET, User-Agent trình duyệt chung).

Đầu ra: reports/hoan_thien/data/usability_dry_run_data.json
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GALLERY = "reference_plus_crawl_v4_s100k_gallery"
IMG = ROOT / "data" / "fashion-dataset" / "images" / "15970.jpg"
# "màu xanh" trong tiếng Việt có thể là xanh dương hoặc xanh lá: chấp nhận mọi nhãn họ xanh
XANH = {"Blue", "Navy Blue", "Teal", "Turquoise Blue", "Green", "Sea Green", "Olive", "Lime Green", "Fluorescent Green"}
NV = {1: "áo sơ mi nam màu xanh", 2: "váy đầm", 5: "áo polo Aristino"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-urls", action="store_true")
    a = ap.parse_args()
    from PIL import Image

    from app.components.home import HISTORY_MAX, history_add, history_label, load_tiles  # noqa: F401
    from app.components.modify_dialog import quick_options
    from app.components.result_grid import real_brand, user_filter_options
    from app.display_names import enrich, load_display_meta
    from app.engine_service import AppSearchService
    from app.search_router import PAGE_STEP, route, run_search
    from src.serve.taxonomy import get_taxonomy

    log = Path(tempfile.gettempdir()) / "dry_run_usability.jsonl"
    svc = AppSearchService(index_dir=f"index/{GALLERY}", config_path="config.yaml")
    meta = load_display_meta(ROOT, GALLERY)

    def search(**kw):
        img = kw.pop("_img", None)
        out = run_search(svc, route(**kw), img, gallery=GALLERY, log_path=log)
        enrich(out.results, meta)
        if out.query_match:
            enrich([out.query_match], meta)
        return out

    res = {"gallery": GALLERY, "script": "scripts/dry_run_usability.py"}

    # NV1
    o = search(text=NV[1])
    first20 = o.results[:PAGE_STEP]
    ok = [r for r in first20 if r.get("articleType") == "Shirts" and r.get("gender") == "Men" and r.get("baseColour") in XANH]
    res["NV1"] = {"query": NV[1], "n_results": len(o.results), "out_of_domain_hint": o.out_of_domain,
                  "match_in_first20": len(ok), "first_match_rank": ok[0]["rank"] if ok else None,
                  "colours_first20": dict(Counter(r.get("baseColour") for r in first20)),
                  "feasible": bool(ok)}

    # NV2 (ô danh mục "Váy đầm" gửi đúng câu "váy đầm")
    tiles = {t["label"]: t["query"] for t in json.loads((ROOT / "app" / "assets" / "category_tiles.json").read_text(encoding="utf-8"))["tiles"]}
    o = search(text=NV[2])
    brands = user_filter_options(o.results).get("brand", [])
    ivy = dict(brands).get("IVY moda", 0)
    res["NV2"] = {"query": NV[2], "tile_query": tiles.get("Váy đầm"), "tile_same_as_typed": tiles.get("Váy đầm") == NV[2],
                  "brand_pills": brands, "ivy_moda_count": ivy,
                  "ivy_items_are_dresses": sum(1 for r in o.results if real_brand(r) == "IVY moda" and get_taxonomy(r)[1] == "Đầm & Trang phục truyền thống"),
                  "feasible": ivy > 0}

    # NV3
    with Image.open(IMG) as im:
        img = im.convert("RGB")
    o3 = search(has_image=True, _img=img)
    qm = o3.query_match
    res["NV3"] = {"image": str(IMG.relative_to(ROOT)), "query_match": qm and {k: qm.get(k) for k in ("item_id", "display_name_vi", "brand", "baseColour")},
                  "image_not_fashion": o3.image_not_fashion, "n_results": len(o3.results), "feasible": qm is not None and not o3.image_not_fashion}

    # NV4: "Mẫu này nhưng…" trên thẻ đầu của NV3 (và trên sản phẩm trùng, qua hộp chi tiết)
    from app.components.modify_dialog import parser_safe_colours, supply_counter
    counts = supply_counter.__wrapped__(GALLERY, svc.id_map) if hasattr(supply_counter, "__wrapped__") else Counter(
        (get_taxonomy(m)[2], m.get("gender"), m.get("baseColour")) for m in svc.id_map)
    safe = parser_safe_colours.__wrapped__() if hasattr(parser_safe_colours, "__wrapped__") else parser_safe_colours()
    nv4 = {}
    for label, item in (("first_card", o3.results[0]), ("matched_item", qm)):
        if not item:
            continue
        colours, genders = quick_options(item, counts, safe)
        has_den = any(lbl == "Đen" for lbl, _ in colours)
        o = search(action="modify", item_id=str(item["item_id"]), text="nhưng màu đen")
        black10 = [r for r in o.results[:10] if r.get("baseColour") == "Black"]
        same_type10 = [r for r in black10 if get_taxonomy(r)[2] == get_taxonomy(item)[2] and r.get("gender") == item.get("gender")]
        nv4[label] = {"item_id": str(item["item_id"]), "item": item.get("display_name_vi"), "colour_buttons": [c for c, _ in colours],
                      "has_den_button": has_den, "black_in_top10": len(black10), "black_same_type_gender_in_top10": len(same_type10),
                      "colours_top10": dict(Counter(r.get("baseColour") for r in o.results[:10]))}
    shirt_type = get_taxonomy({"articleType": "Shirts"})[2]
    nv4["store_has_black_men_shirts"] = sum(n for (t, g, c), n in counts.items() if t == shirt_type and g == "Men" and c == "Black")
    nv4["feasible"] = all(v["has_den_button"] and v["black_same_type_gender_in_top10"] > 0 for k, v in nv4.items() if isinstance(v, dict))
    res["NV4"] = nv4

    # NV5
    o = search(text=NV[5])
    brands = dict(user_filter_options(o.results).get("brand", []))
    ari = [r for r in o.results if real_brand(r) == "Aristino"]
    ari_url = [r for r in ari if r.get("shop_url")]
    res["NV5"] = {"query": NV[5], "aristino_pill_count": brands.get("Aristino", 0),
                  "aristino_with_url": len(ari_url), "aristino_polo_with_url": sum("polo" in (r.get("full_name_vi") or "").lower() for r in ari_url),
                  "first_aristino_rank": ari[0]["rank"] if ari else None,
                  "sample_urls": [r["shop_url"] for r in ari_url[:5]], "feasible": len(ari_url) > 0}
    if a.check_urls:
        checks = []
        for u in res["NV5"]["sample_urls"]:
            try:
                req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
                with urllib.request.urlopen(req, timeout=20) as r:
                    checks.append({"url": u, "status": r.status, "final_url": r.geturl()})
            except Exception as e:  # noqa: BLE001
                checks.append({"url": u, "status": getattr(e, "code", None), "error": type(e).__name__ + ": " + str(e)[:120]})
        res["NV5"]["url_checks"] = checks
        res["NV5"]["urls_ok"] = sum(c.get("status") == 200 for c in checks)
    else:
        res["NV5"]["url_checks"] = "CHƯA KIỂM TRA (chạy lại với --check-urls khi có mạng)"

    # NV6: mô phỏng lịch sử theo đúng các yêu cầu trang gửi khi làm NV1–5 theo cách ngắn nhất
    seq = [({"text": NV[1]}, f"Kết quả cho “{NV[1]}”"), ({"text": NV[2]}, ""), ({"text": "", "use_image": True}, ""),
           ({"action": "modify", "item_id": "x", "text": "nhưng màu đen"}, "“Áo sơ mi …”, nhưng màu đen"), ({"text": NV[5]}, "")]
    h = []
    for req, head in seq:
        lbl = history_label(req, head)
        if lbl:
            h = history_add(h, lbl, req)
    labels = [x["label"] for x in h]
    res["NV6"] = {"history_after_nv1_5": labels, "nv1_present": NV[1] in labels, "slots_used": len(labels),
                  "extra_searches_before_nv1_drops": 1 + HISTORY_MAX - len(labels),
                  "feasible": NV[1] in labels}
    out = ROOT / "reports" / "hoan_thien" / "data" / "usability_dry_run_data.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
