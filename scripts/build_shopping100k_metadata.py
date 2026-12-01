"""
Tạo reports/shopping100k_demo/metadata.jsonl từ data/Shopping100k (100.586 ảnh có sẵn trên máy) để đưa vào KHO DEMO.
Shopping100k là dữ liệu đã dùng khi huấn luyện (giống phần Myntra của reference_gallery) -> kho có bộ này chỉ để demo,
KHÔNG dùng cho số liệu đánh giá. Không dùng crawl_v3.

Nhãn:
- loại: theo thư mục (vd. Male/1_Coats -> Jackets; Female/4_Shirts_blouses -> Shirts), giới: Male/Female -> Men/Women.
- màu: Attributes/color.txt là mã số không kèm bảng giải nghĩa. Nghĩa từng mã được suy ra bằng cách đo màu trội trên
  30 ảnh mỗi mã (src/serve/colour_profile.py) và duyệt ảnh ghép 10 ảnh/mã (26/11/2026). Mã -1, 5, 9, 15 lẫn nhiều màu
  khác nhau -> để trống (không cộng điểm màu), không đoán.
Chạy: python scripts/build_shopping100k_metadata.py   (sau đó EVAL_NAME=shopping100k_demo scripts/build_crawl_v2_gallery.py)
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/Shopping100k"
OUT = ROOT / "reports/shopping100k_demo"

TYPE_OF = {
    "1_Coats": "Jackets", "2_Jackets": "Jackets", "3_Suits": "Suits", "4_Shirts": "Shirts", "4_Shirts_blouses": "Shirts",
    "5_T_shirts": "Tshirts", "5_T_shirts_tops": "Tshirts", "6_Jumpers": "Sweaters", "7_Shorts": "Shorts",
    "8_Trousers": "Trousers", "9_Jeans": "Jeans", "10_Swimming": "Swimwear", "11_Jumpsuits": "Jumpsuit",
    "12_Pyjamas": "Night suits", "13_Tracksuit_Bottoms": "Track Pants", "14_Tracksuit": "Tracksuits",
    "15_Skirts": "Skirts", "16_Dresses": "Dresses",
}
COLOUR_OF = {0: "Maroon", 1: "Black", 2: "White", 3: "Grey", 4: "Navy Blue", 6: "Pink", 7: "Blue", 8: "Blue",
             10: "Orange", 11: "Yellow", 12: "Red", 13: "Purple", 14: "Beige", 16: "Green", 17: "Grey", 18: "Multi"}
GENDER_OF = {"Male": "Men", "Female": "Women"}


def main() -> int:
    colours = {}
    for line in open(SRC / "Attributes/color.txt", encoding="utf-8"):
        p, c = line.split()
        colours[p] = int(c)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, miss = [], 0
    for i, (rel, code) in enumerate(sorted(colours.items())):
        g, folder, _ = rel.split("/", 2)
        f = SRC / "Images" / rel
        if not f.exists():
            miss += 1
            continue
        t = TYPE_OF[folder]
        rows.append({
            "crawl_id": f"s100k_{i:06d}", "source": "shopping100k", "brand": "Shopping100k",
            "local_path": str(f.relative_to(ROOT)).replace("\\", "/"), "product_name": f"{t} {GENDER_OF[g]}",
            "articleType": t, "gender": GENDER_OF[g], "baseColour": COLOUR_OF.get(code, ""), "colour_code": code,
            "label_source": "shopping100k_attributes", "label_status": "ok", "filter_flag": "pass",
        })
    with open(OUT / "metadata.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "ảnh; thiếu tệp:", miss)
    print("loại:", Counter(r["articleType"] for r in rows).most_common())
    print("màu:", Counter(r["baseColour"] or "(trống)" for r in rows).most_common())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
