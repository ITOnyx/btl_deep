"""Chọn ảnh đại diện cho 8 ô danh mục ở màn hình đầu (Pha 3b, Đợt 4). Không chọn tay.

Mỗi ô: (nhãn, câu tìm gửi qua router T2I, tập articleType). Câu tìm đã kiểm: parser v3 hiểu được và
_out_of_domain = False ("phụ kiện" bị coi là ngoài lĩnh vực nên thay bằng "thắt lưng").
Ảnh đại diện = sản phẩm crawl hoặc Myntra (không lấy Shopping100k), ảnh tồn tại, có cosine lớn nhất tới tâm
(trung bình vector ảnh đã chuẩn hóa) của mọi sản phẩm cùng tập articleType trong kho.
Đầu ra: app/assets/category_tiles.json (item_id + SHA-256 id_map của kho; app ẩn ô nếu hash lệch).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.display_names import id_map_sha256  # noqa: E402
from src.serve.taxonomy import get_taxonomy  # noqa: E402

TILES = [
    ("Áo", "áo", {"group": "Áo"}),
    ("Quần", "quần", {"types": {"Jeans", "Trousers"}}),
    ("Váy đầm", "váy đầm", {"types": {"Dresses"}}),
    ("Giày", "giày", {"group": "Giày"}),
    ("Túi xách", "túi xách", {"types": {"Handbags"}}),
    ("Đồng hồ", "đồng hồ", {"types": {"Watches"}}),
    ("Kính mắt", "kính mắt", {"types": {"Sunglasses"}}),
    ("Thắt lưng", "thắt lưng", {"types": {"Belts"}}),
]
EXCLUDE_SOURCES = {"shopping100k_demo_gallery"}


def _member(r: dict, rule: dict) -> bool:
    if "group" in rule:
        return get_taxonomy(r)[1] == rule["group"]
    return r.get("articleType") in rule["types"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", default="reference_plus_crawl_v4_s100k_gallery")
    a = ap.parse_args()
    idx = ROOT / "index" / a.gallery
    id_map = json.loads((idx / "id_map.json").read_text(encoding="utf-8"))
    emb = np.load(idx / "image_embeddings.npy").astype(np.float32)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    tiles = []
    for label, query, rule in TILES:
        members = np.array([i for i, r in enumerate(id_map) if _member(r, rule)])
        centre = emb[members].mean(axis=0)
        centre /= np.linalg.norm(centre)
        cand = [i for i in members if id_map[i].get("source_gallery") not in EXCLUDE_SOURCES
                and (ROOT / id_map[i]["path"]).is_file()]
        best = max(cand, key=lambda i: float(emb[i] @ centre))
        tiles.append({"label": label, "query": query, "item_id": str(id_map[best]["item_id"]),
                      "n_members": int(len(members)), "cosine_to_centre": round(float(emb[best] @ centre), 4)})
        print(label, tiles[-1])
    out = ROOT / "app" / "assets" / "category_tiles.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"gallery": a.gallery, "id_map_sha256": id_map_sha256(idx),
                               "created": dt.datetime.now().isoformat(timespec="seconds"),
                               "script": "scripts/build_category_tiles.py", "tiles": tiles},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
