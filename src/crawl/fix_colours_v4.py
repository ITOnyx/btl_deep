"""
Sửa nhãn màu crawl_v4 từ tên biến thể (color_raw), ghi đè reports/crawl_v4/metadata.{jsonl,csv}; nhãn cũ giữ ở
cột baseColour_mapper.
  1. Tên nhiều màu ("Đỏ hoa trắng", "Đen phối trắng", "Xanh/Trắng"): lấy MÀU ĐỨNG ĐẦU.
  2. "xanh" không kèm chữ phân biệt (dương, navy, lá, rêu, ...): chọn Blue hoặc Green theo màu đo trên ảnh
     (src/serve/colour_profile.py, vùng theo nhóm sản phẩm).
Duyệt mắt 24 ảnh ngẫu nhiên trước khi sửa: 20/24 nhãn đúng; 4 sai đều thuộc hai kiểu trên.
Chạy: python -m src.crawl.fix_colours_v4
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter

if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.serve.colour_profile import FAM_IDX, compute_profile, region_for

from .common import load_config
from .finalize_v4 import COLS
from .taxonomy_mapper_v3 import TaxonomyMapperV3

_SPLIT = re.compile(r"\s+(?:hoa|phối|phoi|kẻ|ke|sọc|soc|họa tiết|hoạ tiết|in|viền|vien|mix|và|va|&)\s+|[/,+&\-|]")
_XANH = re.compile(r"\bxanh\b", re.I)
_BLUE_Q = re.compile(r"(dương|duong|navy|biển|bien|da trời|da troi|coban|cobalt|denim|jean|than|tím than|baby|blue)", re.I)
_GREEN_Q = re.compile(r"(lá|la cay|lá cây|rêu|reu|olive|ô liu|bơ|bo|mint|ngọc|ngoc|lục|luc|cốm|com|chuối|green|tùng|tung|rừng|rung)", re.I)


def fixed_colour(mapper: TaxonomyMapperV3, rec: dict) -> tuple:
    raw = (rec.get("color_raw") or "").strip()
    old = rec.get("baseColour") or ""
    if not raw:
        return old, ""
    first = _SPLIT.split(raw, maxsplit=1)[0].strip() or raw
    new = mapper.map_color(first, "") or old
    why = "màu đầu" if new != old else ""
    if _XANH.search(first) and not _BLUE_Q.search(first) and not _GREEN_Q.search(first):
        prof = compute_profile(rec["local_path"], region_for(rec))
        if prof.sum() > 0:
            new = "Green" if prof[FAM_IDX["green"]] > prof[FAM_IDX["blue"]] else "Blue"
            why = "xanh theo ảnh"
    elif _XANH.search(first) and _GREEN_Q.search(first) and not _BLUE_Q.search(first) and new in ("Blue", "Navy Blue", ""):
        new, why = "Green", "xanh lá/rêu"
    return new, (why if new != old else "")


def main() -> None:
    paths = load_config("config.yaml")["crawl_v4"]["paths"]
    rows = [json.loads(line) for line in open(paths["metadata_jsonl"], encoding="utf-8")]
    m = TaxonomyMapperV3()
    changes = Counter()
    for r in rows:
        r.setdefault("baseColour_mapper", r.get("baseColour", ""))
        new, why = fixed_colour(m, {**r, "baseColour": r["baseColour_mapper"]})
        r["baseColour"] = new
        if why:
            changes[why] += 1
    cols = COLS + ["baseColour_mapper"]
    with open(paths["metadata_jsonl"], "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r.get(k, "") for k in cols}, ensure_ascii=False) + "\n")
    with open(paths["metadata_csv"], "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} bản ghi, đổi nhãn màu: {dict(changes)}")


if __name__ == "__main__":
    main()
