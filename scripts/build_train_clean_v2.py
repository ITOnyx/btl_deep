"""
Dựng annotations/train_clean_v2.jsonl từ train_clean.jsonl của merged_dataset (không sửa file gốc, không đụng val/test).

Vì sao: câu mô tả huấn luyện hiện ghép từ nhãn nên 83% ảnh Myntra và 77% ảnh Shopping100k có câu 'query' trùng hệt
ảnh khác -> mô hình không có thông tin để phân biệt từng sản phẩm. Thay đổi:
  1. Myntra: thêm captions["name"] = "<query>. Tên gốc: <title_en>" (tên sản phẩm gốc có thương hiệu, kiểu dáng;
     trùng 38% thay vì 83%). Cùng dạng với dense_captions_catalog.json mà dự án đã dùng.
  2. semantic_cluster_id kết thúc bằng "::nan" (ảnh Shopping100k thiếu màu) -> "::unknown" để sampler không gom
     chúng thành một cụm giả "màu nan".
Mọi trường khác giữ nguyên từng byte giá trị.

Chạy: python scripts/build_train_clean_v2.py --annot D:/Download/Hoc_sau_ver4_merged_dataset/Hoc_sau_ver4/data/merged_dataset/annotations
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def ok(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v)) and str(v).strip().lower() not in ("", "nan", "none", "na")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annot", required=True)
    a = ap.parse_args()
    src = Path(a.annot) / "train_clean.jsonl"
    dst = Path(a.annot) / "train_clean_v2.jsonl"
    if dst.exists():
        raise SystemExit(f"{dst} đã tồn tại — xóa thủ công nếu muốn dựng lại.")

    stats = Counter()
    before, after = Counter(), Counter()
    n = 0
    with open(src, encoding="utf-8") as fi, open(dst, "w", encoding="utf-8", newline="\n") as fo:
        for line in fi:
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            caps = r.get("captions") or {}
            q = (caps.get("query") or r.get("title") or "").strip()
            before[(r["source"], q.lower())] += 1
            if r["source"] == "fashion" and ok(r.get("title_en")):
                caps["name"] = f"{q}. Tên gốc: {r['title_en'].strip()}"[:240]
                r["captions"] = caps
                stats["myntra_name_added"] += 1
                after[(r["source"], caps["name"].lower())] += 1
            else:
                after[(r["source"], q.lower())] += 1
            sc = r.get("semantic_cluster_id")
            if isinstance(sc, str) and sc.endswith("::nan"):
                r["semantic_cluster_id"] = sc[:-5] + "::unknown"
                stats["cluster_nan_renamed"] += 1
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")

    def dup_rate(c: Counter, source: str) -> float:
        tot = sum(v for (s, _), v in c.items() if s == source)
        return sum(v for (s, _), v in c.items() if s == source and v > 1) / max(1, tot)

    print(f"{n} dòng -> {dst}")
    print(dict(stats))
    print(f"Myntra: ảnh có câu trùng ảnh khác {dup_rate(before, 'fashion'):.0%} (query) -> {dup_rate(after, 'fashion'):.0%} (name)")
    print("sha256:", hashlib.sha256(dst.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
