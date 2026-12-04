"""
Giao thức đánh giá benchmark (Pha 4) — dựng danh sách gallery, truy vấn và ảnh đúng từ dữ liệu đã tải.

Fashion200K (giao thức của dự án, không phải giao thức công bố):
  * gallery: mọi ảnh test tải được (status ok trong download_status.csv), mã sản phẩm = thư mục chứa ảnh.
  * Text→Ảnh: mô tả chuẩn hóa (chữ thường, gộp khoảng trắng) -> một truy vấn; ảnh đúng = mọi ảnh gallery có
    mô tả trùng khít. Các mô tả trùng được gộp thành một truy vấn.
  * Ảnh→Ảnh (dự phòng cho DeepFashion, không theo giao thức chuẩn DeepFashion): mỗi ảnh của sản phẩm có >= 2 ảnh
    tải được là một truy vấn; ảnh đúng = các ảnh khác cùng mã sản phẩm; bỏ chính ảnh truy vấn khỏi kết quả.

FashionIQ (split val; split test không có ảnh đích):
  * gallery mỗi loại = mọi ảnh trong split.<loại>.val.json tải được.
  * cặp bị bỏ nếu thiếu ảnh tham chiếu hoặc ảnh đích.
  * câu truy vấn = ghép 2 câu chỉnh sửa theo CLIP4Cir (validate.py, generate_fiq_val_predictions):
    f"{c1.strip('.?, ').capitalize()} and {c2.strip('.?, ')}".
  * hai biến thể: "bo_tham_chieu" (bỏ ảnh tham chiếu khỏi kết quả, cấu hình chính đã duyệt) và
    "clip4cir" (không bỏ, như compute_fiq_val_metrics của CLIP4Cir) để so tương đối với số công bố.
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[3]
BENCH = ROOT / "data" / "public_benchmarks"
FIQ_CATS = ("dress", "shirt", "toptee")


def norm_desc(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def clip4cir_join(c1: str, c2: str) -> str:
    return f"{c1.strip('.?, ').capitalize()} and {c2.strip('.?, ')}"


def _ok_paths(dataset: str) -> set[str]:
    with open(BENCH / dataset / "download_status.csv", encoding="utf-8", newline="") as f:
        return {r["rel_path"] for r in csv.DictReader(f) if r["status"] == "ok"}


def _leaked(dataset: str) -> set[str]:
    p = BENCH / dataset / "leakage.csv"
    if not p.exists():
        return set()
    with open(p, encoding="utf-8", newline="") as f:
        return {r["rel_path"] for r in csv.DictReader(f) if r["leak"] == "True"}


def fashion200k_gallery() -> list[dict]:
    ok = _ok_paths("fashion200k")
    leak = _leaked("fashion200k")
    items, seen = [], set()
    for lf in sorted((BENCH / "fashion200k" / "labels").glob("*_test_detect_all.txt")):
        cat = lf.name.split("_")[0]
        for line in open(lf, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if len(p) < 3 or p[0] in seen or p[0] not in ok:
                continue
            seen.add(p[0])
            items.append({"idx": len(items), "item_id": p[0], "path": f"data/public_benchmarks/fashion200k/{p[0]}",
                          "product_id": p[0].rsplit("/", 1)[0], "category": cat,
                          "subcategory": p[0].split("/")[2] if p[0].count("/") >= 3 else "",
                          "description": norm_desc(p[2]), "leak": p[0] in leak})
    return items


def fashion200k_t2i(gallery: list[dict], drop_leak: bool = False) -> list[dict]:
    by_desc: dict[str, list[int]] = defaultdict(list)
    for it in gallery:
        if drop_leak and it["leak"]:
            continue
        by_desc[it["description"]].append(it["idx"])
    return [{"qid": f"t2i_{i:05d}", "text_en": d, "relevant": sorted(v)}
            for i, (d, v) in enumerate(sorted(by_desc.items()))]


def fashion200k_i2i(gallery: list[dict], drop_leak: bool = False) -> list[dict]:
    by_prod: dict[str, list[int]] = defaultdict(list)
    for it in gallery:
        if drop_leak and it["leak"]:
            continue
        by_prod[it["product_id"]].append(it["idx"])
    qs = []
    for pid, idxs in sorted(by_prod.items()):
        if len(idxs) < 2:
            continue
        for q in idxs:
            qs.append({"qid": f"i2i_{q:05d}", "query_idx": q, "product_id": pid,
                       "relevant": [i for i in idxs if i != q], "exclude": [q]})
    return qs


def fashioniq_gallery() -> dict[str, list[dict]]:
    ok = _ok_paths("fashioniq")
    leak = _leaked("fashioniq")
    out = {}
    for c in FIQ_CATS:
        names = json.load(open(BENCH / "fashioniq" / "image_splits" / f"split.{c}.val.json", encoding="utf-8"))
        items = []
        for a in names:
            rel = f"images/{a}.jpg"
            if rel in ok:
                items.append({"idx": len(items), "item_id": a, "path": f"data/public_benchmarks/fashioniq/{rel}",
                              "category": c, "leak": rel in leak})
        out[c] = items
    return out


def fashioniq_cir(galleries: dict[str, list[dict]], drop_leak: bool = False) -> dict[str, dict]:
    out = {}
    for c in FIQ_CATS:
        pos = {it["item_id"]: it["idx"] for it in galleries[c] if not (drop_leak and it["leak"])}
        pairs = json.load(open(BENCH / "fashioniq" / "captions" / f"cap.{c}.val.json", encoding="utf-8"))
        qs, dropped = [], Counter()
        for i, x in enumerate(pairs):
            miss_r, miss_t = x["candidate"] not in pos, x["target"] not in pos
            if miss_r or miss_t:
                dropped["thieu_tham_chieu" if miss_r and not miss_t else "thieu_dich" if miss_t and not miss_r
                        else "thieu_ca_hai"] += 1
                continue
            qs.append({"qid": f"fiq_{c}_{i:05d}", "ref_idx": pos[x["candidate"]], "target_idx": pos[x["target"]],
                       "captions": x["captions"], "text_en": clip4cir_join(*x["captions"][:2])})
        out[c] = {"queries": qs, "n_pairs_total": len(pairs), "n_pairs_kept": len(qs), "dropped": dict(dropped)}
    return out


def distribution(counts: list[int]) -> dict:
    c = Counter(counts)
    keys = [1, 2, 3, 4, 5]
    d = {str(k): c.get(k, 0) for k in keys}
    d["6-10"] = sum(v for k, v in c.items() if 6 <= k <= 10)
    d[">10"] = sum(v for k, v in c.items() if k > 10)
    d["max"] = max(counts) if counts else 0
    d["mean"] = round(sum(counts) / len(counts), 3) if counts else 0
    return d
