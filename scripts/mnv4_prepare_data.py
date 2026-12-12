"""Chuẩn bị dữ liệu cho MobileNetV4 phụ trợ: manifest + ảnh thu nhỏ 256x256.

Nguồn:
  - Dương (thời trang, có nhãn): Myntra (data/fashion-dataset, 95% train / 5% val) + crawl_v4 (train).
  - Âm (không phải thời trang): COCO val2017, bỏ ảnh có túi/cà vạt/balo/vali hoặc người chiếm > 15% ảnh.
  - Đánh giá: crawl_v2_dev (chỉnh ngưỡng) và crawl_v2_test (số cuối); không dùng crawl_v3 (bộ khoá, chạy một lần).
Đầu ra: data/catalog/mnv4/manifest.csv, data/catalog/mnv4/cache/<key>.jpg
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "catalog" / "mnv4"
CACHE = OUT / "cache"
NEG = ROOT / "data" / "catalog" / "negatives"
SEED = 42
COCO_BAD_CATS = {27, 31, 32, 33}  # backpack, handbag, tie, suitcase
PERSON_MAX_AREA = 0.15


def _key(path: str) -> str:
    return hashlib.sha1(path.encode("utf-8")).hexdigest()[:16]


def _resize(args):
    src, dst = args
    if dst.exists():
        return True
    try:
        with Image.open(src) as im:
            im.convert("RGB").resize((256, 256), Image.BILINEAR).save(dst, quality=92)
        return True
    except Exception:
        return False


def myntra_rows():
    rows = []
    with open(ROOT / "data/fashion-dataset/styles.csv", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader)
        for r in reader:
            if len(r) < 6:
                continue
            d = dict(zip(header, r[:len(header)]))
            p = f"data/fashion-dataset/images/{d['id']}.jpg"
            if not (ROOT / p).exists():
                continue
            split = "val" if int(hashlib.md5(d["id"].encode()).hexdigest(), 16) % 20 == 0 else "train"
            rows.append(dict(path=p, split=split, source="myntra", is_fashion=1, article=d["articleType"],
                             gender=d["gender"], colour=d["baseColour"]))
    return rows


def gallery_rows(name: str, split: str, source: str):
    m = json.load(open(ROOT / f"index/{name}/id_map.json", encoding="utf-8"))
    rows = []
    for x in m:
        in_scope = str(x.get("in_scope", True)) == "True"
        rows.append(dict(path=x["path"], split=split, source=source, is_fashion=1,
                         article=(x.get("articleType") or "") if in_scope else "",
                         gender=x.get("gender") or "", colour=x.get("baseColour") or "",
                         item_id=x.get("item_id", "")))
    return rows


def coco_rows():
    ann = json.load(open(NEG / "instances_val2017.json", encoding="utf-8"))
    size = {im["id"]: (im["file_name"], im["width"] * im["height"]) for im in ann["images"]}
    bad = set()
    for a in ann["annotations"]:
        if a["category_id"] in COCO_BAD_CATS:
            bad.add(a["image_id"])
        elif a["category_id"] == 1 and a["area"] / size[a["image_id"]][1] > PERSON_MAX_AREA:
            bad.add(a["image_id"])
    ids = sorted(i for i in size if i not in bad)
    random.Random(SEED).shuffle(ids)
    n = len(ids)
    rows = []
    for k, i in enumerate(ids):
        split = "train" if k < 0.7 * n else "val" if k < 0.8 * n else ("dev" if k < 0.9 * n else "test")
        rows.append(dict(path=f"data/catalog/negatives/val2017/{size[i][0]}", split=split, source="coco",
                         is_fashion=0, article="", gender="", colour=""))
    print(f"COCO: giữ {n}/{len(size)} ảnh làm ảnh âm")
    return rows


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = myntra_rows() + gallery_rows("crawl_v4_gallery", "train", "crawl_v4")
    # Shopping100k: ảnh có người mẫu/bối cảnh, gần ảnh crawl hơn Myntra nền trắng; lấy 40.000 ảnh
    s100k = gallery_rows("shopping100k_demo_gallery", "train", "shopping100k")
    random.Random(SEED).shuffle(s100k)
    rows += s100k[:40000]
    rows += gallery_rows("crawl_v2_dev_gallery", "dev", "crawl_v2_dev")
    rows += gallery_rows("crawl_v2_test_gallery", "test", "crawl_v2_test")
    rows += coco_rows()
    for r in rows:
        r["key"] = _key(r["path"])
    jobs = [(ROOT / r["path"], CACHE / f"{r['key']}.jpg") for r in rows]
    with Pool(6) as pool:
        ok = pool.map(_resize, jobs, chunksize=64)
    rows = [r for r, good in zip(rows, ok) if good]
    print(f"Ảnh lỗi bỏ qua: {ok.count(False)}")
    fields = ["key", "path", "split", "source", "is_fashion", "article", "gender", "colour", "item_id"]
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    from collections import Counter
    print(Counter((r["split"], r["source"]) for r in rows))


if __name__ == "__main__":
    sys.exit(main())
