"""Tính trước tên phân biệt / thương hiệu / mô tả / URL cửa hàng cho một gallery (Pha 3b, Đợt 2).

Nguồn (chỉ đọc):
- index/<gallery>/id_map.json                         loại, giới, màu, nguồn
- data/crawl_v2|v4/raw_crawled.jsonl                  product_name, brand, product_url của sản phẩm crawl
- data/fashion-dataset/styles/<id>.json               brandName, articleAttributes, productDisplayName, mô tả của Myntra
  (đọc 38k tệp nhỏ rất chậm trên ổ D:; --styles-cache <json> dùng bản trích sẵn các trường này, cùng nội dung)
- data/Shopping100k/Attributes/{pattern,collar,sleevelen}.txt   nhãn đã soát (app/display_names.py)
- data/catalog/captions/*.parquet                     caption_vi (InternVL2-2B + Vintern) cho phần mô tả
Đầu ra (thư mục mới): index/display_meta/<gallery>.json kèm SHA-256 của id_map.json; app chỉ dùng khi hash khớp.
Giá không dùng: trường price của crawl không tin được (vd. nhiều giá dính liền).

Chạy: .venv_siglip2\\Scripts\\python scripts/build_display_meta.py [--gallery reference_plus_crawl_v4_s100k_gallery]
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import glob
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.display_names import (DROP_BY_SOURCE, MAX_NAME, SLEEVE_CLASS, clean_crawl_name, compose_name,  # noqa: E402
                               crawl_display_name, desc_sleeve_classes, has_vietnamese, display_meta_path, first_sentences, id_map_sha256,
                               myntra_features, myntra_features_grouped, s100k_features)

DATASET_BRANDS = {"Shopping100k"}


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def load_crawl() -> dict:
    out = {}
    for v in ("v2", "v4"):
        p = ROOT / "data" / f"crawl_{v}" / "raw_crawled.jsonl"
        if p.is_file():
            for line in p.open(encoding="utf-8"):
                r = json.loads(line)
                out[r["crawl_id"]] = r
    return out


def load_s100k(paths: set) -> dict:
    codes = collections.defaultdict(dict)
    for attr in ("pattern", "collar", "sleevelen"):
        for line in (ROOT / "data" / "Shopping100k" / "Attributes" / f"{attr}.txt").open(encoding="utf-8"):
            p, v = line.rsplit(" ", 1)
            if p in paths:
                codes[p][attr] = int(v)
    return codes


def load_style(iid: str, cache: dict) -> dict:
    """{attrs, brand, pdn, desc} của một mã Myntra (từ cache nếu có, ngược lại đọc tệp styles/<id>.json)."""
    if cache:
        return cache.get(iid) or {}
    import re
    sp = ROOT / "data" / "fashion-dataset" / "styles" / f"{iid}.json"
    if not sp.is_file():
        return {}
    d = json.loads(sp.read_text(encoding="utf-8"))
    d = d.get("data", d)
    desc = ((d.get("productDescriptors") or {}).get("description") or {}).get("value", "")
    return {"attrs": d.get("articleAttributes") or {}, "brand": d.get("brandName"), "pdn": d.get("productDisplayName"),
            "desc": re.sub(r"<[^>]+>", " ", str(desc or ""))[:2000]}


def load_captions() -> dict:
    import pandas as pd
    files = sorted(glob.glob(str(ROOT / "data" / "catalog" / "captions" / "*.parquet")))
    if not files:
        return {}
    df = pd.concat([pd.read_parquet(f, columns=["product_id", "caption_vi"]) for f in files])
    df = df[df["caption_vi"].notna()]
    return {str(k): v for k, v in zip(df["product_id"], df["caption_vi"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", default="reference_plus_crawl_v4_s100k_gallery")
    ap.add_argument("--styles-cache", default=None, help="JSON {item_id: {attrs, brand, pdn, desc}} trích từ styles/")
    a = ap.parse_args()
    styles = json.loads(Path(a.styles_cache).read_text(encoding="utf-8")) if a.styles_cache else {}
    index_dir = ROOT / "index" / a.gallery
    id_map = json.loads((index_dir / "id_map.json").read_text(encoding="utf-8"))
    crawl = load_crawl()
    s100k_paths = {r["path"].split("Images/", 1)[1] for r in id_map if r.get("source_gallery") == "shopping100k_demo_gallery"}
    s100k = load_s100k(s100k_paths)
    captions = load_captions()

    items, stats = {}, collections.Counter()
    for n, r in enumerate(id_map):
        iid = str(r["item_id"])
        at, g, c = r.get("articleType"), r.get("gender"), r.get("baseColour")
        e = {}
        src = r.get("source_gallery", "")
        if iid in crawl:
            cr = crawl[iid]
            e["name"] = crawl_display_name(cr.get("product_name", ""), cr.get("brand"), cr.get("source"), at, g, c)
            e["full_name"] = " ".join(str(cr.get("product_name", "")).split())
            if cr.get("brand"):
                e["brand"] = cr["brand"]
            if str(cr.get("product_url", "")).startswith("http"):
                e["url"] = cr["product_url"]
            stats["crawl"] += 1
            cleaned = clean_crawl_name(cr.get("product_name", ""), cr.get("brand"), cr.get("source"))
            # tên trang bán (đã làm sạch) hay tên ghép từ nhãn (tên gốc không phải tiếng Việt) — đúng nhánh của crawl_display_name
            stats["crawl_vi_name" if cleaned and has_vietnamese(cleaned) else "crawl_fallback_name"] += 1
        elif src == "shopping100k_demo_gallery":
            feats = s100k_features(s100k.get(r["path"].split("Images/", 1)[1], {}))
            c_name = None if "colour" in DROP_BY_SOURCE.get("shopping100k", ()) else c  # A2: màu S100k sai 13%
            e["name"] = compose_name(at, g, c_name, feats)
            stats["s100k_with_feature_in_name"] += e["name"] != compose_name(at, g, c_name)
            e["brand_is_dataset"] = True
            stats["s100k"] += 1
            stats["s100k_with_feature"] += bool(feats)
        else:  # Myntra
            st_ = load_style(iid, styles)
            attrs, brand, pdn, desc = st_.get("attrs") or {}, st_.get("brand"), st_.get("pdn"), st_.get("desc")
            feats = myntra_features(attrs, pdn, desc)
            e["name"] = compose_name(at, g, c, feats)
            stats["myntra_with_feature_in_name"] += e["name"] != compose_name(at, g, c)
            grouped = myntra_features_grouped(attrs, pdn, desc)
            plain = myntra_features_grouped(attrs)
            stats["myntra_pattern_from_name"] += (any(gr == "pattern" for gr, _ in grouped)
                                                  and not any(gr == "pattern" for gr, _ in plain))
            sl = SLEEVE_CLASS.get(str(attrs.get("Sleeve Length", "")).strip())
            said = desc_sleeve_classes(desc)
            stats["myntra_sleeve_attr"] += bool(sl)
            stats["myntra_sleeve_dropped_conflict"] += bool(sl and said and sl not in said)
            if brand and brand not in DATASET_BRANDS:
                e["brand"] = brand
            if iid in captions:
                e["desc"] = first_sentences(captions[iid])
                stats["myntra_with_desc"] += 1
            stats["myntra"] += 1
            stats["myntra_with_feature"] += bool(feats)
        if not e.get("name"):
            del e["name"]
        assert len(e.get("name", "")) <= MAX_NAME, (iid, e.get("name"))
        items[iid] = e
        if n % 20000 == 0:
            print(f"{n}/{len(id_map)}", flush=True)

    names = [e.get("name", "") for e in items.values()]
    stats["distinct_names"] = len(set(names))
    drop = {k: sorted(v) for k, v in DROP_BY_SOURCE.items()}
    stats["with_brand"] = sum(1 for e in items.values() if e.get("brand"))
    stats["with_url"] = sum(1 for e in items.values() if e.get("url"))
    out = display_meta_path(ROOT, a.gallery)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "gallery": a.gallery, "id_map_sha256": id_map_sha256(index_dir), "n_items": len(items),
        "created": dt.datetime.now().isoformat(timespec="seconds"), "commit": _commit(),
        "script": "scripts/build_display_meta.py", "drop_by_source": drop, "stats": dict(stats), "items": items,
    }, ensure_ascii=False), encoding="utf-8")
    stats_path = ROOT / "reports" / "hoan_thien" / "data" / f"display_meta_stats_{a.gallery}.json"
    stats_path.write_text(json.dumps({"gallery": a.gallery, "n_items": len(items), "commit": _commit(),
                                      "drop_by_source": drop, "stats": dict(stats)}, ensure_ascii=False, indent=1),
                          encoding="utf-8")
    print(json.dumps(dict(stats), ensure_ascii=False), "->", out)


if __name__ == "__main__":
    main()
