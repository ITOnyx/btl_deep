"""Pha 3b, đợt 03c (A2): soát tên hiển thị bằng mắt, theo từng nguồn và từng thuộc tính.

Bước 1 (`sample`): lấy ngẫu nhiên 30 sản phẩm mỗi nguồn (Myntra, Shopping100k, crawl; seed 42) trong kho mặc định,
ghép ảnh cạnh tên đang hiển thị (index/display_meta/<gallery>.json) thành figures/name_audit_<nguồn>.png và ghi danh sách
mẫu (kèm các thuộc tính mà tên đang nêu) vào data/name_audit_sample.json.
Bước 2 (người soát): xem bảng ảnh, ghi đúng/sai theo từng thuộc tính tên nêu ra vào data/name_audit_judgments.json
  {"<nguồn>": {"<số thứ tự trên bảng ảnh>": {"<thuộc tính>": "ok" | "sai" | "khong_ro", ...}, ...}, ...}
  "khong_ro" = ảnh không cho thấy (vd. giới tính của một chiếc túi, chất liệu): không tính vào mẫu số.
Bước 3 (`score`): tỷ lệ sai từng thuộc tính từng nguồn -> data/name_audit_scores.json. Sai > 10% thì bỏ thuộc tính đó
khỏi tên của nguồn đó (app/display_names.py: DROP_BY_SOURCE). Script không tự kết luận thay người soát.

Chạy: .venv_siglip2\\Scripts\\python scripts/audit_display_names.py sample|score [--meta <display_meta.json>]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GALLERY = "reference_plus_crawl_v4_s100k_gallery"
N_PER_SOURCE, SEED = 30, 42
COLS, THUMB, TEXT_H = 6, 230, 74
OUT_FIG = ROOT / "reports" / "hoan_thien" / "figures"
OUT_DATA = ROOT / "reports" / "hoan_thien" / "data"
THRESHOLD = 0.10


def source_of(r: dict) -> str:
    if r.get("source_gallery") == "shopping100k_demo_gallery":
        return "shopping100k"
    if str(r.get("item_id", "")).startswith("cr"):
        return "crawl"
    return "myntra"


def _font(size: int):
    for f in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if Path(f).is_file():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def sample(meta_path: Path) -> None:
    id_map = json.loads((ROOT / "index" / GALLERY / "id_map.json").read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    items = meta["items"]
    by_src: dict = {}
    for r in id_map:
        by_src.setdefault(source_of(r), []).append(r)
    font, small = _font(15), _font(13)
    log = {"gallery": GALLERY, "seed": SEED, "n_per_source": N_PER_SOURCE, "display_meta": str(meta_path.relative_to(ROOT)),
           "display_meta_created": meta.get("created"), "samples": {}}
    for src in ("myntra", "shopping100k", "crawl"):
        rng = random.Random(SEED)
        pool = sorted(by_src[src], key=lambda r: str(r["item_id"]))
        pick = rng.sample(pool, N_PER_SOURCE)
        rows = (len(pick) + COLS - 1) // COLS
        sheet = Image.new("RGB", (COLS * (THUMB + 10) + 10, rows * (THUMB + TEXT_H + 12) + 10), "white")
        d = ImageDraw.Draw(sheet)
        log["samples"][src] = []
        for i, r in enumerate(pick):
            x, y = 10 + (i % COLS) * (THUMB + 10), 10 + (i // COLS) * (THUMB + TEXT_H + 12)
            e = items.get(str(r["item_id"]), {})
            name = e.get("name", "")
            try:
                im = Image.open(r["path"]).convert("RGB")
                im.thumbnail((THUMB, THUMB))
                sheet.paste(im, (x + (THUMB - im.width) // 2, y + (THUMB - im.height) // 2))
            except OSError:
                d.text((x + 8, y + 8), "không mở được ảnh", fill="red", font=small)
            d.rectangle([x, y, x + 26, y + 20], fill="black")
            d.text((x + 4, y + 2), str(i + 1), fill="white", font=small)
            for j, line in enumerate(textwrap.wrap(name, 30)[:4]):
                d.text((x, y + THUMB + 2 + j * 18), line, fill="black", font=font)
            log["samples"][src].append({"no": i + 1, "item_id": str(r["item_id"]), "name": name,
                                        "parts": e.get("parts", {}), "articleType": r.get("articleType"),
                                        "gender": r.get("gender"), "baseColour": r.get("baseColour")})
        OUT_FIG.mkdir(parents=True, exist_ok=True)
        sheet.save(OUT_FIG / f"name_audit_{src}.png")
        print("đã ghi", OUT_FIG / f"name_audit_{src}.png")
    (OUT_DATA / "name_audit_sample.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")


def score() -> None:
    judg = json.loads((OUT_DATA / "name_audit_judgments.json").read_text(encoding="utf-8"))
    out = {"threshold_wrong": THRESHOLD, "note": "mẫu số = số tên có nêu thuộc tính và ảnh cho thấy được (bỏ khong_ro)",
           "sources": {}}
    for src, per_item in judg.items():
        if src.startswith("_"):
            continue
        tally: dict = {}
        for _, attrs in per_item.items():
            for attr, v in attrs.items():
                t = tally.setdefault(attr, {"ok": 0, "sai": 0, "khong_ro": 0})
                t[v] += 1
        res = {}
        for attr, t in sorted(tally.items()):
            n = t["ok"] + t["sai"]
            rate = t["sai"] / n if n else None
            res[attr] = {**t, "n_checked": n, "wrong_rate": None if rate is None else round(rate, 3),
                         "drop_from_name": bool(rate is not None and rate > THRESHOLD)}
        out["sources"][src] = res
    (OUT_DATA / "name_audit_scores.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("sample", "score"))
    ap.add_argument("--meta", default=str(ROOT / "index" / "display_meta" / f"{GALLERY}.json"))
    a = ap.parse_args()
    sample(Path(a.meta)) if a.step == "sample" else score()


if __name__ == "__main__":
    main()
