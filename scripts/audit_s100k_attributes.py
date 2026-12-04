"""Soát thủ công nhãn thuộc tính Shopping100k trước khi dùng để ghép tên sản phẩm (Pha 3b, Đợt 2).

Với mỗi thuộc tính: lấy 5 giá trị phổ biến nhất trong kho mặc định, mỗi giá trị 4 ảnh ngẫu nhiên (seed 42)
= 20 ảnh/thuộc tính, ghép thành một bảng ảnh có ghi nhãn theo data/Shopping100k/Readme.
Người soát xem bảng ảnh và ghi kết luận (dùng / không dùng) vào báo cáo; script không tự kết luận.

Đầu ra: reports/hoan_thien/figures/s100k_audit_<thuộc_tính>.png, reports/hoan_thien/data/s100k_audit_sample.json

Đợt 03c (A2): `--per-value 20 --used` soát 20 ảnh cho MỖI giá trị đang dùng trong tên (app/display_names.S100K_ATTRS),
seed 42 -> figures/s100k_audit20_<thuộc_tính>.png (10 ảnh/hàng, mỗi giá trị 2 hàng, đánh số 1–20) và
data/s100k_audit20_sample.json. Kết quả soát ghi tay vào data/s100k_audit20_scores.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
S100K = ROOT / "data" / "Shopping100k"
ATTRS = ("pattern", "sleevelen", "collar", "neckline", "fabric", "fit")
N_VALUES, N_PER_VALUE, THUMB = 5, 4, 180


def parse_readme() -> dict:
    """{tên tệp thuộc tính: {mã: tên}} đọc từ Readme của bộ dữ liệu (mục A–L)."""
    sec_to_file = {"Category": "category", "Collar": "collar", "Color": "color", "Fabric": "fabric",
                   "Fastening": "fastening", "Fit": "fit", "Gender": "gender", "Neckline": "neckline",
                   "Pattern": "pattern", "Pocket": "pocket", "Sleeve": "sleevelen", "Sport": "sport"}
    out, cur = {}, None
    for line in (S100K / "Readme").read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if len(s) > 3 and s[1] == ")" and s[0].isalpha():
            cur = sec_to_file.get(s[3:].rstrip(":").strip())
            if cur:
                out[cur] = {}
            continue
        if cur and ":" in s:
            name, _, code = s.rpartition(":")
            if code.strip().lstrip("-").isdigit():
                out[cur][int(code)] = name.strip()
    return out


def load_attr(attr: str, keep: set) -> dict:
    vals = {}
    with open(S100K / "Attributes" / f"{attr}.txt", encoding="utf-8") as f:
        for line in f:
            p, v = line.rsplit(" ", 1)
            if p in keep and int(v) >= 0:
                vals[p] = int(v)
    return vals


def audit_used_values(a, keep: dict, names: dict) -> None:
    """20 ảnh / giá trị cho các mã đang dùng để ghép tên (đợt 03c)."""
    import sys
    sys.path.insert(0, str(ROOT))
    from app.display_names import S100K_ATTRS
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15) if Path("C:/Windows/Fonts/arial.ttf").is_file()         else ImageFont.load_default()
    th, per_row, left = 150, 10, 230
    out_fig = ROOT / "reports" / "hoan_thien" / "figures"
    log = {"gallery": a.gallery, "seed": a.seed, "per_value": a.per_value, "samples": {}}
    for attr, _, table in S100K_ATTRS:
        rng = random.Random(a.seed)
        vals = load_attr(attr, set(keep))
        codes = list(table)
        rows_per_val = (a.per_value + per_row - 1) // per_row
        sheet = Image.new("RGB", (left + per_row * (th + 6), len(codes) * rows_per_val * (th + 6) + 20), "white")
        d = ImageDraw.Draw(sheet)
        log["samples"][attr] = {}
        for vi, code in enumerate(codes):
            pool = sorted(p for p, v in vals.items() if v == code)
            pick = rng.sample(pool, min(a.per_value, len(pool)))
            y0 = 10 + vi * rows_per_val * (th + 6)
            d.line([(0, y0 - 4), (sheet.width, y0 - 4)], fill="black", width=2)
            d.text((8, y0 + 6), f"{attr} = {code}", fill="black", font=font)
            d.text((8, y0 + 28), f"Readme: {names.get(attr, {}).get(code, '?')}", fill="black", font=font)
            d.text((8, y0 + 50), f"tên: {table[code]}", fill="black", font=font)
            d.text((8, y0 + 72), f"n = {len(pool):,}", fill="black", font=font)
            log["samples"][attr][str(code)] = []
            for j, p in enumerate(pick):
                x, y = left + (j % per_row) * (th + 6), y0 + (j // per_row) * (th + 6)
                im = Image.open(S100K / "Images" / p).convert("RGB")
                im.thumbnail((th, th))
                sheet.paste(im, (x + (th - im.width) // 2, y + (th - im.height) // 2))
                d.rectangle([x, y, x + 22, y + 18], fill="black")
                d.text((x + 3, y + 1), str(j + 1), fill="white", font=font)
                log["samples"][attr][str(code)].append({"no": j + 1, "path": p, "item_id": keep[p]["item_id"],
                                                        "articleType": keep[p]["articleType"]})
        sheet.save(out_fig / f"s100k_audit20_{attr}.png")
        print("đã ghi", out_fig / f"s100k_audit20_{attr}.png")
    (ROOT / "reports" / "hoan_thien" / "data" / "s100k_audit20_sample.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", default="reference_plus_crawl_v4_s100k_gallery")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-value", type=int, default=N_PER_VALUE)
    ap.add_argument("--used", action="store_true", help="chỉ các mã đang dùng trong tên (S100K_ATTRS)")
    a = ap.parse_args()
    if a.used:
        id_map = json.loads((ROOT / "index" / a.gallery / "id_map.json").read_text(encoding="utf-8"))
        keep = {r["path"].split("Images/", 1)[1]: r for r in id_map if r["source_gallery"] == "shopping100k_demo_gallery"}
        audit_used_values(a, keep, parse_readme())
        return
    id_map = json.loads((ROOT / "index" / a.gallery / "id_map.json").read_text(encoding="utf-8"))
    keep = {r["path"].split("Images/", 1)[1]: r for r in id_map if r["source_gallery"] == "shopping100k_demo_gallery"}
    names = parse_readme()
    font = ImageFont.load_default(size=14) if hasattr(ImageFont, "load_default") else None
    sample_log = {}
    out_fig = ROOT / "reports" / "hoan_thien" / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    for attr in ATTRS:
        rng = random.Random(a.seed)
        vals = load_attr(attr, set(keep))
        top = collections.Counter(vals.values()).most_common(N_VALUES)
        sheet = Image.new("RGB", (N_PER_VALUE * THUMB + 260, len(top) * (THUMB + 10) + 10), "white")
        d = ImageDraw.Draw(sheet)
        sample_log[attr] = []
        for row, (code, n) in enumerate(top):
            label = names.get(attr, {}).get(code, "?")
            y = 10 + row * (THUMB + 10)
            d.text((8, y + 8), f"{attr} = {code}", fill="black", font=font)
            d.text((8, y + 30), f"Readme: {label}", fill="black", font=font)
            d.text((8, y + 52), f"n = {n:,}", fill="black", font=font)
            pool = sorted(p for p, v in vals.items() if v == code)
            pick = rng.sample(pool, min(N_PER_VALUE, len(pool)))
            for j, p in enumerate(pick):
                im = Image.open(S100K / "Images" / p).convert("RGB")
                im.thumbnail((THUMB, THUMB))
                sheet.paste(im, (260 + j * THUMB + (THUMB - im.width) // 2, y + (THUMB - im.height) // 2))
                sample_log[attr].append({"code": code, "readme": label, "path": p,
                                         "item_id": keep[p]["item_id"], "articleType": keep[p]["articleType"]})
        sheet.save(out_fig / f"s100k_audit_{attr}.png")
        print(attr, [(c, names.get(attr, {}).get(c), n) for c, n in top])
    out = ROOT / "reports" / "hoan_thien" / "data" / "s100k_audit_sample.json"
    out.write_text(json.dumps({"gallery": a.gallery, "seed": a.seed, "readme_labels": names, "samples": sample_log},
                              ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
