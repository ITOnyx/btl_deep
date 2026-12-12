"""Tạo cửa hàng mẫu và sản phẩm mẫu cho kho người bán (dùng để trình diễn các chức năng người bán / người mua).

- Tên cửa hàng là tên tự đặt, không dùng tên thương hiệu thật.
- Ảnh và tên sản phẩm lấy từ bộ crawl mới (data/crawl_v3), bộ này không nằm trong kho ảnh chính nên không bị báo trùng.
  Chỉ sao chép ảnh vào data/seller_store; chỉ mục / bộ đánh giá không bị đụng tới.
- Mật khẩu mỗi cửa hàng sinh ngẫu nhiên, chỉ in ra màn hình một lần (tệp tài khoản chỉ lưu bản băm).

Chạy:  .venv_siglip2\\Scripts\\python.exe scripts\\seed_sellers.py [--per-shop 8]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.auth import AuthError, create_user, list_users  # noqa: E402
from app.seller_store import (SellerStore, attributes_from_text, encode_image, find_duplicates,  # noqa: E402
                              image_bytes_to_pil, suggest_attributes)

GALLERY = "reference_plus_crawl_v4_s100k_gallery"
FOOTWEAR = {"Casual Shoes", "Sports Shoes", "Formal Shoes", "Sandals", "Heels", "Flats", "Flip Flops", "Shoes"}
BAGS = {"Handbags", "Backpacks", "Wallets", "Clutches", "Laptop Bag", "Duffel Bag", "Messenger Bag", "Waist Pouch",
        "Mobile Pouch", "Rucksacks"}

KEEP = {"Tshirts", "Shirts", "Tops", "Dresses", "Jeans", "Trousers", "Shorts", "Skirts", "Jackets", "Blazers",
        "Sweaters", "Sweatshirts", "Casual Shoes", "Sports Shoes", "Formal Shoes", "Heels", "Flats", "Sandals",
        "Flip Flops", "Handbags", "Backpacks", "Wallets", "Clutches", "Caps", "Messenger Bag"}
_SKU = re.compile(r"#?\b\w*\d[\w-]*\b|\(.*?\)")


def clean_title(title: str, brand: str) -> str:
    """Bỏ tên thương hiệu và mã hàng khỏi tên sản phẩm (cửa hàng mẫu không đứng tên thương hiệu thật)."""
    t = title
    for b in {brand, *(brand or "").split()}:
        if b and len(b) > 2:
            t = re.sub(re.escape(b), " ", t, flags=re.I)
    t = _SKU.sub(" ", t)
    t = re.sub(r"\s*[-–|]\s*(?=$|\s*[-–|])", " ", t)
    t = re.sub(r"\s+", " ", t).strip(" -–|,.")
    return t[:1].upper() + t[1:] if t else t


# (tên đăng nhập, tên cửa hàng, điều kiện chọn sản phẩm)
SHOPS = [
    ("nhamotsaigon", "Nhà Mốt Sài Gòn", lambda r: r["gender"] == "Women" and r["articleType"] not in FOOTWEAR | BAGS),
    ("quanaonam", "Quần Áo Nam Phố Cổ", lambda r: r["gender"] == "Men" and r["articleType"] not in FOOTWEAR | BAGS),
    ("phogiay", "Phố Giày", lambda r: r["articleType"] in FOOTWEAR),
    ("tuixinh", "Túi Xinh Store", lambda r: r["articleType"] in BAGS),
    ("mocfashion", "Mộc Fashion", lambda r: r["articleType"] not in FOOTWEAR | BAGS),
]


def load_rows():
    rows = []
    with open(ROOT / "data/crawl_v3/raw_crawled.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if (r.get("filter_flag") == "pass" and r.get("label_status") == "ok" and r.get("articleType") in KEEP
                    and r.get("product_name") and (ROOT / r.get("local_path", "")).is_file()):
                rows.append(r)
    return rows


def pick(rows, cond, n, used, rng):
    """Chọn n sản phẩm thỏa điều kiện, trải đều theo loại."""
    by_type = {}
    for r in rows:
        if r["crawl_id"] not in used and cond(r):
            by_type.setdefault(r["articleType"], []).append(r)
    for v in by_type.values():
        rng.shuffle(v)
    out, types = [], sorted(by_type)
    while len(out) < n and any(by_type.values()):
        for t in types:
            if by_type[t] and len(out) < n:
                out.append(by_type[t].pop())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-shop", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    from app.service_loader import load_gallery_service
    print("Đang nạp mô hình…", flush=True)
    service = load_gallery_service(GALLERY)
    store = SellerStore()
    existing = {u["username"] for u in list_users()}
    rows = load_rows()
    used: set = set()
    creds = []
    for username, shop, cond in SHOPS:
        if username in existing:
            print(f"- Bỏ qua {username}: tài khoản đã có.")
            continue
        pw = secrets.token_urlsafe(9)
        try:
            create_user(username, pw, "seller", display_name=shop)
        except AuthError as e:
            print(f"- Không tạo được {username}: {e}")
            continue
        creds.append((username, shop, pw))
        n_ok = 0
        for r in pick(rows, cond, args.per_shop * 6, used, rng):
            if n_ok >= args.per_shop:
                break
            used.add(r["crawl_id"])
            path = ROOT / r["local_path"]
            data = path.read_bytes()
            vec = encode_image(service, image_bytes_to_pil(data))
            if find_duplicates(service, store, vec):
                continue
            title = clean_title(r["product_name"], r.get("brand") or "")
            txt = attributes_from_text(service.parser_v3, title)
            # chỉ giữ sản phẩm mà tên tự nói đúng loại (tránh nhãn crawl sai, vd. áo sơ mi xếp vào giày)
            if len(title) < 8 or txt.get("type") != r["articleType"]:
                continue
            if txt.get("gender") and r.get("gender") and txt["gender"] != r["gender"]:
                continue
            desc = f"{title}. Hàng mới, đổi trả trong 7 ngày."
            img = suggest_attributes(service, vec)
            colour = txt.get("colour") or r.get("baseColour") or img.get("colour") or "Black"
            gender = r.get("gender") or txt.get("gender") or img.get("gender") or "Unisex"
            try:
                price = int(float(r.get("price") or 0))
            except ValueError:
                price = 0
            store.add_item(username, data, title, r["articleType"], gender, colour, vec, ext=path.suffix or ".jpg",
                           price=price, stock=rng.choice([0, 3, 8, 15, 25, 40, 60]), description=desc,
                           shop_name=shop)
            n_ok += 1
        print(f"- {shop} ({username}): {n_ok} sản phẩm", flush=True)

    if creds:
        print("\nTài khoản người bán vừa tạo (mật khẩu chỉ hiện lần này, có thể đổi trong tab Tài khoản):")
        for u, s, p in creds:
            print(f"  {u:14s} {p}   ({s})")


if __name__ == "__main__":
    main()
