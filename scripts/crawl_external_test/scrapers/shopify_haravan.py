"""Generic scraper cho các sàn Shopify/Haravan công khai qua /collections/<handle>/products.json.
Tuân thủ robots.txt, rate-limit, và không tự bịa nhãn ngoài metadata trang nguồn.
"""
from __future__ import annotations

import random
import re
import time
from typing import Any, Dict, Iterator, List, Set

from ..common import PoliteHttpClient

_COLOR_RE = re.compile(
    r"\b(Đen|Trắng|Xám|Xanh\s+Navy|Xanh\s+Đen|Xanh\s+Dương|Xanh\s+Rêu|Xanh\s+Lá|Xanh\s+Ngọc|"
    r"Be|Kem|Nâu|Đỏ|Vàng|Hồng|Tím|Cam|Kaki|Bạc|Vàng\s+Kim|Xanh|Bò|Rêu)\b",
    flags=re.IGNORECASE,
)

_MATERIAL_RE = re.compile(
    r"\b(Cotton|Modal|Polyester|Linen|Kaki|Jean|Denim|Nỉ|Dù|Canvas|Da\s+bò|Da\s+tổng\s+hợp|"
    r"Da\s+thật|Da\s+PU|Spandex|Bamboo|Len|Thép\s+không\s+gỉ|Titanium|Nhựa\s+Acetate|Nhựa\s+TR90|"
    r"Dây\s+da|Dây\s+kim\s+loại|Dây\s+cao\s+su|Kính\s+Sapphire|Polycarbonate|ABS|Nylon)\b",
    flags=re.IGNORECASE,
)


def _extract_color(p: Dict[str, Any], title: str) -> str:
    variants = p.get("variants") or []
    for v in variants[:3]:
        for opt_key in ("option1", "option2", "option3"):
            val = (v.get(opt_key) or "").strip()
            if not val or val.isdigit():
                continue
            if val.lower() in ("default title", "mặc định", "freesize", "free size", "s", "m", "l", "xl", "xxl", "xs"):
                continue
            if _COLOR_RE.search(val):
                return val
    m = _COLOR_RE.search(title)
    return m.group(1).strip() if m else ""


def _extract_material(title: str, body_html: str) -> str:
    text = re.sub(r"<[^>]+>", " ", body_html or "")
    m = re.search(r"Chất liệu\s*[:\-]\s*([^.\n;]{2,60})", text, flags=re.IGNORECASE)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()
    m2 = _MATERIAL_RE.search(f"{title} {text[:1500]}")
    return m2.group(1).strip() if m2 else ""


def _gender_from_collection(col: str, default_gender: str) -> str:
    c = f"-{col.lower()}-"
    if "be-trai" in c:
        return "Boys"
    if "be-gai" in c:
        return "Girls"
    if "unisex" in c or "dong-ho-doi" in c:
        return "Unisex"
    has_nam = bool(re.search(r"-(nam|men)-", c))
    has_nu = bool(re.search(r"-(nu|women)-", c))
    if has_nam and has_nu:
        return "Unisex"
    if has_nu:
        return "Women"
    if has_nam:
        return "Men"
    return default_gender


def make_shopify_haravan_scraper(source_name: str):
    def _crawl(
        client: PoliteHttpClient,
        src_cfg: Dict[str, Any],
        limit: int,
        seen_urls: Set[str],
        seed: int = 42,
    ) -> Iterator[Dict[str, Any]]:
        base_url = src_cfg["base_url"].rstrip("/")
        collections: List[str] = list(src_cfg.get("collections", []))
        brand_default = src_cfg.get("brand_default", source_name.title())
        default_gender = src_cfg.get("default_gender", "")
        page_limit = int(src_cfg.get("page_limit", 50))
        extra_delay = float(src_cfg.get("extra_delay_sec", 0.5))

        rng = random.Random(seed)
        per_col_quota = max(2, (limit // max(1, len(collections))) + 2)
        yielded = 0

        for col in collections:
            if yielded >= limit:
                break
            col_count = 0
            page = 1
            while col_count < per_col_quota and yielded < limit:
                url = f"{base_url}/collections/{col}/products.json?limit={page_limit}&page={page}"
                resp = client.get(url, check_robots=True)
                if extra_delay > 0:
                    time.sleep(extra_delay)
                if resp is None:
                    break
                try:
                    data = resp.json()
                except Exception:
                    break
                products = data.get("products") or []
                if not products:
                    break

                # Xáo trộn nhẹ theo seed cố định trong trang để đa dạng sản phẩm
                page_items = list(products)
                rng.shuffle(page_items)

                for p in page_items:
                    if col_count >= per_col_quota or yielded >= limit:
                        break
                    handle = p.get("handle")
                    if not handle:
                        continue
                    product_url = f"{base_url}/products/{handle}"
                    if product_url in seen_urls:
                        continue

                    images = [img.get("src") for img in (p.get("images") or []) if img.get("src")]
                    if not images:
                        continue

                    title = (p.get("title") or "").strip()
                    if not title:
                        continue
                    product_type = (p.get("product_type") or "").strip()
                    tags = p.get("tags") or ""
                    if isinstance(tags, list):
                        tags_str = ", ".join(str(x).strip() for x in tags if str(x).strip())
                    else:
                        tags_str = str(tags).strip()

                    col_readable = col.replace("-", " ")
                    category_raw = " > ".join(x for x in [col_readable, product_type] if x)
                    color = _extract_color(p, title)
                    material = _extract_material(title, p.get("body_html") or "")
                    vendor = (p.get("vendor") or brand_default).strip()
                    if not vendor or vendor.lower() in ("khác", "other", "default"):
                        vendor = brand_default

                    gender_hint = _gender_from_collection(col, default_gender)

                    seen_urls.add(product_url)
                    col_count += 1
                    yielded += 1
                    yield {
                        "source": source_name,
                        "product_url": product_url,
                        "image_url": images[0],
                        "alt_image_url": images[1] if len(images) > 1 else "",
                        "title_raw": title,
                        "title_vi": title,
                        "category_raw": category_raw,
                        "tags_raw": tags_str,
                        "gender_hint": gender_hint,
                        "color": color,
                        "material": material,
                        "brand": vendor,
                    }
                if len(products) < page_limit:
                    break
                page += 1

    return _crawl
