"""Scraper cho YaMe (https://yame.vn) qua Shopify public JSON API, tuân thủ robots.txt."""
from __future__ import annotations

import re
import time
from typing import Any, Dict, Iterator, List, Set

from ..common import PoliteHttpClient


def _extract_color_from_yame(tags: List[str], title: str) -> str:
    for t in tags:
        tl = t.strip().lower()
        if tl.startswith("màu "):
            return t.strip()[4:].strip()
    # Thử tìm màu ở cuối tiêu đề dạng "... Đen" / "... Trắng"
    m = re.search(
        r"\b(Đen|Trắng|Xám|Xanh\s+Đen|Xanh\s+Dương|Xanh\s+Rêu|Xanh\s+Lá|Xanh\s+Navy|Be|Kem|Nâu|Đỏ|Vàng|Hồng|Tím|Cam|Kaki)\b",
        title,
        flags=re.IGNORECASE,
    )
    return m.group(1) if m else ""


def _extract_material_from_yame(title: str, body_html: str) -> str:
    combined = f"{title} {body_html or ''}"
    m = re.search(
        r"\b(Cotton|Modal|Polyester|Linen|Kaki|Jean|Denim|Nỉ|Dù|Canvas|Da\s+tổng\s+hợp|Da\s+bò|Spandex|Bamboo|Len|Thun|Vải\s+\w+)\b",
        combined,
        flags=re.IGNORECASE,
    )
    return m.group(1) if m else ""


def crawl_yame(
    client: PoliteHttpClient,
    src_cfg: Dict[str, Any],
    limit: int,
    seen_urls: Set[str],
) -> Iterator[Dict[str, Any]]:
    base_url = src_cfg["base_url"].rstrip("/")
    collections: List[str] = list(src_cfg.get("collections", []))
    brand_default = src_cfg.get("brand_default", "YaMe")

    # Phân bổ đều giữa các collection để cân bằng danh mục
    per_col_quota = max(2, (limit // max(1, len(collections))) + 2)
    yielded = 0

    for col in collections:
        if yielded >= limit:
            break
        col_count = 0
        page = 1
        while col_count < per_col_quota and yielded < limit:
            url = f"{base_url}/collections/{col}/products.json?limit=250&page={page}"
            resp = client.get(url, check_robots=True)
            time.sleep(3.5)  # Tránh ngưỡng 429 của Shopify JSON API
            if resp is None:
                break
            try:
                data = resp.json()
            except Exception:
                break
            products = data.get("products") or []
            if not products:
                break

            for p in products:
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
                product_type = (p.get("product_type") or "").strip()
                tags = p.get("tags") or []
                if isinstance(tags, str):
                    tags = [x.strip() for x in tags.split(",") if x.strip()]
                tags_str = ", ".join(tags)

                category_raw = " > ".join(x for x in [col.replace("-", " "), product_type] if x)
                color = _extract_color_from_yame(tags, title)
                material = _extract_material_from_yame(title, p.get("body_html") or "")
                vendor = (p.get("vendor") or brand_default).strip()
                if vendor.lower() in ("yame.vn", "yame"):
                    vendor = "YaMe"

                # YaMe chủ yếu thời trang nam / unisex
                gender_hint = "Men"
                if any("unisex" in t.lower() for t in tags) or "unisex" in title.lower():
                    gender_hint = "Unisex"
                elif any("nữ" in t.lower() for t in tags):
                    gender_hint = "Women"

                seen_urls.add(product_url)
                col_count += 1
                yielded += 1
                yield {
                    "source": "yame",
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
            if len(products) < 250:
                break
            page += 1
