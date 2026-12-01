"""Scraper cho Biti's (https://bitis.com.vn) qua Haravan/Shopify public JSON API, tuân thủ robots.txt."""
from __future__ import annotations

import re
from typing import Any, Dict, Iterator, List, Set

from ..common import PoliteHttpClient


def _extract_color_from_bitis(p: Dict[str, Any], title: str) -> str:
    variants = p.get("variants") or []
    if variants:
        opt1 = (variants[0].get("option1") or "").strip()
        if opt1 and not opt1.isdigit() and opt1.lower() not in ("default title", "mặc định"):
            return opt1
    m = re.search(r"Màu\s+([A-Za-zÀ-ỹ\s]+?)(?:\s+[A-Z0-9]{5,}|$)", title)
    return m.group(1).strip() if m else ""


def _extract_material_from_bitis(body_html: str) -> str:
    if not body_html:
        return ""
    text = re.sub(r"<[^>]+>", " ", body_html)
    m = re.search(r"Chất liệu\s*[:\-]\s*([^.\n;]{2,60})", text, flags=re.IGNORECASE)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()
    return ""


def crawl_bitis(
    client: PoliteHttpClient,
    src_cfg: Dict[str, Any],
    limit: int,
    seen_urls: Set[str],
) -> Iterator[Dict[str, Any]]:
    base_url = src_cfg["base_url"].rstrip("/")
    collections: List[str] = list(src_cfg.get("collections", []))
    brand_default = src_cfg.get("brand_default", "Biti's")

    # Kiểm tra các collection có tồn tại không; nếu không đủ thì bổ sung từ /collections/all
    per_col_quota = max(2, (limit // max(1, len(collections))) + 2)
    yielded = 0

    all_cols = collections + ["all"]
    for col in all_cols:
        if yielded >= limit:
            break
        col_quota = (limit - yielded) if col == "all" else per_col_quota
        col_count = 0
        page = 1
        while col_count < col_quota and yielded < limit:
            url = f"{base_url}/collections/{col}/products.json?limit=50&page={page}"
            resp = client.get(url, check_robots=True)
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
                if col_count >= col_quota or yielded >= limit:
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
                tags = p.get("tags") or ""
                tags_str = ", ".join(tags) if isinstance(tags, list) else str(tags)

                category_raw = " > ".join(
                    x for x in [col.replace("-", " ") if col != "all" else "", product_type] if x
                )
                color = _extract_color_from_bitis(p, title)
                material = _extract_material_from_bitis(p.get("body_html") or "")
                vendor = (p.get("vendor") or brand_default).strip()

                seen_urls.add(product_url)
                col_count += 1
                yielded += 1
                yield {
                    "source": "bitis",
                    "product_url": product_url,
                    "image_url": images[0],
                    "alt_image_url": images[1] if len(images) > 1 else "",
                    "title_raw": title,
                    "title_vi": title,
                    "category_raw": category_raw,
                    "tags_raw": tags_str,
                    "gender_hint": "",
                    "color": color,
                    "material": material,
                    "brand": vendor,
                }
            if len(products) < 50:
                break
            page += 1
