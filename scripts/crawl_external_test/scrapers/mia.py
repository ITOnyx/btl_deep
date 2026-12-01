"""Scraper cho MIA.vn (https://mia.vn) qua sitemap công khai + HTML/breadcrumb.
Chuyên Vali (Trolley Bag), Balo (Backpacks), Túi du lịch (Duffel Bag), Túi chống sốc (Laptop Bag),
Túi đeo chéo (Messenger Bag), Phụ kiện du lịch (Travel Accessory).
"""
from __future__ import annotations

import random
import re
from typing import Any, Dict, Iterator, List, Set
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from ..common import PoliteHttpClient


def crawl_mia(
    client: PoliteHttpClient,
    src_cfg: Dict[str, Any],
    limit: int,
    seen_urls: Set[str],
    seed: int = 42,
) -> Iterator[Dict[str, Any]]:
    sitemap_url = src_cfg.get("sitemap_url", "https://mia.vn/sitemap/products.xml")
    brand_default = src_cfg.get("brand_default", "MIA.vn")

    resp = client.get(sitemap_url, check_robots=True)
    if resp is None:
        return

    raw_urls = re.findall(r"<loc>(https?://mia\.vn/san-pham/[^<]+)</loc>", resp.text)
    # Khử trùng biến thể query (?color=...&size=...) để không crawl trùng cùng mẫu sản phẩm
    base_to_url: Dict[str, str] = {}
    for u in raw_urls:
        clean_u = u.replace("&amp;", "&")
        parsed = urlparse(clean_u)
        base_key = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
        if base_key not in base_to_url:
            base_to_url[base_key] = clean_u

    product_urls = list(base_to_url.values())
    rng = random.Random(seed)
    rng.shuffle(product_urls)

    yielded = 0
    for purl in product_urls:
        if yielded >= limit:
            break
        if purl in seen_urls:
            continue

        r = client.get(purl, check_robots=True)
        if r is None:
            continue

        soup = BeautifulSoup(r.text, "html.parser")
        h1 = soup.find("h1")
        title = h1.get_text(" ", strip=True) if h1 else ""
        if not title:
            continue

        # Breadcrumb
        bc_parts: List[str] = []
        for a in soup.select(".breadcrumb a, nav[aria-label*=breadcrumb] a, ol li a"):
            txt = a.get_text(" ", strip=True)
            if txt and txt.lower() not in ("trang chủ", "home", "/") and txt != title and txt not in bc_parts:
                bc_parts.append(txt)
        category_raw = " > ".join(bc_parts)

        # Ảnh chính từ og:image + gallery mia.vn/media/uploads
        imgs: List[str] = []
        og = soup.find("meta", property="og:image")
        if og and og.get("content") and og["content"].startswith("http"):
            imgs.append(og["content"])
        for img in soup.find_all("img"):
            src = img.get("src") or img.get("data-src") or ""
            if "mia.vn/media/uploads/" in src and "logo" not in src.lower() and src not in imgs:
                imgs.append(src)
        if not imgs:
            continue

        # Màu sắc từ query param hoặc title
        color = ""
        m_col = re.search(
            r"\b(Black|White|Grey|Blue|Navy|Red|Pink|Green|Yellow|Brown|Beige|Silver|Gold|Orange|Purple|"
            r"Đen|Trắng|Xám|Xanh|Đỏ|Hồng|Vàng|Nâu|Be|Bạc|Cam|Tím)\b",
            title,
            flags=re.IGNORECASE,
        )
        if m_col:
            color = m_col.group(1).strip()

        material = ""
        full_text = soup.get_text(" ", strip=True)
        m_mat = re.search(r"Chất liệu\s*[:\-]\s*([^.\n;]{2,60})", full_text, flags=re.IGNORECASE)
        if m_mat:
            material = m_mat.group(1).strip()

        seen_urls.add(purl)
        yielded += 1
        yield {
            "source": "mia",
            "product_url": purl,
            "image_url": imgs[0],
            "alt_image_url": imgs[1] if len(imgs) > 1 else "",
            "title_raw": title,
            "title_vi": title,
            "category_raw": category_raw,
            "tags_raw": "",
            "gender_hint": "Unisex",  # Vali / balo / túi du lịch MIA là unisex trừ khi title ghi rõ nam/nữ/bé
            "color": color,
            "material": material,
            "brand": brand_default,
        }
