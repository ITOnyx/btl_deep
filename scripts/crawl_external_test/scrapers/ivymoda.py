"""Scraper cho IVY moda (https://ivymoda.com) qua sitemap công khai + HTML/breadcrumb."""
from __future__ import annotations

import random
import re
from typing import Any, Dict, Iterator, List, Set

from bs4 import BeautifulSoup

from ..common import PoliteHttpClient


def crawl_ivymoda(
    client: PoliteHttpClient,
    src_cfg: Dict[str, Any],
    limit: int,
    seen_urls: Set[str],
    seed: int = 42,
) -> Iterator[Dict[str, Any]]:
    sitemap_index = src_cfg.get("sitemap_index", "https://ivymoda.com/sitemap.xml")
    brand_default = src_cfg.get("brand_default", "IVY moda")

    resp = client.get(sitemap_index, check_robots=True)
    if resp is None:
        return
    all_sitemaps = re.findall(r"<loc>(https?://[^<]+)</loc>", resp.text)
    prod_sitemaps = [u for u in all_sitemaps if "/sitemap/product/" in u]
    if not prod_sitemaps:
        return

    rng = random.Random(seed)
    rng.shuffle(prod_sitemaps)

    product_urls: List[str] = []
    max_sitemaps = len(prod_sitemaps) if limit > 50 else min(3, len(prod_sitemaps))
    for sm_url in prod_sitemaps[:max_sitemaps]:
        r_sm = client.get(sm_url, check_robots=True)
        if r_sm is None:
            continue
        urls = re.findall(r"<loc>(https?://[^<]+/sanpham/[^<]+)</loc>", r_sm.text)
        product_urls.extend(urls)
        if len(product_urls) >= limit * 3:
            break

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
        for a in soup.select(".breadcrumb__list a, .breadcrumb a, ul.breadcrumb li a"):
            txt = a.get_text(" ", strip=True)
            if txt and txt.lower() != "trang chủ" and txt != title and txt not in bc_parts:
                bc_parts.append(txt)
        category_raw = " > ".join(bc_parts)

        # Ảnh sản phẩm độ phân giải cao (1400px trên pubcdn.ivymoda.com)
        imgs: List[str] = []
        for img in soup.find_all("img"):
            src = img.get("src") or img.get("data-src") or ""
            if "pubcdn.ivymoda.com/files/product/" in src and src not in imgs:
                imgs.append(src)
        if not imgs:
            og = soup.find("meta", property="og:image")
            if og and og.get("content"):
                imgs = [og["content"]]
        if not imgs:
            continue

        # Màu sắc
        color = ""
        color_el = soup.select_one(".product-detail__color, [class*=color] p")
        if color_el:
            ct = color_el.get_text(" ", strip=True)
            m = re.search(r"Màu sắc\s*:\s*([^\n|]+)", ct, flags=re.IGNORECASE)
            if m:
                color = m.group(1).strip()

        # Chất liệu (nếu có trong mô tả chi tiết)
        material = ""
        full_text = soup.get_text(" ", strip=True)
        m_mat = re.search(r"Chất liệu\s*[:\-]\s*([^.\n;]{2,60})", full_text, flags=re.IGNORECASE)
        if m_mat:
            material = m_mat.group(1).strip()

        # Giới tính từ breadcrumb (IVY moda có NỮ / NAM / TRẺ EM)
        gender_hint = ""
        bc_low = category_raw.lower()
        if "nữ" in bc_low:
            gender_hint = "Women"
        elif "nam" in bc_low:
            gender_hint = "Men"

        seen_urls.add(purl)
        yielded += 1
        yield {
            "source": "ivymoda",
            "product_url": purl,
            "image_url": imgs[0],
            "alt_image_url": imgs[1] if len(imgs) > 1 else "",
            "title_raw": title,
            "title_vi": title,
            "category_raw": category_raw,
            "tags_raw": "",
            "gender_hint": gender_hint,
            "color": color,
            "material": material,
            "brand": brand_default,
        }
