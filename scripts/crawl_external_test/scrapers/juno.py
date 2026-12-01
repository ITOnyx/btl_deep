"""Scraper cho Juno (https://juno.vn) qua sitemap công khai + JSON-LD Product + breadcrumb."""
from __future__ import annotations

import json
import random
import re
from typing import Any, Dict, Iterator, List, Set

from bs4 import BeautifulSoup

from ..common import PoliteHttpClient


def _parse_juno_description(desc: str) -> Dict[str, str]:
    out = {"color": "", "material": "", "style": ""}
    if not desc:
        return out
    m_col = re.search(r"Màu sắc\s*:\s*([^\n]+?)(?:\s+Kiểu dáng|\s+Chất liệu|\s+Kích cỡ|$)", desc)
    if m_col:
        out["color"] = m_col.group(1).strip()
    m_mat = re.search(r"Chất liệu\s*:\s*([^\n]+?)(?:\s+Kích cỡ|\s+Thiết kế|\s+Sản xuất|$)", desc)
    if m_mat:
        out["material"] = m_mat.group(1).strip()
    m_sty = re.search(r"Kiểu dáng\s*:\s*([^\n]+?)(?:\s+Chất liệu|\s+Kích cỡ|$)", desc)
    if m_sty:
        out["style"] = m_sty.group(1).strip()
    return out


def crawl_juno(
    client: PoliteHttpClient,
    src_cfg: Dict[str, Any],
    limit: int,
    seen_urls: Set[str],
    seed: int = 42,
) -> Iterator[Dict[str, Any]]:
    sitemap_index = src_cfg.get("sitemap_index", "https://juno.vn/sitemap/product")
    brand_default = src_cfg.get("brand_default", "Juno")

    resp = client.get(sitemap_index, check_robots=True)
    if resp is None:
        return
    sub_sitemaps = re.findall(r"<loc>(https?://[^<]+)</loc>", resp.text)
    if not sub_sitemaps:
        sub_sitemaps = [sitemap_index]

    rng = random.Random(seed)
    # Nếu limit nhỏ (pilot), lấy rải đều từ nhiều sub-sitemap để đa dạng giày/túi/ví/kính
    rng.shuffle(sub_sitemaps)

    product_urls: List[str] = []
    max_sitemaps = len(sub_sitemaps) if limit > 50 else min(5, len(sub_sitemaps))
    for sm_url in sub_sitemaps[:max_sitemaps]:
        r_sm = client.get(sm_url, check_robots=True)
        if r_sm is None:
            continue
        urls = re.findall(r"<loc>(https?://[^<]+/products/[^<]+)</loc>", r_sm.text)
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
        ld_prod: Dict[str, Any] = {}
        for s in soup.find_all("script", type="application/ld+json"):
            if not s.string:
                continue
            try:
                obj = json.loads(s.string)
                if isinstance(obj, dict) and obj.get("@type") == "Product":
                    ld_prod = obj
                    break
            except Exception:
                continue

        title = (ld_prod.get("name") or "").strip()
        if not title:
            h1 = soup.find("h1")
            title = h1.get_text(strip=True) if h1 else ""
        if not title:
            continue

        # Lấy ảnh từ JSON-LD hoặc og:image
        imgs = ld_prod.get("image") or []
        if isinstance(imgs, str):
            imgs = [imgs]
        if not imgs:
            og = soup.find("meta", property="og:image")
            if og and og.get("content"):
                imgs = [og["content"]]
        imgs = [u for u in imgs if isinstance(u, str) and u.startswith("http")]
        if not imgs:
            continue

        # Breadcrumb
        bc_parts: List[str] = []
        for el in soup.select("ol li a, .breadcrumb a"):
            txt = el.get_text(" ", strip=True)
            if txt and txt not in ("/", "Trang chủ") and txt not in bc_parts:
                bc_parts.append(txt)
        desc_info = _parse_juno_description(ld_prod.get("description") or "")
        if desc_info["style"] and desc_info["style"] not in bc_parts:
            bc_parts.append(desc_info["style"])
        if not bc_parts and ld_prod.get("category"):
            bc_parts.append(str(ld_prod["category"]))

        category_raw = " > ".join(bc_parts)
        seen_urls.add(purl)
        yielded += 1
        yield {
            "source": "juno",
            "product_url": purl,
            "image_url": imgs[0],
            "alt_image_url": imgs[1] if len(imgs) > 1 else "",
            "title_raw": title,
            "title_vi": title,
            "category_raw": category_raw,
            "tags_raw": "",
            "gender_hint": "Women",  # Juno là thương hiệu thời trang nữ
            "color": desc_info["color"],
            "material": desc_info["material"],
            "brand": brand_default,
        }
