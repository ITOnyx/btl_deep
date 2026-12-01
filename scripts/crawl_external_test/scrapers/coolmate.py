"""Scraper cho Coolmate (https://www.coolmate.me) qua sitemap công khai + HTML/RSC."""
from __future__ import annotations

import random
import re
from typing import Any, Dict, Iterator, List, Set

from bs4 import BeautifulSoup

from ..common import PoliteHttpClient


def _extract_coolmate_color(text: str, image_url: str) -> str:
    # Thường xuất hiện trong tên file ảnh hoặc tiêu đề (vd: ...-den.jpg, ...-trang.jpg)
    m = re.search(
        r"\b(Đen|Trắng|Xám|Xanh\s+Navy|Xanh\s+Đen|Xanh\s+Dương|Xanh\s+Rêu|Xanh\s+Lá|Be|Kem|Nâu|Đỏ|Vàng|Hồng|Tím|Cam)\b",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1)
    slug_map = {
        "-den": "Đen",
        "-trang": "Trắng",
        "-xam": "Xám",
        "-navy": "Xanh Navy",
        "-xanh-den": "Xanh Đen",
        "-xanh-duong": "Xanh Dương",
        "-xanh-reu": "Xanh Rêu",
        "-be": "Be",
        "-nau": "Nâu",
        "-do": "Đỏ",
        "-hong": "Hồng",
    }
    low_u = (image_url or "").lower()
    for k, v in slug_map.items():
        if k in low_u:
            return v
    return ""


def crawl_coolmate(
    client: PoliteHttpClient,
    src_cfg: Dict[str, Any],
    limit: int,
    seen_urls: Set[str],
    seed: int = 42,
) -> Iterator[Dict[str, Any]]:
    sitemaps: List[str] = list(
        src_cfg.get(
            "sitemaps",
            [
                "https://www.coolmate.me/sitemap/product0.xml",
                "https://www.coolmate.me/sitemap/product1.xml",
            ],
        )
    )
    brand_default = src_cfg.get("brand_default", "Coolmate")

    product_urls: List[str] = []
    for sm_url in sitemaps:
        r_sm = client.get(sm_url, check_robots=True)
        if r_sm is None:
            continue
        urls = re.findall(r"<loc>(https?://[^<]+/product/[^<]+)</loc>", r_sm.text)
        product_urls.extend(urls)
        if len(product_urls) >= limit * 4:
            break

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
        if not title and soup.title:
            title = soup.title.get_text(strip=True).replace(" - Coolmate", "").strip()
        if not title:
            continue

        # Lấy ảnh sản phẩm chính từ og:image và gallery mcdn.coolmate.me
        imgs: List[str] = []
        og = soup.find("meta", property="og:image")
        if og and og.get("content") and "mcdn.coolmate.me" in og["content"]:
            imgs.append(og["content"])
        for img in soup.find_all("img"):
            src = img.get("src") or ""
            if (
                "mcdn.coolmate.me" in src
                and "handle_cert" not in src
                and "dmca" not in src
                and "logo" not in src.lower()
                and src not in imgs
            ):
                imgs.append(src)
        if not imgs:
            continue

        # Lấy breadcrumb/category từ HTML RSC payload nếu có
        unescaped = r.text.replace('\\"', '"')
        bc_parts: List[str] = []
        m_cat = re.search(r'"category":\{"[^}]*"title":"([^"]+)"', unescaped)
        if m_cat:
            bc_parts.append(m_cat.group(1).strip())
        # Cũng lấy slug URL để bổ trợ category_raw nếu không có breadcrumb rõ
        slug = purl.rstrip("/").split("/")[-1].replace("-", " ")
        category_raw = " > ".join(bc_parts) if bc_parts else slug

        # Chất liệu
        material = ""
        m_mat = re.search(
            r"\b(Cotton\s*\d*%?|Polyester|Excool|Bamboo|Modal|Spandex|Nylon|Linen|Kaki|Denim|Len|Nỉ)\b",
            f"{title} {unescaped[:5000]}",
            flags=re.IGNORECASE,
        )
        if m_mat:
            material = m_mat.group(1).strip()

        color = _extract_coolmate_color(title, imgs[0])

        seen_urls.add(purl)
        yielded += 1
        yield {
            "source": "coolmate",
            "product_url": purl,
            "image_url": imgs[0],
            "alt_image_url": imgs[1] if len(imgs) > 1 else "",
            "title_raw": title,
            "title_vi": title,
            "category_raw": category_raw,
            "tags_raw": "",
            "gender_hint": "",
            "color": color,
            "material": material,
            "brand": brand_default,
        }
