"""
Scraper bổ sung cho Crawl v3 (tập test ngoài miền mới). KHÔNG sửa scrapers.py của crawl_v2 để giữ tái lập.
- Thương hiệu mới (Haravan/Shopify /products.json công khai): pantio, cardina, oldsailor, teelab, dottie, chautfifth.
- ivymoda_v3: ưu tiên danh mục NAM / trẻ em / quần jean nữ (crawl_v2 chỉ lấy danh mục nữ).
- matkinhshady: chỉ giữ Kính mát (bỏ gọng kính cận / tròng kính).
Các nguồn còn lại dùng lại scraper của crawl_v2; URL đã có trong crawl_v2 bị loại qua seen_urls.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterator, List, Set, Tuple

from bs4 import BeautifulSoup

from .common import PoliteHttpClient
from .scrapers import _COLOR_RE, SCRAPERS

NEW_STORES: Dict[str, Dict[str, Any]] = {
    "pantio": {"base_url": "https://pantio.vn", "brand": "Pantio", "default_gender": "Women"},
    "cardina": {"base_url": "https://cardina.vn", "brand": "Cardina", "default_gender": "Women"},
    "oldsailor": {"base_url": "https://oldsailor.com.vn", "brand": "Old Sailor", "default_gender": "Men"},
    "teelab": {"base_url": "https://teelab.vn", "brand": "Teelab", "default_gender": "Unisex"},
    "dottie": {"base_url": "https://dottie.vn", "brand": "Dottie", "default_gender": "Women"},
    "chautfifth": {"base_url": "https://chautfifth.com", "brand": "Chautfifth", "default_gender": "Women"},
}
import random

from .scrapers import _extract_color_from_json_product, _extract_price_from_json_product


def make_generic_store_scraper(source_name: str):
    """Haravan/Shopify (handle/title, images[{src}]) và Bizweb/Sapo (alias/name, images[str]).
    Thử /products.json rồi /collections/all/products.json; dừng khi trang không còn sản phẩm mới."""
    meta = NEW_STORES[source_name]

    def _crawl(client: PoliteHttpClient, limit: int, seen_urls: Set[str], seed: int = 42) -> Iterator[Dict[str, Any]]:
        base = meta["base_url"].rstrip("/")
        rng = random.Random(seed)
        yielded = 0
        for path in ("/products.json", "/collections/all/products.json"):
            got_any = False
            handles: Set[str] = set()
            for page in range(1, 120):
                if yielded >= limit:
                    return
                resp = client.get(f"{base}{path}?limit=250&page={page}", check_robots=True, extra_delay_sec=0.3)
                if resp is None:
                    break
                try:
                    products = resp.json().get("products") or []
                except Exception:
                    break
                fresh = [p for p in products if (p.get("handle") or p.get("alias")) and (p.get("handle") or p.get("alias")) not in handles]
                if not fresh:
                    break
                got_any = True
                rng.shuffle(fresh)
                for p in fresh:
                    h = p.get("handle") or p.get("alias")
                    handles.add(h)
                    if yielded >= limit:
                        return
                    purl = f"{base}/products/{h}" if p.get("handle") else f"{base}/{h}"
                    if purl in seen_urls:
                        continue
                    imgs = []
                    for im in p.get("images") or []:
                        src = im if isinstance(im, str) else (im.get("src") if isinstance(im, dict) else None)
                        if src:
                            imgs.append(("https:" + src) if src.startswith("//") else src)
                    title = (p.get("title") or p.get("name") or "").strip()
                    if not imgs or not title:
                        continue
                    tags = p.get("tags") or ""
                    tags_str = ", ".join(map(str, tags)) if isinstance(tags, list) else str(tags)
                    seen_urls.add(purl)
                    yielded += 1
                    yield {
                        "source": source_name,
                        "brand": meta["brand"],
                        "product_url": purl,
                        "image_url": imgs[0],
                        "product_name": title,
                        "category_raw": (p.get("product_type") or "").strip(),
                        "tags_raw": tags_str,
                        "gender_hint": meta["default_gender"],
                        "color_raw": _extract_color_from_json_product(p, title, tags_str),
                        "price": _extract_price_from_json_product(p) or str(p.get("price", "")),
                    }
            if got_any:
                return

    return _crawl

_DENY_ALL = ["quà tặng", "gift", "packaging", "bao bì", "voucher", "thẻ quà", "charm", "dây đeo túi", "bag strap", "shoes strap"]
_DENY_EYEWEAR = ["gọng", "tròng", "kính cận", "lens"]


def _filtered(base_fn, deny: List[str]):
    def _crawl(client: PoliteHttpClient, limit: int, seen_urls: Set[str], seed: int = 42) -> Iterator[Dict[str, Any]]:
        n = 0
        # Lấy dư ứng viên vì một phần bị lọc theo loại
        for cand in base_fn(client=client, limit=limit * 3, seen_urls=seen_urls, seed=seed):
            text = f"{cand.get('category_raw', '')} {cand.get('product_name', '')}".lower()
            if any(k in text for k in deny):
                continue
            yield cand
            n += 1
            if n >= limit:
                return
    return _crawl


IVY_V3_CATEGORIES: List[Tuple[str, str, str, int]] = [
    ("ao-so-mi-nam", "Nam > Áo > Áo sơ mi nam", "Men", 15),
    ("ao-polo-nam", "Nam > Áo > Áo polo nam", "Men", 15),
    ("ao-thun-nam", "Nam > Áo > Áo thun nam", "Men", 15),
    ("ao-khoac-nam", "Nam > Áo khoác > Áo khoác nam", "Men", 12),
    ("ao-len-nam", "Nam > Áo > Áo len nam", "Men", 10),
    ("quan-dai-nam", "Nam > Quần > Quần tây dài nam", "Men", 12),
    ("quan-jean-nam", "Nam > Quần > Quần jean nam", "Men", 10),
    ("quan-lung-nam", "Nam > Quần > Quần short nam", "Men", 10),
    ("quan-jean-nu", "Nữ > Quần > Quần jean nữ", "Women", 12),
    ("hang-moi-ve-tre-em", "Trẻ em > Quần áo trẻ em", "", 10),
    ("nam", "Nam > Thời trang nam", "Men", 40),
]


def crawl_ivymoda_v3(client: PoliteHttpClient, limit: int, seen_urls: Set[str], seed: int = 42) -> Iterator[Dict[str, Any]]:
    yielded = 0
    for slug, cat_label, gender_hint, max_pages in IVY_V3_CATEGORIES:
        if yielded >= limit:
            break
        empty_pages = 0
        for page in range(1, max_pages + 1):
            if yielded >= limit:
                break
            url = f"https://ivymoda.com/danh-muc/{slug}" if page == 1 else f"https://ivymoda.com/danh-muc/{slug}/{page}"
            resp = client.get(url, check_robots=True)
            if resp is None:
                break
            soup = BeautifulSoup(resp.text, "html.parser")
            cards = soup.select("div.product, .item-new-prod .product")
            if not cards:
                break
            new_in_page = 0
            for card in cards:
                if yielded >= limit:
                    break
                a_el = card.select_one("h3.title-product a") or card.select_one(".thumb-product a")
                if not a_el or not a_el.get("href"):
                    continue
                purl = a_el["href"].strip()
                if purl.startswith("/"):
                    purl = f"https://ivymoda.com{purl}"
                if purl in seen_urls:
                    continue
                title = a_el.get_text(" ", strip=True)
                img_el = card.select_one(".thumb-product img")
                if not img_el:
                    continue
                title = title or (img_el.get("alt") or "").strip()
                if not title:
                    continue
                img_src = (img_el.get("src") or img_el.get("data-original") or "").strip()
                if not img_src or "pubcdn.ivymoda.com" not in img_src:
                    continue
                img_hi = img_src.replace("/thumab/400/", "/thumab/1400/")
                price_el = card.select_one(".price-product ins span") or card.select_one(".price-product span")
                price = re.sub(r"[^\d]", "", price_el.get_text(strip=True)) if price_el else ""
                m_col = _COLOR_RE.search(title)
                seen_urls.add(purl)
                new_in_page += 1
                yielded += 1
                yield {
                    "source": "ivymoda_v3",
                    "brand": "IVY moda",
                    "product_url": purl,
                    "image_url": img_hi,
                    "product_name": title,
                    "category_raw": cat_label,
                    "tags_raw": "",
                    "gender_hint": gender_hint,
                    "color_raw": m_col.group(1).strip() if m_col else "",
                    "price": price,
                }
            empty_pages = empty_pages + 1 if new_in_page == 0 else 0
            if empty_pages >= 3:
                break


SCRAPERS_V3: Dict[str, Any] = {
    **{name: _filtered(make_generic_store_scraper(name), _DENY_ALL) for name in NEW_STORES},
    "ivymoda_v3": crawl_ivymoda_v3,
    "matkinhshady": _filtered(SCRAPERS["matkinhshady"], _DENY_ALL + _DENY_EYEWEAR),
    "coolmate": SCRAPERS["coolmate"],
    "yame": _filtered(SCRAPERS["yame"], _DENY_ALL),
    "watchstore": _filtered(SCRAPERS["watchstore"], _DENY_ALL),
    "aristino": _filtered(SCRAPERS["aristino"], _DENY_ALL),
    "bitis": _filtered(SCRAPERS["bitis"], _DENY_ALL),
    "rabity": _filtered(SCRAPERS["rabity"], _DENY_ALL),
    "mia": SCRAPERS["mia"],
}
