"""
Scraper Crawl v4: lấy TỪNG BIẾN THỂ MÀU của sản phẩm làm một bản ghi (crawl_v3 chỉ lấy ảnh đầu tiên của sản phẩm),
để bổ sung các tổ hợp (loại, giới, màu) còn thiếu trong kho demo (vd. kho gộp không có áo nỉ màu vàng nào).

- Nguồn: 6 cửa hàng có /products.json công khai (NEW_STORES của crawl_v3).
- Định dạng hỗ trợ:
    Sapo/Bizweb   : variants[i].option{k} = màu, variants[i].featured_image.src = ảnh của màu; images là list[str]
    Shopify/Haravan: variants[i].featured_image / image_id, hoặc images[j].variant_ids chứa id biến thể
- Mỗi (sản phẩm, màu) lấy MỘT ảnh: ảnh gắn với biến thể đầu tiên có màu đó. Màu không xác định được ảnh -> bỏ.
- product_url = <url sản phẩm>?mau=<màu>: URL gốc (bỏ phần sau '?') vẫn dùng để loại sản phẩm đã có trong
  crawl_v2 / external_test / crawl_v3 (kể cả các màu khác của sản phẩm crawl_v3, tránh lộ đáp án khi lấy ảnh
  crawl_v3 làm truy vấn CIR).
"""
from __future__ import annotations

import random
import re
from typing import Any, Dict, Iterator, List, Optional, Set
from urllib.parse import quote

from .common import PoliteHttpClient
from .scrapers import _extract_price_from_json_product
from .scrapers_v3 import _DENY_ALL, NEW_STORES

_COLOUR_OPT = re.compile(r"(màu|mau|color|colour)", re.I)


def _norm_src(src: Optional[str]) -> Optional[str]:
    if not src:
        return None
    return ("https:" + src) if src.startswith("//") else src


def colourway_images(p: Dict[str, Any]) -> List[tuple]:
    """[(tên màu, url ảnh)] theo thứ tự xuất hiện; rỗng nếu sản phẩm không có tùy chọn màu."""
    opts = p.get("options") or []
    pos = None
    for i, o in enumerate(opts):
        name = o.get("name") if isinstance(o, dict) else str(o)
        if name and _COLOUR_OPT.search(str(name)):
            pos = (o.get("position") if isinstance(o, dict) and o.get("position") else i + 1)
            break
    if pos is None:
        return []
    key = f"option{pos}"
    images = p.get("images") or []
    by_id = {im.get("id"): im.get("src") for im in images if isinstance(im, dict)}
    by_variant = {}
    for im in images:
        if isinstance(im, dict):
            for vid in im.get("variant_ids") or []:
                by_variant.setdefault(vid, im.get("src"))
    out, seen = [], set()
    for v in p.get("variants") or []:
        colour = (v.get(key) or "").strip()
        if not colour or colour.lower() in seen:
            continue
        fi = v.get("featured_image")
        src = (fi.get("src") if isinstance(fi, dict) else fi) or by_id.get(v.get("image_id")) or by_variant.get(v.get("id"))
        src = _norm_src(src)
        if not src:
            continue
        seen.add(colour.lower())
        out.append((colour, src))
    return out


def make_colourway_scraper(source_name: str):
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
                    purl = f"{base}/products/{h}" if p.get("handle") else f"{base}/{h}"
                    if purl in seen_urls:
                        continue
                    title = (p.get("title") or p.get("name") or "").strip()
                    text = f"{p.get('product_type', '')} {title}".lower()
                    if not title or any(k in text for k in _DENY_ALL):
                        continue
                    tags = p.get("tags") or ""
                    tags_str = ", ".join(map(str, tags)) if isinstance(tags, list) else str(tags)
                    for colour, src in colourway_images(p):
                        if yielded >= limit:
                            return
                        curl = f"{purl}?mau={quote(colour)}"
                        if curl in seen_urls:
                            continue
                        seen_urls.add(curl)
                        yielded += 1
                        yield {
                            "source": source_name,
                            "brand": meta["brand"],
                            "product_url": curl,
                            "image_url": src,
                            "product_name": title,
                            "category_raw": (p.get("product_type") or "").strip(),
                            "tags_raw": tags_str,
                            "gender_hint": meta["default_gender"],
                            "color_raw": colour,
                            "price": _extract_price_from_json_product(p) or str(p.get("price", "")),
                        }
            if got_any:
                return

    return _crawl


SCRAPERS_V4: Dict[str, Any] = {name: make_colourway_scraper(name) for name in NEW_STORES}


# ---------------------------------------------------------------------------------------------------------------
# Đồ NAM: Coolmate (biến thể màu trong dữ liệu trang) và YaMe (mỗi màu là một sản phẩm riêng)
# ---------------------------------------------------------------------------------------------------------------
import unicodedata  # noqa: E402

from bs4 import BeautifulSoup  # noqa: E402

from .scrapers import SOURCE_DEFAULTS, make_json_store_scraper  # noqa: E402

_NOT_MEN = re.compile(r"\b(nữ|nu|bé|be gai|be trai|trẻ em|tre em|kid|kids|women|girl|boy)\b", re.I)
_COOLMATE_IMG = "https://mcdn.coolmate.me"
# bỏ tất và phụ kiện thể thao: chỗ thiếu trong kho là QUẦN ÁO (áo nỉ, áo khoác, áo len, quần...)
_SKIP_ACC = re.compile(r"(vớ|vo|tất|tat|bó chân|bo chan|băng đeo|bang deo|găng|gang tay|khẩu trang|khau trang|bình|binh nuoc|túi|tui|balo|nón|non|mũ)", re.I)


def _slug(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower()).replace("đ", "d")
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def coolmate_colourways(html: str) -> tuple:
    """(tên sản phẩm, danh mục, [(màu, url ảnh)]) từ trang sản phẩm Coolmate. Ảnh của một màu = ảnh đầu tiên có
    tên tệp chứa slug màu (vd. '...-xam_2.jpg' cho 'Xám nhạt' thử 'xam-nhat' rồi 'xam'); không khớp thì bỏ màu đó."""
    t = html.replace('\\"', '"')
    m_opt = re.search(r'"options":\[\{"title":"Màu sắc","option_id":"color"[^\]]*?"values":\[([^\]]*)\]', t)
    m_img = re.search(r'"images":\[((?:\{"id":"[^"]*","src":"[^"]+"\},?)+)\]', t)
    if not m_opt or not m_img:
        return "", "", []
    colours = re.findall(r'"([^"]+)"', m_opt.group(1))
    srcs = re.findall(r'"src":"([^"]+)"', m_img.group(1))
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find("h1")
    title = h1.get_text(" ", strip=True) if h1 else ""
    m_cat = re.search(r'"category":\{"[^}]*"title":"([^"]+)"', t)
    category = m_cat.group(1).strip() if m_cat else ""
    out = []
    for c in colours:
        s = _slug(c)
        cands = [s] + ([s.split("-")[0]] if "-" in s else [])
        hit = None
        for cand in cands:
            for src in srcs:
                base = src.rsplit("/", 1)[-1].lower()
                if re.search(rf"-{re.escape(cand)}(?:[_.\-]|\d)", base):
                    hit = src
                    break
            if hit:
                break
        if hit:
            out.append((c, hit if hit.startswith("http") else _COOLMATE_IMG + hit))
    return title, category, out


def crawl_coolmate_colourways(client: PoliteHttpClient, limit: int, seen_urls: Set[str], seed: int = 42) -> Iterator[Dict[str, Any]]:
    urls: List[str] = []
    for sm in ("https://www.coolmate.me/sitemap/product0.xml", "https://www.coolmate.me/sitemap/product1.xml",
               "https://www.coolmate.me/sitemap/product2.xml"):
        r = client.get(sm, check_robots=True)
        if r is not None:
            urls += re.findall(r"<loc>(https?://[^<]+/product/[^<]+)</loc>", r.text)
    random.Random(seed).shuffle(urls)
    yielded = 0
    for purl in urls:
        if yielded >= limit:
            return
        if purl in seen_urls or _NOT_MEN.search(purl.replace("-", " ")) or _SKIP_ACC.search(purl.replace("-", " ")):
            continue
        r = client.get(purl, check_robots=True)
        if r is None:
            continue
        title, category, cws = coolmate_colourways(r.text)
        text = f"{category} {title}".lower()
        if not title or _NOT_MEN.search(title) or _SKIP_ACC.search(title) or any(k in text for k in _DENY_ALL):
            continue
        seen_urls.add(purl)
        for colour, src in cws:
            if yielded >= limit:
                return
            curl = f"{purl}?mau={quote(colour)}"
            if curl in seen_urls:
                continue
            seen_urls.add(curl)
            yielded += 1
            yield {"source": "coolmate", "brand": "Coolmate", "product_url": curl, "image_url": src,
                   "product_name": title, "category_raw": category or purl.rstrip("/").split("/")[-1].replace("-", " "),
                   "tags_raw": "", "gender_hint": "Men", "color_raw": colour, "price": ""}


def crawl_yame_men(client: PoliteHttpClient, limit: int, seen_urls: Set[str], seed: int = 42) -> Iterator[Dict[str, Any]]:
    """YaMe: mỗi màu đã là một sản phẩm riêng (tùy chọn chỉ có Size) -> lấy sản phẩm MỚI, bỏ đồ nữ/trẻ em."""
    n = 0
    for cand in make_json_store_scraper("yame")(client=client, limit=limit * 3, seen_urls=seen_urls, seed=seed):
        text = f"{cand.get('category_raw', '')} {cand.get('product_name', '')}".lower()
        if (_NOT_MEN.search(cand.get("product_name", "")) or _SKIP_ACC.search(cand.get("product_name", ""))
                or any(k in text for k in _DENY_ALL)):
            continue
        yield cand
        n += 1
        if n >= limit:
            return


assert "yame" in SOURCE_DEFAULTS
SCRAPERS_V4["coolmate"] = crawl_coolmate_colourways
SCRAPERS_V4["yame"] = crawl_yame_men
