"""Tên phân biệt, thương hiệu, mô tả, URL cửa hàng cho trang người dùng (Pha 3b, V5/V6).

Chỉ ghép từ dữ liệu có thật; giá trị không có trong bảng dịch thì bỏ (không dịch máy, không đoán).
- Sản phẩm crawl: tên trang bán đã làm sạch (bỏ mã SKU, hậu tố thương hiệu, [OUTLET]…); tên không phải tiếng Việt
  (vd. "LW 5524_48/20\" S Black") thì dùng tên ghép từ nhãn.
- Myntra: articleAttributes trong data/fashion-dataset/styles/<id>.json (thuộc tính người bán khai).
- Shopping100k: nhãn trong data/Shopping100k/Attributes/*.txt, CHỈ các giá trị đã soát bằng mắt khớp 4/4 ảnh mẫu
  (scripts/audit_s100k_attributes.py, seed 42). Neckline và fabric lệch Readme nên không dùng.
Tên ≤ 60 ký tự, không có "Không xác định"/"N/A"/mã nội bộ. Dữ liệu tính trước bằng scripts/build_display_meta.py.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from app.i18n_vi import COLOR_VI, translate_article_type, translate_color, translate_gender

MAX_NAME = 60
MAX_FEATURES = 2
_MISSING = {"", "n/a", "na", "none", "nan", "không xác định", "unknown"}

# ----------------------------------------------------------------------------- bảng dịch thuộc tính
# Myntra articleAttributes: (khóa, nhóm, {giá trị: tiếng Việt}); thứ tự = thứ tự ưu tiên khi chọn tối đa 2 đặc điểm.
# Nhóm dùng cho DROP_BY_SOURCE (bỏ cả nhóm khỏi tên một nguồn khi soát bằng mắt thấy sai > 10%).
MYNTRA_ATTRS: Sequence[tuple] = (
    ("Pattern", "pattern", {"Printed": "in họa tiết", "Striped": "kẻ sọc", "Checked": "kẻ caro", "Lace": "ren",
                            "Embroidered": "thêu", "Colourblocked": "phối màu"}),
    ("Print or Pattern Type", "pattern", {"Floral": "họa tiết hoa", "Graphic": "in hình", "Typography": "in chữ",
                                          "Striped": "kẻ sọc", "Horizontal Stripes": "kẻ sọc ngang",
                                          "Checked": "kẻ caro", "Colourblocked": "phối màu"}),
    ("Neck", "neck", {"Polo Collar": "cổ polo", "V-Neck": "cổ tim", "Mandarin Collar": "cổ tàu",
                      "Boat Neck": "cổ thuyền", "Round Neck": "cổ tròn"}),
    ("Collar", "neck", {"Hooded": "có mũ", "Mandarin Collar": "cổ tàu"}),
    ("Sleeve Length", "sleeve", {"Short Sleeves": "tay ngắn", "Long Sleeves": "tay dài", "Sleeveless": "sát nách",
                                 "No Sleeves": "sát nách", "Three-Quarter Sleeves": "tay lửng"}),
    ("Fabric", "material", {"Cotton": "cotton", "Pure Cotton": "cotton", "Linen": "linen", "Silk": "lụa",
                            "Dupion Silk": "lụa"}),
    ("Material", "material", {"Leather": "da", "Synthetic Leather": "da tổng hợp", "Canvas": "vải canvas",
                              "Suede": "da lộn"}),
)
# A3 (đợt 03c): nhiều mã Myntra không có khóa họa tiết trong articleAttributes nhưng tên gốc (productDisplayName,
# do người bán đặt) ghi rõ, vd. "Highlander Men Blue Check Shirt". Chỉ dùng khi articleAttributes không có họa tiết.
MYNTRA_NAME_PATTERNS: Sequence[tuple] = (
    (re.compile(r"\bcheck(?:s|ed)?\b", re.IGNORECASE), "kẻ caro"),
    (re.compile(r"\bstripe[sd]?\b", re.IGNORECASE), "kẻ sọc"),
    (re.compile(r"\bfloral\b", re.IGNORECASE), "họa tiết hoa"),
    (re.compile(r"\bprinted\b", re.IGNORECASE), "in họa tiết"),
)
# A1 (đợt 03c): độ dài tay trong articleAttributes có khi sai (vd. mã 8802 ghi "Long Sleeves" nhưng mô tả của chính
# người bán ghi "half sleeves" và ảnh là tay ngắn). Mô tả nêu độ dài tay khác thuộc tính thì bỏ "tay …" khỏi tên.
SLEEVE_CLASS = {"Short Sleeves": "short", "Long Sleeves": "long", "Sleeveless": "none", "No Sleeves": "none",
                "Three-Quarter Sleeves": "three_quarter"}
_DESC_SLEEVE = (
    (re.compile(r"\b(?:half|short)[\s-]*sleeve", re.IGNORECASE), "short"),
    (re.compile(r"\b(?:full|long)[\s-]*sleeve", re.IGNORECASE), "long"),
    (re.compile(r"\bsleeveless\b", re.IGNORECASE), "none"),
    (re.compile(r"(?:three[\s-]*quarter|3/4)[\s-]*(?:length[\s-]*)?sleeve", re.IGNORECASE), "three_quarter"),
)
# Shopping100k: (tệp thuộc tính, nhóm, {mã: tiếng Việt}); chỉ mã đã soát bằng mắt 20 ảnh/giá trị (seed 42) và sai ≤ 10%
# (reports/hoan_thien/data/s100k_audit20_scores.json). Bỏ sau đợt 03c: 15 Striped "kẻ sọc" (sai 3/20),
# 11 Turndown "cổ bẻ" (sai 3/17).
S100K_ATTRS: Sequence[tuple] = (
    ("pattern", "pattern", {14: "in họa tiết", 6: "họa tiết hoa"}),
    ("collar", "neck", {8: "cổ polo"}),
    ("sleevelen", "sleeve", {6: "tay dài", 7: "tay ngắn", 5: "tay ngắn", 2: "sát nách"}),
)
# A2 (đợt 03c): nhóm đặc điểm bỏ khỏi tên theo nguồn, từ bảng soát bằng mắt 30 sản phẩm/nguồn (seed 42) và
# 20 ảnh/giá trị cho Shopping100k (reports/hoan_thien/data/name_audit_scores.json, s100k_audit20_scores.json).
# - Shopping100k: màu sai 4/30 (13%) -> tên không ghi màu (màu vẫn có ở bộ lọc và trang chi tiết).
# - crawl: màu ghép từ nhãn tự động (", màu X" hoặc tên ghép từ nhãn) sai 6/23 (26%) -> không ghép; màu có sẵn trong tên
#   trang bán đúng 7/7 nên giữ nguyên.
# - Myntra: không thuộc tính nào sai > 10% (màu 2/30).
DROP_BY_SOURCE: Dict[str, frozenset] = {"myntra": frozenset(), "shopping100k": frozenset({"colour"}),
                                        "crawl": frozenset({"colour"})}

_VI_CHARS = set("ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")
_VI_WORDS = {"ao", "quan", "giay", "dep", "tui", "vi", "kinh", "vay", "dam", "non", "mu", "balo", "that", "tat",
             "set", "bo", "gong", "dong", "ho", "khan", "nam", "nu"}
_COLOR_WORDS = sorted({v.lower() for v in COLOR_VI.values()} | {"xanh", "đỏ", "đen", "trắng", "vàng", "hồng", "tím",
                                                                   "nâu", "xám", "cam", "be", "kem", "ghi", "rêu"},
                      key=len, reverse=True)


def _missing(v: Any) -> bool:
    return v is None or str(v).strip().lower() in _MISSING


# ----------------------------------------------------------------------------- hàm thuần (có test)
def truncate(s: str, n: int = MAX_NAME) -> str:
    """Cắt ở ranh giới từ, thêm "…" (tính trong n ký tự)."""
    s = " ".join(str(s).split())
    if len(s) <= n:
        return s
    cut = s[: n - 1]
    if " " in cut:
        cut = cut[: cut.rfind(" ")]
    return cut.rstrip(" -–,.;:/") + "…"


def has_vietnamese(s: str) -> bool:
    low = str(s).lower()
    if any(c in _VI_CHARS for c in low):
        return True
    return bool(set(re.findall(r"[a-z]+", low)) & _VI_WORDS)


def mentions_colour(s: str) -> bool:
    low = f" {str(s).lower()} "
    return any(re.search(rf"(?<![\wà-ỹ]){re.escape(c)}(?![\wà-ỹ])", low) for c in _COLOR_WORDS)


_SKU_HEAD = re.compile(r"^[A-Z]{2,}[A-Z0-9]*\d[A-Z0-9]*\s*[-–]\s*")              # "BAK93837 - "
_BRACKETS = re.compile(r"\[[^\]]*\]|\((?:size|sz|c\d)[^)]*\)", re.IGNORECASE)    # "[OUTLET]", "(Size 21-25)"
_BIG_SIZE = re.compile(r"\s*[-–]\s*big size.*$", re.IGNORECASE)                  # " - Big size upto 5XL ..."
_HASH_CODE = re.compile(r"\s#\S+(?:\s+\d+)?")                                   # " #Y2010 041"
_CODE_TOKEN = re.compile(r"^(?=.*\d)[#A-Za-z0-9._/\"-]{3,}$")                      # ASS079AS3, 903.009, 0OX8205


def clean_crawl_name(name: str, brand: Optional[str] = None, source: Optional[str] = None) -> str:
    """Bỏ mã SKU, [OUTLET]/[Độc quyền…], hậu tố " - THƯƠNG HIỆU", đuôi "Big size…", token mã ở cuối.
    Không thêm chữ nào; chỉ bỏ bớt."""
    s = " ".join(str(name or "").split())
    s = _BRACKETS.sub(" ", s)
    s = _HASH_CODE.sub(" ", f" {s}").strip()
    s = _SKU_HEAD.sub("", s)
    s = _BIG_SIZE.sub("", s)
    for b in {x for x in (brand, source) if x}:
        s = re.sub(rf"\s*[-–]\s*{re.escape(b)}\s*$", "", s, flags=re.IGNORECASE)
    parts = [p for p in re.split(r"\s+[-–]\s+", s) if p.strip()]
    if len(parts) > 1:  # "Áo X - ATGA88554 - 2023": bỏ đoạn chỉ là mã/năm
        parts = [p for p in parts if not all(_CODE_TOKEN.match(t) for t in p.split())] or parts[:1]
        s = " - ".join(parts)
    toks = s.split()
    while len(toks) > 1 and _CODE_TOKEN.match(toks[-1]):
        toks.pop()
    s = " ".join(toks).strip(" -–,.;:")
    return s[:1].upper() + s[1:] if s else ""


def base_name(article_type: Any, gender: Any) -> str:
    parts = []
    if not _missing(article_type):
        parts.append(translate_article_type(article_type))
    if not _missing(gender):
        g = translate_gender(gender).lower()
        if g and g != "unisex":
            parts.append(g)
    s = " ".join(p for p in parts if p).strip()
    return s[:1].upper() + s[1:] if s else ""


def colour_phrase(colour: Any) -> str:
    if _missing(colour):
        return ""
    c = translate_color(colour).lower()
    if c.startswith("màu "):  # vd. Skin -> "màu da": không thành "màu màu da"
        return c
    return c if c in {"nhiều màu", "ánh kim"} else f"màu {c}"


def compose_name(article_type: Any, gender: Any, colour: Any, features: Iterable[str] = ()) -> str:
    """"{Loại} {giới} {≤2 đặc điểm} màu {màu}", ≤ 60 ký tự; thiếu trường nào bỏ trường đó."""
    feats: List[str] = []
    for f in features:
        if f and f not in feats:
            feats.append(f)
        if len(feats) == MAX_FEATURES:
            break
    col = colour_phrase(colour)
    head = " ".join(x for x in (base_name(article_type, gender), *feats) if x)
    while feats and len(f"{head} {col}".strip()) > MAX_NAME:  # quá dài: bỏ bớt đặc điểm trước khi cắt
        feats.pop()
        head = " ".join(x for x in (base_name(article_type, gender), *feats) if x)
    name = " ".join(x for x in (head, col) if x)
    if not name:
        return ""
    return truncate(name[:1].upper() + name[1:])


def crawl_display_name(raw_name: str, brand: Optional[str], source: Optional[str],
                       article_type: Any, gender: Any, colour: Any) -> str:
    """Tên trang bán đã làm sạch (+ màu nếu tên chưa có màu); tên không phải tiếng Việt -> tên ghép từ nhãn."""
    cleaned = clean_crawl_name(raw_name, brand, source)
    no_colour = "colour" in DROP_BY_SOURCE.get("crawl", ())  # A2: nhãn màu crawl sai > 10% thì không ghép thêm
    if not cleaned or not has_vietnamese(cleaned):
        return compose_name(article_type, gender, None if no_colour else colour)
    col = "" if (no_colour or mentions_colour(cleaned)) else colour_phrase(colour)
    if col:
        room = MAX_NAME - len(col) - 2
        core = " ".join(cleaned.split())
        if len(core) > room:  # cắt ở ranh giới từ, không "…" giữa tên và màu (tên đầy đủ có ở trang chi tiết)
            core = core[:room]
            core = core[: core.rfind(" ")] if " " in core else core
            core = core.rstrip(" -–,.;:/")
        return f"{core}, {col}"
    return truncate(cleaned)


def desc_sleeve_classes(description: Any) -> set:
    """Các độ dài tay mà mô tả của người bán nhắc tới ({"short", "long", ...}); rỗng nếu không nhắc."""
    text = str(description or "")
    return {cls for pat, cls in _DESC_SLEEVE if pat.search(text)}


def myntra_features_grouped(attrs: Optional[Dict[str, Any]], product_name: Any = None,
                            description: Any = None) -> List[tuple]:
    """[(nhóm, tiếng Việt)] theo thứ tự ưu tiên; không lọc DROP_BY_SOURCE."""
    attrs = attrs or {}
    out: List[tuple] = []
    seen = set()
    for key, group, table in MYNTRA_ATTRS:
        v = attrs.get(key)
        vi = table.get(str(v).strip()) if v is not None else None
        if not vi or vi in seen:
            continue
        if group == "sleeve":
            said = desc_sleeve_classes(description)
            if said and SLEEVE_CLASS.get(str(v).strip()) not in said:
                continue  # A1: thuộc tính mâu thuẫn mô tả của chính người bán -> không đưa vào tên
        out.append((group, vi))
        seen.add(vi)
    if not any(g == "pattern" for g, _ in out) and product_name:
        for pat, vi in MYNTRA_NAME_PATTERNS:  # A3: họa tiết từ tên gốc khi articleAttributes không có
            if pat.search(str(product_name)):
                out.insert(0, ("pattern", vi))
                break
    return out


def myntra_features(attrs: Optional[Dict[str, Any]], product_name: Any = None, description: Any = None,
                    drop: Iterable[str] = ()) -> List[str]:
    drop = set(drop) | set(DROP_BY_SOURCE.get("myntra", ()))
    return [vi for g, vi in myntra_features_grouped(attrs, product_name, description) if g not in drop]


def s100k_features(codes: Dict[str, int], drop: Iterable[str] = ()) -> List[str]:
    drop = set(drop) | set(DROP_BY_SOURCE.get("shopping100k", ()))
    out: List[str] = []
    for attr, group, table in S100K_ATTRS:
        vi = table.get(codes.get(attr, -1))
        if vi and vi not in out and group not in drop:
            out.append(vi)
    return out


def first_sentences(text: Any, max_chars: int = 220) -> str:
    """Mô tả ngắn từ caption tiếng Việt: các câu đầu, ≤ max_chars, cắt ở ranh giới câu/từ."""
    if _missing(text):
        return ""
    s = " ".join(str(text).split())
    out = ""
    for sent in re.split(r"(?<=[.!?])\s+", s):
        if len(out) + len(sent) + 1 > max_chars:
            break
        out = f"{out} {sent}".strip()
    return out or truncate(s, max_chars)


# ----------------------------------------------------------------------------- nạp / gắn vào kết quả
def id_map_sha256(index_dir: Path) -> str:
    h = hashlib.sha256()
    with open(Path(index_dir) / "id_map.json", "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def display_meta_path(project_root: Path, gallery: str) -> Path:
    return Path(project_root) / "index" / "display_meta" / f"{gallery}.json"


def load_display_meta(project_root: Path, gallery: str) -> Dict[str, Dict[str, Any]]:
    """{item_id: {name, brand, desc, url}}; {} nếu thiếu tệp hoặc id_map đã đổi (hash lệch) -> app lùi về tên cũ."""
    p = display_meta_path(project_root, gallery)
    if not p.is_file():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("id_map_sha256") != id_map_sha256(Path(project_root) / "index" / gallery):
        return {}
    return data.get("items", {})


def enrich(items: Iterable[Dict[str, Any]], meta: Dict[str, Dict[str, Any]]) -> None:
    """Gắn tên phân biệt / thương hiệu / mô tả / URL vào kết quả (chỉ để hiển thị, không đổi thứ hạng)."""
    for it in items:
        e = meta.get(str(it.get("item_id", "")))
        if not e:
            continue
        if e.get("name"):
            it["display_name_vi"] = e["name"]
        if e.get("brand"):
            it["brand"] = e["brand"]
        elif it.get("brand") and e.get("brand_is_dataset"):
            it.pop("brand", None)
        if e.get("desc"):
            it["desc_vi"] = e["desc"]
        if e.get("full_name") and e["full_name"] != e.get("name"):
            it["full_name_vi"] = e["full_name"]
        if e.get("url"):
            it["shop_url"] = e["url"]
