"""
TaxonomyMapperV3 — sửa 3 lỗi ánh xạ nhãn tự động của TaxonomyMapper (crawl_v2), giữ nguyên bộ luật từ khóa:

1. Khớp KHÔNG DẤU theo chuỗi con gây nhầm: "nhẫn" -> "nhan" khớp "nhanh" (áo thun "thấm hút nhanh" thành Ring).
   -> V3 khớp không dấu theo RANH GIỚI TỪ.
2. Giới tính: "trai"/"gái" khớp chuỗi con ("Straight", "nón lưỡi trai", "ngọc trai") -> gán nhầm Boys/Girls.
   -> V3 chỉ nhận "bé trai", "bé gái", "boys", "girls", "trẻ em trai/gái", "nam nhí", "nữ nhí".
3. Màu: "Đồng hồ" bị đọc thành màu "đồng" (Bronze). -> V3 bỏ cụm "đồng hồ" trước khi dò màu.

Mapper cũ (src/crawl/taxonomy_mapper.py) KHÔNG sửa để nhãn crawl_v2 gốc và các lần đánh giá cũ vẫn tái lập được.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Tuple

from .taxonomy_mapper import CATEGORY_RULES, TaxonomyMapper, _norm, _strip_accents


@lru_cache(maxsize=None)
def _word_pattern(kw: str) -> "re.Pattern[str]":
    # Cho phép số nhiều tiếng Anh ("sandals", "boots") nhưng không khớp giữa từ ("nhan" trong "nhanh").
    plural = "s?" if kw.isascii() and kw[-1:].isalpha() else ""
    return re.compile(rf"(?<![0-9a-z]){re.escape(kw)}{plural}(?![0-9a-z])")


def _has_word(text: str, kw: str) -> bool:
    # Mẫu được biên dịch một lần (≈1.000 từ khóa vượt bộ đệm 512 mẫu của module re -> rất chậm nếu không cache).
    return _word_pattern(kw).search(text) is not None


# Luật dự phòng (chỉ dùng khi mọi luật cụ thể không khớp): từ chung chỉ nhóm giày dép.
FALLBACK_RULES = [("Flip Flops", ["dép"]), ("Casual Shoes", ["giày"])]

# 4. Danh từ đầu tên quyết định nhóm: "Áo sơ mi Oxford" không phải giày, "Quần ... kèm thắt lưng" không phải thắt lưng,
#    "Áo dài tay" không phải áo dài truyền thống. Không khớp luật nào trong nhóm -> needs_review (không đoán).
_BOTTOMS = {"Trousers", "Jeans", "Shorts", "Track Pants", "Leggings", "Jeggings", "Skirts", "Boxers", "Briefs", "Trunk",
            "Lounge Pants", "Lounge Shorts", "Swimwear", "Night suits", "Patiala", "Salwar", "Churidar", "Capris"}
_TOPS = {"Tshirts", "Shirts", "Tops", "Sweaters", "Sweatshirts", "Jackets", "Blazers", "Waistcoat", "Dresses", "Clothing Set",
         "Jumpsuit", "Innerwear Vests", "Rain Jacket", "Bra", "Swimwear", "Night suits", "Camisoles", "Kurtas", "Tunics", "Suits",
         "Tracksuits", "Nehru Jackets", "Shrug"}
HEAD_FAMILIES = [
    ("chân váy", {"Skirts"}),
    ("áo dài tay", _TOPS - {"Dresses"}),
    ("quần", _BOTTOMS | {"Clothing Set", "Tracksuits", "Jumpsuit"}),
    ("áo", _TOPS),
    ("đầm", {"Dresses", "Jumpsuit", "Clothing Set"}),
    ("váy", {"Dresses", "Skirts", "Jumpsuit", "Clothing Set"}),
    ("sịp", {"Briefs", "Boxers", "Trunk"}),
]
# Khớp KHÔNG DẤU dễ nhầm: "nhan" (nhẫn) trùng "nhăn" trong "chống nhăn".
_AMBIGUOUS_STRIPPED = {"nhan"}


def head_family(title: str):
    t = _norm(title)
    t = re.sub(r"^(\[[^\]]*\]\s*)+", "", t)                         # [ARISTINO x ...]
    t = re.sub(r"^[\w.]*\d[\w.]*\s*[-–|:]\s*", "", t)               # mã đầu "BQN33731 - "
    t = re.sub(r"^(old sailor|teelab|cardina|pantio|dottie)\s*[|:\-–]\s*", "", t)
    for head, fam in HEAD_FAMILIES:
        if re.match(rf"{re.escape(head)}(?![0-9a-zà-ỹ])", t):
            return fam
    return None


class TaxonomyMapperV3(TaxonomyMapper):
    def map_category(self, category_raw: str, title_raw: str = "") -> Tuple[str, str]:
        fam = head_family(title_raw)

        def allowed(art: str) -> bool:
            return self._is_in_fashion_scope(art) and (fam is None or art in fam)

        for text, source in ((category_raw, "breadcrumb"), (title_raw, "title")):
            t_n = _norm(text)
            if not t_n:
                continue
            if source == "breadcrumb":
                parts = [p.strip() for p in re.split(r"[>/|,;]", t_n) if p.strip()]
                for part in reversed(parts):
                    art = self.vi_to_article.get(part)
                    if art and allowed(art):
                        return art, source
            for art, kws in CATEGORY_RULES:
                if any(_has_word(t_n, kw) for kw in kws) and allowed(art):
                    return art, source
            t_a = _strip_accents(t_n)
            for art, kws in CATEGORY_RULES:
                stripped = [_strip_accents(kw) for kw in kws]
                if any(len(s) >= 4 and s not in _AMBIGUOUS_STRIPPED and _has_word(t_a, s) for s in stripped) and allowed(art):
                    return art, source
        if fam is None:
            for text, source in ((category_raw, "breadcrumb"), (title_raw, "title")):
                t_n = _norm(text)
                for art, kws in FALLBACK_RULES:
                    if t_n and any(_has_word(t_n, kw) for kw in kws) and self._is_in_fashion_scope(art):
                        return art, source
        return "", "unmapped"

    def map_gender(self, category_raw: str, title_raw: str, tags_str: str = "", site_default_gender: str = "") -> str:
        def _detect(txt: str) -> str:
            t = _norm(txt)
            if not t:
                return ""
            a = _strip_accents(t)
            boys = any(_has_word(a, k) for k in ["be trai", "boys", "boy", "tre em trai", "nam nhi", "con trai"])
            girls = any(_has_word(a, k) for k in ["be gai", "girls", "girl", "tre em gai", "nu nhi", "con gai"])
            if boys and girls:
                return "Unisex"
            if boys:
                return "Boys"
            if girls:
                return "Girls"
            if any(_has_word(t, k) for k in ["unisex", "nam nữ", "nam/nữ", "cả nam và nữ"]) or _has_word(t, "đôi"):
                return "Unisex"
            men = any(_has_word(t, k) for k in ["nam", "men", "mens", "man", "gent", "gents"])
            # "nu" không dấu xuất hiện trong slug collection (vd "kinh mat nu").
            women = any(_has_word(t, k) for k in ["nữ", "nu", "women", "womens", "woman", "ladies", "lady", "đầm", "váy", "cao gót", "búp bê"])
            if men and women:
                return "Unisex"
            if women:
                return "Women"
            if men:
                return "Men"
            return ""

        for txt in (f"{category_raw} {title_raw}", tags_str):
            g = _detect(txt)
            if g:
                return g
        return site_default_gender if site_default_gender in ("Men", "Women", "Unisex", "Boys", "Girls") else ""

    def map_color(self, color_raw: str, title_raw: str = "") -> str:
        def _clean(s: str) -> str:
            return re.sub(r"(đồng\s*hồ|dong\s*ho)", " ", s or "", flags=re.IGNORECASE)
        return super().map_color(_clean(color_raw), _clean(title_raw))
