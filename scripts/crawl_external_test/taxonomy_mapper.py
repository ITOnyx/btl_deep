"""
Ánh xạ category_raw (breadcrumb / product_type / tags từ site nguồn) và gender
về taxonomy chuẩn của dự án thông qua vi_map.json và src/serve/taxonomy.json.
KHÔNG dùng mô hình SigLIP để gán nhãn (tránh vòng tròn).
Nếu thiếu category_mapped hoặc gender => đánh dấu 'needs_review', không bịa.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _norm(text: str) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFC", str(text)).lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _strip_accents(text: str) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFD", str(text).lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.replace("đ", "d")
    s = re.sub(r"\s+", " ", s).strip()
    return s


# Danh sách từ khóa ngoài phạm vi (Personal Care, Home, Sporting Goods, Voucher...)
OUT_OF_SCOPE_KEYWORDS = [
    "nước hoa",
    "xịt thơm",
    "sữa tắm",
    "dầu gội",
    "mỹ phẩm",
    "chăm sóc da",
    "trang điểm",
    "juno beauty",
    "xịt khóa nền",
    "son môi",
    "son kem",
    "son thỏi",
    "lip mousse",
    "lip tint",
    "setting spray",
    "kem chống nắng",
    "bình nước",
    "ly giữ nhiệt",
    "gối",
    "chăn",
    "ga giường",
    "khăn tắm",
    "thảm",
    "voucher",
    "phiếu quà tặng",
    "thẻ quà tặng",
    "hộp quà",
    "túi giấy",
    "móc khóa",
    "keychain",
    "vợt cầu lông",
    "vợt tennis",
    "vợt pickleball",
    "quả bóng đá",
    "trái bóng",
    "bóng rổ",
    "tạ tay",
    "dây nhảy",
    "bình giữ nhiệt",
    "cốc",
]

# Quy tắc ánh xạ xác định (deterministic) từ nhãn tiếng Việt của site nguồn -> articleType chuẩn trong vi_map.json
# Sắp xếp ưu tiên từ cụ thể đến tổng quát để tránh khớp nhầm (vd: "giày cao gót" trước "giày", "áo khoác blazer" trước "áo khoác")
CATEGORY_RULES: List[Tuple[str, List[str]]] = [
    # --- Footwear ---
    ("Heels", ["giày cao gót", "cao gót", "guốc", "slingback", "gót nhọn", "gót vuông", "gót trụ"]),
    ("Flats", ["giày búp bê", "búp bê", "giày lười nữ", "giày mọi nữ", "mary jane", "loafer nữ", "flat"]),
    ("Booties", ["giày bốt", "giày boot", "boots", "boot cổ", "chelsea boot", "ankle boot"]),
    ("Formal Shoes", ["giày tây", "giày da nam", "giày công sở", "oxford", "derby", "giày lười da", "loafer nam"]),
    ("Sports Shoes", ["giày thể thao", "giày chạy bộ", "giày bóng đá", "giày cầu lông", "giày tập gym", "hunter", "running", "sneaker thể thao"]),
    ("Sandals", ["giày sandal", "sandal", "xăng đan", "dép quai hậu", "dép sandal"]),
    ("Flip Flops", ["dép xỏ ngón", "dép kẹp", "dép lào", "dép đi biển", "dép đúc", "dép lê", "dép quai ngang", "dép nam", "dép nữ", "dép trẻ em", "dép bé", "dép đi trong nhà"]),
    ("Casual Shoes", ["giày sneaker", "sneaker", "giày thường", "giày vải", "giày casual", "giày mọi", "giày lười", "giày thời trang"]),
    # --- Bags & Wallets ---
    ("Laptop Bag", ["túi đựng laptop", "túi chống sốc", "cặp laptop", "túi laptop"]),
    ("Backpacks", ["balo", "ba lô", "backpack"]),
    ("Clutches", ["ví cầm tay", "clutch", "túi cầm tay", "túi dự tiệc"]),
    ("Wallets", ["ví da", "ví tiền", "ví nam", "ví nữ", "ví ngắn", "ví dài", "ví đựng thẻ", "bóp da", "bóp tiền", "wallet"]),
    ("Waist Pouch", ["túi bao tử", "túi đeo hông", "túi đeo bụng", "belt bag", "fanny pack"]),
    ("Duffel Bag", ["túi trống", "túi du lịch", "túi thể thao", "duffel"]),
    ("Messenger Bag", ["túi đeo chéo", "túi messenger", "túi đưa thư", "crossbody"]),
    ("Trolley Bag", ["vali", "va li"]),
    ("Travel Accessory", ["phụ kiện du lịch", "gối cổ", "bao trùm vali", "tag hành lý", "khóa số vali"]),
    ("Umbrellas", ["ô dù", "dù cầm tay", "dù che mưa"]),
    ("Handbags", ["túi xách", "túi tote", "túi đeo vai", "túi kẹp nách", "túi bucket", "túi hobo", "túi công sở", "túi thời trang", "handbag"]),
    # --- Accessories ---
    ("Sunglasses", ["kính mát", "kính râm", "mắt kính", "kính thời trang", "sunglasses"]),
    ("Watches", ["đồng hồ"]),
    ("Belts", ["thắt lưng", "dây nịt", "dây lưng", "belt"]),
    ("Socks", ["tất", "vớ", "socks"]),
    ("Caps", ["mũ lưỡi trai", "nón lưỡi trai", "nón kết", "mũ kết", "nón snapback", "nón bóng chày", "cap"]),
    ("Hat", ["mũ bucket", "nón bucket", "nón rộng vành", "mũ rộng vành", "nón len", "mũ len", "mũ nồi", "nón beret", "mũ cói", "nón cói", "mũ nón", "mũ bé", "nón bé"]),
    ("Scarves", ["khăn quàng", "khăn choàng", "khăn lụa", "khăn cổ", "khăn len", "scarf"]),
    ("Ties", ["cà vạt", "nơ cổ", "caravat", "tie"]),
    ("Gloves", ["găng tay", "bao tay"]),
    ("Earrings", ["bông tai", "khuyên tai", "hoa tai"]),
    ("Necklace and Chains", ["dây chuyền", "vòng cổ"]),
    ("Bracelet", ["vòng tay", "lắc tay"]),
    ("Ring", ["nhẫn"]),
    ("Shoe Accessories", ["lót giày", "dây giày", "vệ sinh giày", "phụ kiện giày"]),
    # --- Dresses & Sets ---
    ("Jumpsuit", ["jumpsuit", "đồ bay", "áo liền quần", "set jumpsuit"]),
    ("Rompers", ["romper", "yếm short"]),
    ("Dresses", ["đầm", "váy liền", "váy đầm", "váy maxi", "váy midi", "váy xòe", "váy ôm", "váy suông", "váy dự tiệc", "váy công sở", "dress"]),
    ("Skirts", ["chân váy", "váy ngắn", "váy chữ a", "váy xếp ly", "váy bút chì", "skirt"]),
    ("Suits", ["bộ vest", "bộ suit", "com lê", "comple"]),
    ("Tracksuits", ["bộ thể thao", "đồ bộ thể thao", "tracksuit"]),
    ("Clothing Set", ["set bộ", "bộ trang phục", "đồ bộ", "set áo", "bộ quần áo"]),
    # --- Underwear / Swimwear / Loungewear ---
    ("Swimwear", ["đồ bơi", "áo bơi", "quần bơi", "bikini", "swimwear"]),
    ("Bra", ["áo ngực", "áo bra", "bra thể thao", "áo lót nữ"]),
    ("Boxers", ["quần lót boxer", "quần boxer", "boxer brief", "sịp đùi", "quần lót đùi"]),
    ("Briefs", ["quần lót tam giác", "quần sịp", "sịp tam giác", "quần lót nam", "quần lót nữ", "brief"]),
    ("Trunk", ["quần lót trunk", "trunk"]),
    ("Innerwear Vests", ["áo ba lỗ mặc trong", "áo lót ba lỗ", "áo may ô", "áo singlet mặc trong"]),
    ("Night suits", ["đồ ngủ", "bộ ngủ", "pijama", "pyjama", "đồ mặc nhà"]),
    ("Lounge Pants", ["quần mặc nhà", "quần ngủ"]),
    # --- Tops & Outerwear ---
    ("Blazers", ["áo blazer", "blazer", "áo vest", "vest nữ", "vest nam"]),
    ("Waistcoat", ["áo gile", "gile", "ghi lê", "waistcoat"]),
    ("Sweatshirts", ["áo hoodie", "hoodie", "áo nỉ", "sweatshirt", "áo sweater nỉ"]),
    ("Sweaters", ["áo len", "áo dệt kim", "áo cardigan", "cardigan", "sweater", "áo cổ lọ len"]),
    ("Rain Jacket", ["áo mưa"]),
    ("Jackets", ["áo khoác", "jacket", "bomber", "varsity", "áo gió", "áo phao", "măng tô", "trench coat", "áo chống nắng", "coat", "parka"]),
    ("Tshirts", ["áo thun", "áo phông", "áo polo", "polo", "áo t-shirt", "t-shirt", "tshirt", "áo ba lỗ", "tank top", "singlet", "áo thể thao"]),
    ("Shirts", ["áo sơ mi", "sơ mi", "shirt"]),
    ("Tops", ["áo kiểu", "áo croptop", "crop top", "áo hai dây", "áo ống", "áo trễ vai", "áo peplum", "áo blouse", "blouse", "áo sát nách nữ", "áo nữ"]),
    # --- Bottoms ---
    ("Jeans", ["quần jean", "quần bò", "quần denim", "jeans"]),
    ("Leggings", ["quần legging", "legging"]),
    ("Shorts", ["quần short", "quần sooc", "quần sọt", "quần đùi", "quần lửng short", "shorts"]),
    ("Track Pants", ["quần jogger", "jogger", "quần thể thao", "quần nỉ", "track pants", "quần chạy bộ dài"]),
    ("Trousers", ["quần tây", "quần âu", "quần kaki", "quần chino", "quần vải", "quần ống rộng", "quần ống suông", "quần dài", "quần công sở", "quần baggy", "quần cargo", "quần túi hộp", "trousers"]),
]


class TaxonomyMapper:
    def __init__(self, vi_map_path: str | Path, taxonomy_path: str | Path):
        with open(vi_map_path, "r", encoding="utf-8") as f:
            self.vi_map: Dict[str, Any] = json.load(f)
        with open(taxonomy_path, "r", encoding="utf-8") as f:
            self.taxonomy: Dict[str, Any] = json.load(f)

        self.valid_articles = set(self.vi_map.get("articleType", {}).keys())
        self.article_to_tax = self.taxonomy.get("article_to_taxonomy", {})
        self.excluded_domains = {"Chăm sóc cá nhân", "Đồ thể thao", "Khác"}

        # Xây từ điển ngược từ tên tiếng Việt trong vi_map.json -> articleType chuẩn
        self.vi_to_article: Dict[str, str] = {}
        for eng, vi in self.vi_map.get("articleType", {}).items():
            self.vi_to_article[_norm(vi)] = eng
            self.vi_to_article[_norm(eng)] = eng

        # Xây từ điển màu tiếng Việt / tiếng Anh -> baseColour chuẩn trong vi_map.json
        self.color_to_base: Dict[str, str] = {}
        for eng, vi in self.vi_map.get("baseColour", {}).items():
            if eng == "Unknown":
                continue
            self.color_to_base[_norm(eng)] = eng
            self.color_to_base[_strip_accents(eng)] = eng
            if vi:
                self.color_to_base[_norm(vi)] = eng
                self.color_to_base[_strip_accents(vi)] = eng
        # Các biến thể màu tiếng Việt phổ biến trên sàn VN
        extra_colors = {
            "xanh den": "Navy Blue",
            "xanh reu": "Olive",
            "reu": "Olive",
            "xanh ngoc": "Turquoise Blue",
            "xanh bien": "Sea Green",
            "xanh coban": "Blue",
            "xanh da troi": "Blue",
            "xanh nhat": "Blue",
            "xanh dam": "Navy Blue",
            "xanh": "Blue",
            "bo": "Blue",
            "kem": "Cream",
            "be": "Beige",
            "da": "Skin",
            "ghi": "Grey",
            "xam nhat": "Grey",
            "xam dam": "Charcoal",
            "xam tieu": "Grey Melange",
            "do do": "Maroon",
            "do ruou": "Burgundy",
            "hong phan": "Pink",
            "hong dat": "Rose",
            "vang bo": "Mustard",
            "vang dong": "Gold",
            "vang kim": "Gold",
            "nau dat": "Brown",
            "nau tay": "Tan",
            "nau ca phe": "Coffee Brown",
            "trang sua": "Off White",
            "trang kem": "Off White",
            "gray": "Grey",
            "navy": "Navy Blue",
            "camel": "Tan",
            "ivory": "Off White",
            "wine": "Burgundy",
        }
        for k, v in extra_colors.items():
            self.color_to_base.setdefault(k, v)

    def map_color(self, color_raw: str) -> str:
        """Ánh xạ màu gốc từ trang nguồn về baseColour chuẩn trong vi_map.json (trả '' nếu không khớp)."""
        if not color_raw:
            return ""
        c_n = _norm(color_raw)
        c_a = _strip_accents(color_raw)
        if c_n in self.color_to_base:
            return self.color_to_base[c_n]
        if c_a in self.color_to_base:
            return self.color_to_base[c_a]
        # Thử khớp cụm từ dài nhất trước
        for k in sorted(self.color_to_base.keys(), key=len, reverse=True):
            if len(k) >= 2 and re.search(rf"(^|[\s/,\-])({re.escape(k)})([\s/,\-]|$)", c_a):
                return self.color_to_base[k]
        return ""

    def is_out_of_scope(self, category_raw: str, title_raw: str) -> bool:
        combined = _norm(f"{category_raw} {title_raw}")
        for kw in OUT_OF_SCOPE_KEYWORDS:
            if kw in combined:
                return True
        return False

    def map_category(self, category_raw: str, title_raw: str = "") -> Tuple[str, str]:
        """
        Ánh xạ category_raw (ưu tiên) và title_raw (fallback nếu breadcrumb quá chung chung)
        về articleType chuẩn trong vi_map.json.
        Trả về: (category_mapped, match_source)
        """
        cat_n = _norm(category_raw)
        title_n = _norm(title_raw)

        # 1. Khớp chính xác theo từng phần của breadcrumb với vi_map.json
        if cat_n:
            parts = [p.strip() for p in re.split(r"[>/|,;]", cat_n) if p.strip()]
            for part in reversed(parts):
                if part in self.vi_to_article:
                    art = self.vi_to_article[part]
                    if self._is_in_fashion_scope(art):
                        return art, "vi_map_exact"

        # 2. Khớp theo luật từ khóa xác định trên category_raw trước (có dấu, sau đó không dấu cho slug)
        if cat_n:
            for art, keywords in CATEGORY_RULES:
                if any(kw in cat_n for kw in keywords):
                    if self._is_in_fashion_scope(art):
                        return art, "category_raw_rule"
            cat_a = _strip_accents(cat_n)
            for art, keywords in CATEGORY_RULES:
                if any(_strip_accents(kw) in cat_a for kw in keywords if len(_strip_accents(kw)) >= 4):
                    if self._is_in_fashion_scope(art):
                        return art, "category_raw_ascii_rule"

        # 3. Fallback trên title_raw (chỉ dùng chuỗi tiêu đề gốc từ trang nguồn, không dùng model)
        if title_n:
            for art, keywords in CATEGORY_RULES:
                if any(kw in title_n for kw in keywords):
                    if self._is_in_fashion_scope(art):
                        return art, "title_raw_rule"
            title_a = _strip_accents(title_n)
            for art, keywords in CATEGORY_RULES:
                if any(_strip_accents(kw) in title_a for kw in keywords if len(_strip_accents(kw)) >= 4):
                    if self._is_in_fashion_scope(art):
                        return art, "title_raw_ascii_rule"

        return "", "unmapped"

    def _is_in_fashion_scope(self, article_type: str) -> bool:
        tax = self.article_to_tax.get(article_type)
        if tax and tax[0] in self.excluded_domains:
            return False
        return article_type in self.valid_articles

    def map_gender(
        self,
        category_raw: str,
        title_raw: str,
        tags_str: str = "",
        site_default_gender: str = "",
    ) -> str:
        """
        Suy ra giới tính chuẩn (Men / Women / Unisex / Boys / Girls) hoàn toàn từ metadata trang nguồn.
        Ưu tiên category_raw + title_raw trước (tránh tag chung 'Nam, Nữ' đè lên collection cụ thể).
        Trả về '' nếu không xác định được (để đánh dấu needs_review).
        """
        def _detect(txt: str) -> str:
            t = _norm(txt)
            if not t:
                return ""
            if any(k in t for k in ["bé trai", "be trai", "boys", "nam nhí"]):
                return "Boys"
            if any(k in t for k in ["bé gái", "be gai", "girls", "nữ nhí"]):
                return "Girls"
            if any(k in t for k in ["unisex", "nam nữ", "nam/nữ", "cả nam và nữ"]):
                return "Unisex"
            has_men = bool(re.search(r"(^|[\s>/,|(\-])(nam|men|mens|man)([\s>/,|)\-]|$)", t))
            has_women = bool(re.search(r"(^|[\s>/,|(\-])(nữ|nu|women|womens|woman|ladies|lady)([\s>/,|)\-]|$)", t))
            if has_men and has_women:
                return "Unisex"
            if has_women:
                return "Women"
            if has_men:
                return "Men"
            return ""

        g_primary = _detect(f"{category_raw} {title_raw}")
        if g_primary:
            return g_primary

        if site_default_gender in ("Men", "Women", "Unisex", "Boys", "Girls"):
            return site_default_gender

        g_tags = _detect(tags_str)
        if g_tags:
            return g_tags

        return ""
