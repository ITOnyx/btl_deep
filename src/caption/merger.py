"""Deterministic Caption Merger (merge_v1) for Configuration B.
Merges InternVL2-2B visual captions with normalized catalog metadata and auxiliary VLM features.
Enforces zero-hallucination on core discriminative attributes and keeps length <= 128 tokens.
"""

import os
import re

# Sanitize SSL certificates
os.environ.pop("CURL_CA_BUNDLE", None)
os.environ.pop("REQUESTS_CA_BUNDLE", None)
os.environ.pop("SSL_CERT_FILE", None)

from transformers import AutoTokenizer

# merge_v1.1 (so với merge_v1):
#   - cắt theo ranh giới từ trên chuỗi gốc (merge_v1 cắt token rồi decode, làm vỡ ký tự UTF-8);
#   - metadata thiếu (None / NaN / "nan" / "none") dùng giá trị mặc định thay vì in ra "màu nan".
# Chỉ mục index/*_text_v5 (Pha 5c) dựng từ caption merge_v1 và được giữ nguyên.
MERGE_VERSION = "merge_v1.1"

_MISSING = {"nan", "none", "null"}


def _meta_value(metadata: dict, key: str, default: str) -> str:
    """Giá trị metadata đã chuẩn hóa. Thiếu khóa / None / NaN / 'nan' -> default; chuỗi rỗng giữ là rỗng."""
    v = metadata.get(key, default)
    if v is None or (isinstance(v, float) and v != v):
        return default
    s = str(v).strip().lower()
    return default if s in _MISSING else s

# Shared tokenizer cache
_SIGLIP_TOKENIZER = None

def get_siglip_tokenizer(model_name="google/siglip-so400m-patch14-224"):
    global _SIGLIP_TOKENIZER
    if _SIGLIP_TOKENIZER is None:
        _SIGLIP_TOKENIZER = AutoTokenizer.from_pretrained(model_name)
    return _SIGLIP_TOKENIZER


def clean_introductory_phrases(text: str) -> str:
    """Strip repetitive boilerplate conversational prefixes and prompt echoes from VLMs."""
    patterns = [
        r"^(trong hình là|bức ảnh chụp|đây là|sản phẩm là|hình ảnh hiển thị|mô tả:|hình ảnh cho thấy)\s*",
        r"^(một chiếc|một đôi|một bộ|một mẫu)\s*",
        r"^(mô tả ngắn gọn|mô tả chi tiết|hãy mô tả|súc tích sản phẩm|yêu cầu bắt buộc)[\s\S]*?:\s*",
        r"^(thông tin phân biệt|1\.\s*thông tin phân biệt)[\s\S]*?:\s*",
    ]
    cleaned = text.strip()
    for pat in patterns:
        cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


def detect_and_resolve_conflicts(text: str, expected_gender_vi: str, expected_colour_vi: str):
    """
    Check if caption directly contradicts verified catalog metadata.
    Returns (cleaned_text, conflict_flags).
    """
    conflicts = []
    cleaned = text

    # Gender conflict
    if expected_gender_vi in ["nam", "bé trai"]:
        if re.search(r"\b(nữ|phụ nữ|phái đẹp|quý bà|bạn nữ|cô gái)\b", cleaned, re.IGNORECASE):
            conflicts.append("gender_conflict_female_in_male")
            cleaned = re.sub(r"\b(áo thun nữ|áo sơ mi nữ|áo khoác nữ|áo nữ|quần nữ|giày nữ|dép nữ|túi nữ)\b", lambda m: m.group(0).replace("nữ", "nam"), cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\b(dành cho nữ|cho phái đẹp|cho phụ nữ|quý bà|bạn nữ|người phụ nữ|cô gái)\b", "nam", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\b(nữ)\b", "nam", cleaned, flags=re.IGNORECASE)
    elif expected_gender_vi in ["nữ", "bé gái"]:
        if re.search(r"\b(nam|đàn ông|phái mạnh|quý ông|bạn nam|chàng trai)\b", cleaned, re.IGNORECASE):
            conflicts.append("gender_conflict_male_in_female")
            cleaned = re.sub(r"\b(áo thun nam|áo sơ mi nam|áo khoác nam|áo nam|quần nam|giày nam|dép nam|túi nam)\b", lambda m: m.group(0).replace("nam", "nữ"), cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\b(dành cho nam|cho phái mạnh|cho đàn ông|quý ông|bạn nam|người đàn ông|chàng trai)\b", "nữ", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\b(nam)\b", "nữ", cleaned, flags=re.IGNORECASE)

    return cleaned, conflicts


_TRAILING_JUNK = " ,;:-–—(\"'"


def _n_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=True))


def truncate_to_token_budget(text: str, tokenizer, max_tokens: int, min_keep_ratio: float = 0.85) -> str:
    """Cắt `text` cho vừa `max_tokens` token SigLIP mà vẫn giữ nguyên chữ gốc.

    Bản merge_v1 cũ cắt mảng token rồi decode lại, nên câu mất dấu câu / chữ hoa và hay vỡ giữa
    một ký tự UTF-8 tiếng Việt (để lại '�'). Ở đây chỉ cắt trên chuỗi gốc:
    1. Lấy số từ (tách theo khoảng trắng) lớn nhất còn vừa ngân sách (tìm nhị phân).
    2. Nếu có dấu kết câu ('.', '!', '?') ở sau `min_keep_ratio` độ dài đoạn giữ lại thì cắt ở đó.
       Nếu không, bỏ dấu phẩy/gạch thừa ở cuối và thêm '.' (bỏ thêm từ nếu dấu chấm làm vượt ngân sách).
    """
    if _n_tokens(tokenizer, text) <= max_tokens:
        return text
    words = text.split()
    lo, hi = 0, len(words)
    while lo < hi:  # số từ lớn nhất k sao cho k từ đầu vừa ngân sách
        mid = (lo + hi + 1) // 2
        if _n_tokens(tokenizer, " ".join(words[:mid])) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    while lo > 0:
        cut = " ".join(words[:lo])
        end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        if cut[-1:] in ".!?":
            end = len(cut) - 1
        if end >= 0 and end + 1 >= min_keep_ratio * len(cut):
            cand = cut[:end + 1]
        else:
            cand = cut.rstrip(_TRAILING_JUNK)
            cand = (cand + ".") if cand and cand[-1] not in ".!?" else cand
        if cand and _n_tokens(tokenizer, cand) <= max_tokens:
            return cand
        lo -= 1
    # Từ đầu tiên đã vượt ngân sách (chuỗi không có khoảng trắng): cắt theo ký tự, vẫn trên chuỗi gốc
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _n_tokens(tokenizer, text[:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip()


def merge_caption_v1(
    core_caption: str,
    metadata: dict,
    aux_caption: str = "",
    max_tokens: int = 128
) -> dict:
    """
    Deterministic merger following Law 5:
    1. Mandatory discriminative prefix from metadata: [Loại] [Giới] màu [Màu]
    2. Conflict resolution against VLM outputs
    3. Integration of visual details from core InternVL2-2B and auxiliary Vintern
    4. Truncation control ensuring <= 128 tokens
    """
    art_type = _meta_value(metadata, "articleType_vi", "trang phục")
    gender = _meta_value(metadata, "gender_vi", "unisex")
    colour = _meta_value(metadata, "baseColour_vi", "")

    # Anchor prefix (Discriminative first rule)
    if colour:
        prefix = f"{art_type} {gender} màu {colour}".capitalize()
    else:
        prefix = f"{art_type} {gender}".capitalize()

    # Clean core caption
    core_clean = clean_introductory_phrases(core_caption)
    core_clean, conflicts = detect_and_resolve_conflicts(core_clean, gender, colour)

    # Clean aux caption if available
    aux_clean = clean_introductory_phrases(aux_caption) if aux_caption else ""
    if aux_clean:
        aux_clean, aux_conflicts = detect_and_resolve_conflicts(aux_clean, gender, colour)
        conflicts.extend(aux_conflicts)

    # Combine prefix and visual details
    body_parts = []
    # Aux caption (Vintern) provides fluent natural Vietnamese phrasing
    if aux_clean:
        body_parts.append(aux_clean)
    # Core caption (InternVL2) provides supplementary visual details if valid and non-echo
    if core_clean and not any(core_clean.lower().startswith(p) for p in ["mô tả", "yêu cầu"]):
        if not aux_clean or (core_clean.lower() not in aux_clean.lower()):
            body_parts.append(core_clean)

    body_text = ". ".join(body_parts).strip()
    
    # Format full text
    if body_text.lower().startswith(prefix.lower()):
        merged_text = body_text
    else:
        merged_text = f"{prefix}. {body_text}"

    # Normalize whitespace
    merged_text = re.sub(r"\s+", " ", merged_text).strip()
    merged_text = re.sub(r"\.\s*\.", ".", merged_text)

    # Measure exact token length with SigLIP tokenizer; truncate on word boundaries if too long
    tokenizer = get_siglip_tokenizer()
    merged_text = truncate_to_token_budget(merged_text, tokenizer, max_tokens)
    token_len = _n_tokens(tokenizer, merged_text)

    return {
        "caption": merged_text,
        "token_len": token_len,
        "prefix": prefix,
        "conflicts": conflicts,
        "version": MERGE_VERSION
    }
